import os
import base64
import math
import zipfile
from io import BytesIO

import numpy as np
import requests
from PIL import Image, ImageFilter
import pyembroidery

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="Elmin Print & Embroidery Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Elmin-Stitch-Count", "X-Elmin-Needle-Count"],
)

DPI = 300


def remove_bg_rgba(img: Image.Image, tolerance: int = 35) -> Image.Image:
    """حذف پس‌زمینه ساده بر اساس رنگ گوشه بالا-چپ (اگر تصویر هنوز شفاف نشده باشد)."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.int16)

    # اگر تصویر از قبل کانال شفاف دارد، تغییری نده
    if np.any(arr[:, :, 3] < 200):
        return rgba

    bg = arr[0, 0, :3]
    dist = np.sqrt(np.sum((arr[:, :, :3] - bg) ** 2, axis=2))
    mask = dist <= tolerance
    arr[mask, 3] = 0
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def cm_to_px(cm: float, dpi: int = DPI) -> int:
    return max(16, int(round((float(cm) / 2.54) * dpi)))


def apply_choke(alpha_img: Image.Image, choke_px: int) -> Image.Image:
    """جمع کردن لبه لایه سفید به داخل برای جلوگیری از بیرون زدن سفیدی در چاپ DTF."""
    choke_px = max(0, min(10, int(choke_px)))
    if choke_px == 0:
        return alpha_img
    size = choke_px * 2 + 1
    return alpha_img.filter(ImageFilter.MinFilter(size))


def save_layer_bytes(img: Image.Image, out_format: str) -> tuple[bytes, str]:
    buf = BytesIO()
    fmt = out_format.lower().strip()
    if fmt in ("tif", "tiff"):
        img.save(buf, format="TIFF", dpi=(DPI, DPI), compression="tiff_lzw")
        return buf.getvalue(), "tif"
    img.save(buf, format="PNG", dpi=(DPI, DPI))
    return buf.getvalue(), "png"


@app.get("/")
def health_check():
    return {"status": "ok", "service": "elmin-print-server"}


@app.post("/remove-bg")
async def remove_bg_endpoint(
    file: UploadFile = File(...),
    tolerance: int = Form(35),
):
    try:
        raw = await file.read()
        img = Image.open(BytesIO(raw)).convert("RGBA")
        out = remove_bg_rgba(img, tolerance=tolerance)
        buf = BytesIO()
        out.save(buf, format="PNG", dpi=(DPI, DPI))
        buf.seek(0)
        return StreamingResponse(buf, media_type="image/png")
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/ai-flatten")
async def ai_flatten_design(
    file: UploadFile = File(...),
):
    """صاف و بازسازی کردن طرح روی تیشرت با Gemini API روی پس‌زمینه سفید خالص."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return JSONResponse(
            status_code=500,
            content={"error": "کلید GEMINI_API_KEY در تنظیمات Render وارد نشده است."},
        )

    raw = await file.read()
    b64_in = base64.b64encode(raw).decode("utf-8")
    mime_type = file.content_type or "image/png"

    prompt = (
        "Extract and recreate ONLY the printed or embroidered graphic design from this garment photo. "
        "Flatten perspective completely as a straight front-facing 2D artwork. "
        "Remove all fabric texture, wrinkles, folds, shadows, lighting glare, and the garment itself. "
        "Preserve exact shapes, colors, and lettering sharply and cleanly on a solid pure white (#FFFFFF) background. "
        "Output ONLY the cleaned artwork image."
    )

    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-image")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": mime_type, "data": b64_in}},
                ]
            }
        ],
        "generationConfig": {
            "responseModalities": ["IMAGE", "TEXT"]
        },
    }

    try:
        r = requests.post(url, json=payload, timeout=90)
        if r.status_code != 200:
            return JSONResponse(
                status_code=502,
                content={"error": f"خطای Gemini API ({r.status_code}): {r.text[:250]}"},
            )

        data = r.json()
        parts = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [])
        )
        for p in parts:
            inline = p.get("inlineData") or p.get("inline_data")
            if inline and inline.get("data"):
                img_bytes = base64.b64decode(inline["data"])
                return StreamingResponse(
                    BytesIO(img_bytes),
                    media_type=inline.get("mimeType") or inline.get("mime_type") or "image/png",
                )

        return JSONResponse(
            status_code=502,
            content={"error": "مدل تصویری برنگرداند. نام GEMINI_MODEL را در Render بررسی کنید."},
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/dtf-bundle")
async def dtf_bundle(
    file: UploadFile = File(...),
    width_cm: float = Form(10.0),
    height_cm: float = Form(10.0),
    tolerance: int = Form(35),
    color_count: int = Form(4),
    mode: str = Form("dtf"),
    out_format: str = Form("tiff"),
    choke_px: int = Form(1),
):
    """ساخت پکیج ZIP شامل لایه‌های تفکیک‌شده رنگی (۱ تا N) + لایه آخر سفید خالص (N+1)."""
    try:
        raw = await file.read()
        img = Image.open(BytesIO(raw)).convert("RGBA")
        img = remove_bg_rgba(img, tolerance=tolerance)

        target_w = cm_to_px(width_cm)
        target_h = cm_to_px(height_cm)
        img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)

        arr = np.array(img, dtype=np.uint8)
        alpha = arr[:, :, 3]
        fg_mask = alpha > 20

        n_colors = max(1, min(12, int(color_count)))

        # کوانتایز رنگ روی RGB و اعمال ماسک شفافیت اصلی
        rgb_img = Image.fromarray(arr[:, :, :3], mode="RGB")
        quant = rgb_img.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)
        q_idx = np.array(quant, dtype=np.int32)
        palette = quant.getpalette() or []

        zip_buf = BytesIO()
        prefix = "puff" if mode.lower().strip() == "puff" else "dtf"

        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            # ذخیره فایل کامل رنگی
            full_bytes, ext = save_layer_bytes(img, out_format)
            zf.writestr(f"00_{prefix}_full_color_300dpi.{ext}", full_bytes)

            # ذخیره لایه‌های تفکیک‌شده رنگی (۱ تا N)
            layer_num = 1
            for ci in range(n_colors):
                layer_mask = fg_mask & (q_idx == ci)
                if not np.any(layer_mask):
                    continue
                r = palette[ci * 3] if len(palette) > ci * 3 else 0
                g = palette[ci * 3 + 1] if len(palette) > ci * 3 + 1 else 0
                b = palette[ci * 3 + 2] if len(palette) > ci * 3 + 2 else 0

                layer_arr = np.zeros_like(arr)
                layer_arr[layer_mask, 0] = r
                layer_arr[layer_mask, 1] = g
                layer_arr[layer_mask, 2] = b
                layer_arr[layer_mask, 3] = 255

                layer_img = Image.fromarray(layer_arr, mode="RGBA")
                layer_bytes, ext = save_layer_bytes(layer_img, out_format)
                hex_code = f"{r:02x}{g:02x}{b:02x}"
                zf.writestr(f"{layer_num:02d}_{prefix}_color_{hex_code}.{ext}", layer_bytes)
                layer_num += 1

            # لایه آخر: سفید خالص (همراه با choke برای جلوگیری از هاله سفید)
            white_alpha = Image.fromarray(np.where(fg_mask, 255, 0).astype(np.uint8), mode="L")
            white_alpha = apply_choke(white_alpha, choke_px=choke_px)
            wa_arr = np.array(white_alpha, dtype=np.uint8)

            white_arr = np.zeros_like(arr)
            white_arr[:, :, 0] = 255
            white_arr[:, :, 1] = 255
            white_arr[:, :, 2] = 255
            white_arr[:, :, 3] = np.where(wa_arr > 127, 255, 0).astype(np.uint8)

            white_img = Image.fromarray(white_arr, mode="RGBA")
            white_bytes, ext = save_layer_bytes(white_img, out_format)
            zf.writestr(f"{layer_num:02d}_{prefix}_WHITE_LAYER_LAST.{ext}", white_bytes)

        zip_buf.seek(0)
        return StreamingResponse(
            zip_buf,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="elmin_{prefix}_bundle.zip"'
            },
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


def estimate_auto_colors(rgb: np.ndarray, fg_mask: np.ndarray, max_colors: int = 8) -> int:
    """تخمین هوشمند تعداد رنگ/سوزن برای گلدوزی در حالت اتومات."""
    fg_pixels = rgb[fg_mask]
    if len(fg_pixels) == 0:
        return 1
    # نمونه‌برداری سریع
    step = max(1, len(fg_pixels) // 4000)
    sample = (fg_pixels[::step] // 48) * 48
    unique, counts = np.unique(sample, axis=0, return_counts=True)
    total = np.sum(counts)
    significant = int(np.sum(counts >= total * 0.04))
    return max(1, min(max_colors, significant))


@app.post("/to-dst")
async def to_dst(
    file: UploadFile = File(...),
    width_cm: float = Form(10.0),
    height_cm: float = Form(10.0),
    tolerance: int = Form(35),
    fabric: str = Form("jersey_30_28"),
    stitch_type: str = Form("tatami"),
    angle_deg: float = Form(45.0),
    step_mm: float = Form(0.45),
    needles: int = Form(3),
    color_mode: str = Form("auto"),
    run_size: str = Form("low"),
):
    """تبدیل تصویر به فایل واقعی گلدوزی (.dst) با تفکیک رنگ، زاویه و تراکم."""
    try:
        raw = await file.read()
        img = Image.open(BytesIO(raw)).convert("RGBA")
        img = remove_bg_rgba(img, tolerance=tolerance)

        # واحد DST: هر 1 میلی‌متر = 10 واحد
        width_mm = max(5.0, float(width_cm) * 10.0)
        height_mm = max(5.0, float(height_cm) * 10.0)

        # مقیاس داخلی برای محاسبه دوخت (2 پیکسل در هر میلی‌متر)
        px_per_mm = 2.0
        work_w = max(20, min(320, int(round(width_mm * px_per_mm))))
        work_h = max(20, min(320, int(round(height_mm * px_per_mm))))
        work_img = img.resize((work_w, work_h), Image.Resampling.LANCZOS)

        arr = np.array(work_img, dtype=np.uint8)
        fg_mask = arr[:, :, 3] > 20
        if not np.any(fg_mask):
            return JSONResponse(status_code=400, content={"error": "هیچ طرحی روی تصویر پیدا نشد."})

        if color_mode == "auto":
            n_needles = estimate_auto_colors(arr[:, :, :3], fg_mask, max_colors=8)
        else:
            n_needles = max(1, min(15, int(needles)))

        rgb_img = Image.fromarray(arr[:, :, :3], mode="RGB")
        quant = rgb_img.quantize(colors=n_needles, method=Image.Quantize.MEDIANCUT)
        q_idx = np.array(quant, dtype=np.int32)

        # تنظیم فاصله ردیف‌ها و طول بخیه بر اساس نوع دوخت و پارچه
        step_val = max(0.20, min(2.0, float(step_mm)))
        if stitch_type == "puff3d":
            step_val = min(step_val, 0.28)
        elif stitch_type == "stipple":
            step_val = max(step_val, 0.75)

        if run_size == "high":
            step_val += 0.08
        elif run_size == "medium":
            step_val += 0.04

        stitch_len_mm = 3.0 if stitch_type != "running" else 2.5
        if stitch_type == "satin":
            stitch_len_mm = 4.0

        # تبدیل mm به مختصات DST (10 واحد در هر mm)
        scale_x = (width_mm * 10.0) / work_w
        scale_y = (height_mm * 10.0) / work_h

        pattern = pyembroidery.EmbPattern()
        total_stitches = 0
        used_colors = 0

        rad = math.radians(float(angle_deg))
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        diag = int(math.hypot(work_w, work_h))
        row_step_px = max(1.0, step_val * px_per_mm)
        seg_step_px = max(1.0, stitch_len_mm * px_per_mm)

        for ci in range(n_needles):
            cmask = fg_mask & (q_idx == ci)
            if np.sum(cmask) < 12:
                continue

            if used_colors > 0:
                pattern.color_change()
            elif stitch_type == "puff3d":
                pattern.stop()
            used_colors += 1

            cx, cy = work_w / 2.0, work_h / 2.0
            row_idx = 0
            y_r = -diag / 2.0
            while y_r <= diag / 2.0:
                x_r_vals = np.arange(-diag / 2.0, diag / 2.0 + 1.0, 1.0)
                if row_idx % 2 == 1:
                    x_r_vals = x_r_vals[::-1]

                runs = []
                in_run = False
                run_start = None
                last_pt = None

                for x_r in x_r_vals:
                    x = int(round(cx + x_r * cos_a - y_r * sin_a))
                    y = int(round(cy + x_r * sin_a + y_r * cos_a))
                    hit = 0 <= x < work_w and 0 <= y < work_h and cmask[y, x]
                    if hit:
                        if not in_run:
                            in_run = True
                            run_start = (x, y)
                        last_pt = (x, y)
                    else:
                        if in_run and run_start and last_pt:
                            runs.append((run_start, last_pt))
                        in_run = False

                if in_run and run_start and last_pt:
                    runs.append((run_start, last_pt))

                for (x0, y0), (x1, y1) in runs:
                    length = math.hypot(x1 - x0, y1 - y0)
                    steps = max(1, int(math.ceil(length / seg_step_px)))
                    pattern.jump_abs(int(round(x0 * scale_x)), int(round(y0 * scale_y)))
                    for s in range(steps + 1):
                        t = s / steps
                        px = x0 + (x1 - x0) * t
                        py = y0 + (y1 - y0) * t
                        pattern.stitch_abs(int(round(px * scale_x)), int(round(py * scale_y)))
                        total_stitches += 1
                        if stitch_type == "triple" and s < steps:
                            px2 = x0 + (x1 - x0) * (t + 0.5 / steps)
                            py2 = y0 + (y1 - y0) * (t + 0.5 / steps)
                            pattern.stitch_abs(int(round(px2 * scale_x)), int(round(py2 * scale_y)))
                            total_stitches += 1

                row_idx += 1
                y_r += row_step_px

        if total_stitches == 0:
            return JSONResponse(status_code=400, content={"error": "مسیر دوختی تولید نشد؛ اندازه طرح را بزرگ‌تر کنید."})

        pattern.end()

        out_buf = BytesIO()
        pyembroidery.write_dst(pattern, out_buf)
        out_buf.seek(0)

        return StreamingResponse(
            out_buf,
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": 'attachment; filename="elmin_design.dst"',
                "X-Elmin-Stitch-Count": str(total_stitches),
                "X-Elmin-Needle-Count": str(max(1, used_colors)),
            },
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
