import base64
import os
import re
from io import BytesIO
from typing import List, Tuple

import numpy as np
import pyembroidery
import requests
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image, ImageEnhance, ImageOps

app = FastAPI(title="Elmin Print & Embroidery Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DPI = 300

# تنظیمات تخصصی ۷ پروفایل پارچه برای گلدوزی
FABRIC_PROFILES = {
    "jersey_30": {
        "label": "پنبه یکرو ۳۰ (تیشرت)",
        "density_mm": 0.42,
        "pull_comp_mm": 0.35,
        "underlay": "center_edge",
        "row_step": 1,
        "stabilizer": "لایی کات‌اِوی (بریدنی)",
        "needle": "سرگرد 70/10 یا 75/11",
    },
    "jersey_28": {
        "label": "پنبه یکرو ۲۸ (تیشرت)",
        "density_mm": 0.40,
        "pull_comp_mm": 0.32,
        "underlay": "center_edge",
        "row_step": 1,
        "stabilizer": "لایی کات‌اِوی (بریدنی)",
        "needle": "سرگرد 70/10 یا 75/11",
    },
    "lycra_30": {
        "label": "پنبه یکرو لاکرا ۳۰ (شلوار)",
        "density_mm": 0.45,
        "pull_comp_mm": 0.45,
        "underlay": "zigzag",
        "row_step": 2,
        "stabilizer": "لایی کات‌اِوی محکم",
        "needle": "سرگرد 75/11",
    },
    "lycra_28": {
        "label": "پنبه یکرو لاکرا ۲۸ (شلوار)",
        "density_mm": 0.43,
        "pull_comp_mm": 0.42,
        "underlay": "zigzag",
        "row_step": 2,
        "stabilizer": "لایی کات‌اِوی محکم",
        "needle": "سرگرد 75/11",
    },
    "interlock": {
        "label": "پنبه دورو (Interlock)",
        "density_mm": 0.40,
        "pull_comp_mm": 0.30,
        "underlay": "edge_zigzag",
        "row_step": 1,
        "stabilizer": "لایی کات‌اِوی یا تیر‌اِوی محکم",
        "needle": "سرگرد 75/11",
    },
    "dors_2": {
        "label": "دورس دو نخ",
        "density_mm": 0.38,
        "pull_comp_mm": 0.35,
        "underlay": "edge_tatami",
        "row_step": 1,
        "stabilizer": "لایی کات‌اِوی + سلفون آب‌شو (در صورت پرز)",
        "needle": "سرگرد 75/11",
    },
    "dors_3": {
        "label": "دورس سه نخ (ضخیم)",
        "density_mm": 0.36,
        "pull_comp_mm": 0.38,
        "underlay": "double_zigzag",
        "row_step": 1,
        "stabilizer": "لایی کات‌اِوی ضخیم + سلفون آب‌شو روی طرح",
        "needle": "سرگرد 75/11 یا 80/12",
    },
}


def remove_bg_rgba(img: Image.Image, tolerance: int = 40) -> Image.Image:
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.int16)
    h, w, _ = arr.shape
    corners = [arr[0, 0, :3], arr[0, w - 1, :3], arr[h - 1, 0, :3], arr[h - 1, w - 1, :3]]
    bg = np.median(corners, axis=0)
    dist = np.sqrt(np.sum((arr[:, :, :3] - bg) ** 2, axis=2))
    mask = dist <= tolerance
    arr[mask, 3] = 0
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def resize_cm_to_px(img: Image.Image, width_cm: float, dpi: int = DPI) -> Image.Image:
    target_w = max(50, int(round((width_cm / 2.54) * dpi)))
    ratio = img.height / max(1, img.width)
    target_h = max(50, int(round(target_w * ratio)))
    return img.resize((target_w, target_h), Image.Resampling.LANCZOS)


def apply_embroidery_effect_rgba(img: Image.Image, level: int = 2) -> Image.Image:
    """ایجاد بافت چاپی گلدوزی‌نما به شکل بهینه (بدون مصرف حافظه زیاد)."""
    rgba = img.convert("RGBA")
    w, h = rgba.size

    r, g, b, a = rgba.split()
    rgb = Image.merge("RGB", (r, g, b))
    rgb = ImageEnhance.Color(rgb).enhance(1.18 + level * 0.05)
    rgb = ImageEnhance.Contrast(rgb).enhance(1.15 + level * 0.06)
    rgb = ImageEnhance.Sharpness(rgb).enhance(1.25 + level * 0.15)

    tile_size = max(16, 24 + level * 8)
    ty, tx = np.mgrid[0:tile_size, 0:tile_size].astype(np.float32)
    freq = max(3.0, 7.0 - level)
    wave = np.sin((tx + ty * 0.85) * (2.0 * np.pi / freq))
    cross = np.cos((tx * 0.25 - ty) * (2.0 * np.pi / (freq * 2.2)))
    strength = 10.0 + level * 5.0
    tile_tex = (wave * 0.72 + cross * 0.28) * strength

    tex_tile = Image.fromarray(np.clip(128.0 + tile_tex, 0, 255).astype(np.uint8), mode="L")
    tex_full = Image.new("L", (w, h), 128)
    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            tex_full.paste(tex_tile, (x, y))

    rgb_arr = np.array(rgb, dtype=np.float32)
    tex_arr = (np.array(tex_full, dtype=np.float32) - 128.0) / 128.0
    a_arr = np.array(a, dtype=np.uint8)
    opaque = a_arr > 20

    for c in range(3):
        rgb_arr[:, :, c] = np.where(
            opaque,
            np.clip(rgb_arr[:, :, c] + tex_arr * strength, 0, 255),
            rgb_arr[:, :, c],
        )

    alpha_clean = np.where(a_arr >= 110, 255, 0).astype(np.uint8)
    out = np.dstack([rgb_arr.astype(np.uint8), alpha_clean])
    return Image.fromarray(out, mode="RGBA")


def detect_dominant_colors(img: Image.Image, max_colors: int = 6) -> List[Tuple[int, int, int]]:
    rgba = img.convert("RGBA")
    arr = np.array(rgba)
    opaque = arr[arr[:, :, 3] > 120][:, :3]
    if len(opaque) == 0:
        return [(0, 0, 0)]
    sample = Image.fromarray(opaque.reshape(-1, 1, 3), mode="RGB")
    quant = sample.quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT).convert("RGB")
    colors = quant.getcolors(maxcolors=max_colors * 4) or []
    colors.sort(key=lambda x: x[0], reverse=True)
    return [c[1] for c in colors[:max_colors]]


def translate_fa_to_en(text: str) -> str:
    """ترجمه خودکار دستور فارسی به انگلیسی قبل از ارسال به هوش مصنوعی."""
    text = text.strip()
    if not text or not re.search(r"[\u0600-\u06FF]", text):
        return text
    try:
        r = requests.get(
            "https://api.mymemory.translated.net/get",
            params={"q": text, "langpair": "fa|en"},
            timeout=10,
        )
        if r.status_code == 200:
            translated = (r.json().get("responseData") or {}).get("translatedText", "").strip()
            if translated:
                return translated
    except Exception:
        pass
    return text


def smart_local_flatten(raw_bytes: bytes) -> bytes:
    """صاف‌سازی و تمیزکاری هوشمند محلی (رایگان و بدون نیاز به API)."""
    img = Image.open(BytesIO(raw_bytes)).convert("RGBA")
    img = remove_bg_rgba(img, tolerance=42)

    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    bg.alpha_composite(img)
    rgb = bg.convert("RGB")

    rgb = ImageOps.autocontrast(rgb, cutoff=2)
    rgb = ImageEnhance.Contrast(rgb).enhance(1.35)
    rgb = ImageEnhance.Sharpness(rgb).enhance(1.6)
    rgb = ImageEnhance.Color(rgb).enhance(1.15)

    arr = np.array(rgb, dtype=np.uint8)
    light_mask = (arr[:, :, 0] > 218) & (arr[:, :, 1] > 218) & (arr[:, :, 2] > 218)
    arr[light_mask] = [255, 255, 255]

    out = Image.fromarray(arr, mode="RGB")
    buf = BytesIO()
    out.save(buf, format="PNG", dpi=(DPI, DPI))
    return buf.getvalue()


def call_hf_image_edit(raw_bytes: bytes, prompt: str):
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if not hf_token:
        return None

    model = os.getenv("HF_MODEL", "timbrooks/instruct-pix2pix").strip()
    url = f"https://router.huggingface.co/hf-inference/models/{model}"
    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Content-Type": "application/json",
    }
    b64_in = base64.b64encode(raw_bytes).decode("utf-8")
    payload = {"inputs": b64_in, "parameters": {"prompt": prompt}}

    try:
        r = requests.post(url, headers=headers, json=payload, timeout=90)
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("image/"):
            return r.content
    except Exception:
        pass
    return None


def add_rect_outline_stitches(pattern: pyembroidery.EmbPattern, x0: int, y0: int, x1: int, y1: int, step: int = 20):
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        dist = max(1, int(((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5))
        steps = max(1, dist // step)
        for s in range(steps + 1):
            px = int(ax + (bx - ax) * (s / steps))
            py = int(ay + (by - ay) * (s / steps))
            cmd = pyembroidery.JUMP if (i == 0 and s == 0) else pyembroidery.STITCH
            pattern.add_stitch_absolute(cmd, px, py)


def add_underlay_grid(
    pattern: pyembroidery.EmbPattern,
    mask: np.ndarray,
    scale_x: float,
    scale_y: float,
    half_w: float,
    half_h: float,
    step: int = 4,
):
    """افزودن زیرسازی (آندرلی) عمودی/شبکه‌ای برای دورو و دورس."""
    grid_h, grid_w = mask.shape
    first_pt = True
    for x in range(0, grid_w, step):
        col_ys = np.where(mask[:, x])[0]
        if len(col_ys) < 2:
            continue
        px = int(x * scale_x - half_w)
        y_start = int(col_ys[0] * scale_y - half_h)
        y_end = int(col_ys[-1] * scale_y - half_h)
        if first_pt:
            pattern.add_stitch_absolute(pyembroidery.JUMP, px, y_start)
            first_pt = False
        else:
            pattern.add_stitch_absolute(pyembroidery.STITCH, px, y_start)
        pattern.add_stitch_absolute(pyembroidery.STITCH, px, y_end)


@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "Elmin Print & Embroidery Server",
        "hf_configured": bool(os.getenv("HF_TOKEN", "").strip()),
        "fabrics": list(FABRIC_PROFILES.keys()),
    }


@app.post("/prepare-dtf")
async def prepare_dtf(
    file: UploadFile = File(...),
    width_cm: float = Form(25.0),
    remove_bg: bool = Form(True),
    dtf_type: str = Form("standard"),  # standard | raised | embroidery
    emboss_level: int = Form(2),       # 1 تا 3
):
    try:
        raw = await file.read()
        img = Image.open(BytesIO(raw)).convert("RGBA")
        if remove_bg:
            img = remove_bg_rgba(img, tolerance=40)

        safe_width = max(2.0, min(40.0, float(width_cm)))
        img = resize_cm_to_px(img, width_cm=safe_width, dpi=DPI)
        level = max(1, min(3, int(emboss_level)))

        if dtf_type == "raised":
            r, g, b, a = img.split()
            rgb = Image.merge("RGB", (r, g, b))
            rgb = ImageEnhance.Contrast(rgb).enhance(1.18 + (level * 0.08))
            rgb = ImageEnhance.Sharpness(rgb).enhance(1.4 + (level * 0.25))
            rgb = ImageEnhance.Color(rgb).enhance(1.12)

            a_arr = np.array(a, dtype=np.uint8)
            threshold = max(90, 140 - level * 15)
            a_clean = Image.fromarray(np.where(a_arr >= threshold, 255, 0).astype(np.uint8), mode="L")
            img = Image.merge("RGBA", (*rgb.split(), a_clean))
            filename = f"elmin-dtf-raised-lvl{level}-300dpi.png"

        elif dtf_type == "embroidery":
            img = apply_embroidery_effect_rgba(img, level=level).convert("RGBA")
            filename = f"elmin-dtf-embroidery-lvl{level}-300dpi.png"

        else:
            filename = "elmin-dtf-standard-300dpi.png"

        buf = BytesIO()
        img.save(buf, format="PNG", dpi=(DPI, DPI))
        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"خطا در آماده‌سازی DTF: {str(e)}"})


@app.post("/analyze-embroidery")
async def analyze_embroidery(
    file: UploadFile = File(...),
    fabric: str = Form("jersey_30"),
    width_cm: float = Form(10.0),
    max_colors: int = Form(6),
    applique: bool = Form(False),
):
    raw = await file.read()
    img = Image.open(BytesIO(raw)).convert("RGBA")
    img = remove_bg_rgba(img, tolerance=40)
    colors = detect_dominant_colors(img, max_colors=max(1, min(12, max_colors)))
    profile = FABRIC_PROFILES.get(fabric, FABRIC_PROFILES["jersey_30"])
    height_cm = round(width_cm * (img.height / max(1, img.width)), 2)

    return {
        "fabric": profile["label"],
        "width_cm": width_cm,
        "height_cm": height_cm,
        "density_mm": profile["density_mm"],
        "pull_comp_mm": profile["pull_comp_mm"],
        "underlay": profile["underlay"],
        "stabilizer": profile["stabilizer"],
        "needle": profile["needle"],
        "applique": applique,
        "needle_count": len(colors),
        "colors_hex": [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in colors],
    }


@app.post("/generate-dst")
async def generate_dst(
    file: UploadFile = File(...),
    width_cm: float = Form(10.0),
    fabric: str = Form("jersey_30"),
    max_colors: int = Form(6),
    stitch_mode: str = Form("auto"),
    applique: bool = Form(False),
):
    raw = await file.read()
    img = Image.open(BytesIO(raw)).convert("RGBA")
    img = remove_bg_rgba(img, tolerance=40)
    profile = FABRIC_PROFILES.get(fabric, FABRIC_PROFILES["jersey_30"])

    target_w_mm = max(20.0, float(width_cm) * 10.0)
    target_h_mm = target_w_mm * (img.height / max(1, img.width))

    grid_w = 120
    grid_h = max(20, int(round(grid_w * (img.height / max(1, img.width)))))
    small = img.resize((grid_w, grid_h), Image.Resampling.LANCZOS)
    arr = np.array(small)
    alpha = arr[:, :, 3] > 110
    rgb = arr[:, :, :3]

    colors = detect_dominant_colors(small, max_colors=max(1, min(12, max_colors)))
    scale_x = (target_w_mm * 10.0) / max(1, grid_w)
    scale_y = (target_h_mm * 10.0) / max(1, grid_h)
    half_w = (target_w_mm * 10.0) / 2.0
    half_h = (target_h_mm * 10.0) / 2.0

    row_step = profile.get("row_step", 1)
    pull_units = int(round(profile["pull_comp_mm"] * 10.0))
    underlay_type = profile.get("underlay", "center_edge")

    pattern = pyembroidery.EmbPattern()

    if applique:
        ys, xs = np.where(alpha)
        if len(xs) > 0:
            bx0 = int(xs.min() * scale_x - half_w)
            by0 = int(ys.min() * scale_y - half_h)
            bx1 = int(xs.max() * scale_x - half_w)
            by1 = int(ys.max() * scale_y - half_h)
            add_rect_outline_stitches(pattern, bx0, by0, bx1, by1, step=22)
            pattern.add_command(pyembroidery.STOP)
            add_rect_outline_stitches(pattern, bx0, by0, bx1, by1, step=14)
            pattern.add_command(pyembroidery.COLOR_CHANGE)

    for c_idx, (cr, cg, cb) in enumerate(colors):
        if c_idx > 0:
            pattern.add_command(pyembroidery.COLOR_CHANGE)

        dists = np.sqrt(
            (rgb[:, :, 0].astype(np.float32) - cr) ** 2
            + (rgb[:, :, 1].astype(np.float32) - cg) ** 2
            + (rgb[:, :, 2].astype(np.float32) - cb) ** 2
        )
        mask = alpha if len(colors) == 1 else (alpha & (dists < 65.0))

        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue

        if underlay_type in ("edge_zigzag", "edge_tatami", "double_zigzag"):
            u_step = 3 if underlay_type == "double_zigzag" else 5
            add_underlay_grid(pattern, mask, scale_x, scale_y, half_w, half_h, step=u_step)

        use_satin = stitch_mode == "satin" or (stitch_mode == "auto" and len(xs) < (grid_w * grid_h * 0.08))

        first_point = True
        for y in range(0, grid_h, row_step):
            row_xs = np.where(mask[y])[0]
            if len(row_xs) == 0:
                continue

            splits = np.where(np.diff(row_xs) > 2)[0] + 1
            segments = np.split(row_xs, splits)
            if (y // row_step) % 2 == 1:
                segments = segments[::-1]

            for seg in segments:
                if len(seg) < 1:
                    continue
                x_start = int(seg[0] * scale_x - half_w - pull_units)
                x_end = int(seg[-1] * scale_x - half_w + pull_units)
                py = int(y * scale_y - half_h)

                if first_point:
                    pattern.add_stitch_absolute(pyembroidery.JUMP, x_start, py)
                    first_point = False
                else:
                    pattern.add_stitch_absolute(pyembroidery.STITCH, x_start, py)

                if use_satin or (x_end - x_start) <= 35:
                    pattern.add_stitch_absolute(pyembroidery.STITCH, x_end, py)
                else:
                    span = max(1, x_end - x_start)
                    steps = max(2, span // 32)
                    for s in range(1, steps + 1):
                        px = int(x_start + span * (s / steps))
                        pattern.add_stitch_absolute(pyembroidery.STITCH, px, py)

    pattern.add_command(pyembroidery.END)

    buf = BytesIO()
    pyembroidery.write_dst(pattern, buf)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="elmin-embroidery.dst"'},
    )


@app.post("/ai-flatten")
async def ai_flatten_design(file: UploadFile = File(...)):
    raw = await file.read()
    prompt = (
        "Extract ONLY the printed graphic design from this photo, flatten it straight in 2D, "
        "remove fabric wrinkles and shadows, sharp clean artwork on pure white background."
    )
    hf_out = call_hf_image_edit(raw, prompt)
    if hf_out:
        return StreamingResponse(BytesIO(hf_out), media_type="image/png")

    local_out = smart_local_flatten(raw)
    return StreamingResponse(BytesIO(local_out), media_type="image/png")


@app.post("/ai-edit")
async def ai_edit_design(file: UploadFile = File(...), instruction: str = Form(...)):
    raw = await file.read()
    inst = instruction.strip()
    if not inst:
        return JSONResponse(status_code=400, content={"error": "لطفاً دستور ویرایش را بنویسید."})

    en_prompt = translate_fa_to_en(inst)
    hf_out = call_hf_image_edit(raw, en_prompt)
    if hf_out:
        return StreamingResponse(BytesIO(hf_out), media_type="image/png")

    return JSONResponse(
        status_code=503,
        content={
            "error": (
                f"دستور ترجمه‌شده: {en_prompt}\n"
                "پاسخی از سرویس هوش مصنوعی دریافت نشد. "
                "کلید HF_TOKEN و موجودی حساب Hugging Face را در Render بررسی کنید. "
                "دکمه «صاف کردن طرح» بدون نیاز به API کار می‌کند."
            )
        },
    )
