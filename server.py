from io import BytesIO
import math
import zipfile
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image, ImageFilter
import numpy as np
import pyembroidery

app = FastAPI(title="Elmin Print & Embroidery API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Elmin-Stitch-Count", "X-Elmin-Needle-Count"],
)

DPI = 300

FABRIC_PRESETS = {
    "jersey_30_28": {"angle": 45.0, "step_mm": 0.45, "underlay": True, "label": "پنبه یکرو ۳۰ و ۲۸ (تیشرت)"},
    "jersey_lycra": {"angle": 45.0, "step_mm": 0.48, "underlay": True, "label": "پنبه یکرو لاکرا ۳۰ و ۲۸ (شلوار)"},
    "hoodie": {"angle": 40.0, "step_mm": 0.40, "underlay": True, "label": "دورس / هودی / پنبه ضخیم"},
    "tshirt": {"angle": 45.0, "step_mm": 0.45, "underlay": True, "label": "تیشرت نخی / لاکوست"},
    "denim": {"angle": 42.0, "step_mm": 0.38, "underlay": True, "label": "جین و کتان"},
    "nylon": {"angle": 40.0, "step_mm": 0.50, "underlay": False, "label": "شمعی / نایلون / بادگیر"},
    "leather": {"angle": 45.0, "step_mm": 0.58, "underlay": False, "label": "چرم طبیعی و مصنوعی"},
    "velvet": {"angle": 40.0, "step_mm": 0.38, "underlay": True, "label": "مخمل / حوله‌ای / بافت‌دار"},
}


def resize_cm(img: Image.Image, width_cm: float, height_cm: float) -> Image.Image:
    w_px = max(1, round((width_cm / 2.54) * DPI))
    h_px = max(1, round((height_cm / 2.54) * DPI))
    return img.resize((w_px, h_px), Image.Resampling.LANCZOS)


def simple_remove_bg(img: Image.Image, tolerance: int = 35) -> Image.Image:
    arr = np.array(img.convert("RGBA"))
    corners = np.array([
        arr[0, 0, :3],
        arr[0, -1, :3],
        arr[-1, 0, :3],
        arr[-1, -1, :3],
    ], dtype=float)
    bg_color = np.median(corners, axis=0)
    diff = np.linalg.norm(arr[:, :, :3].astype(float) - bg_color, axis=2)
    arr[diff <= tolerance, 3] = 0
    return Image.fromarray(arr, mode="RGBA")


def build_white_layer_image(img: Image.Image, choke_px: int = 1) -> Image.Image:
    alpha = img.convert("RGBA").split()[3]
    if choke_px > 0:
        size = choke_px * 2 + 1
        alpha = alpha.filter(ImageFilter.MinFilter(size=size))
    alpha_arr = np.array(alpha)
    white_arr = np.zeros((alpha_arr.shape[0], alpha_arr.shape[1], 4), dtype=np.uint8)
    white_arr[alpha_arr > 20] = [255, 255, 255, 255]
    return Image.fromarray(white_arr, mode="RGBA")


def save_image_buffer(img: Image.Image, out_format: str) -> tuple[BytesIO, str, str]:
    buf = BytesIO()
    fmt = out_format.lower().strip()
    if fmt in ("tif", "tiff"):
        img.save(buf, format="TIFF", dpi=(DPI, DPI), compression="tiff_lzw")
        buf.seek(0)
        return buf, "image/tiff", "tiff"
    img.save(buf, format="PNG", dpi=(DPI, DPI))
    buf.seek(0)
    return buf, "image/png", "png"


def extract_color_layers(img_rgba: Image.Image, max_colors: int, min_pixel_ratio: float = 0.01):
    arr = np.array(img_rgba.convert("RGBA"))
    alpha_mask = arr[:, :, 3] > 80
    if not np.any(alpha_mask):
        return []

    rgb = Image.fromarray(arr[:, :, :3], mode="RGB")
    quantized = rgb.quantize(colors=max(1, min(15, max_colors)), method=Image.Quantize.MEDIANCUT)
    q_arr = np.array(quantized)
    palette = quantized.getpalette()

    total_opaque = int(np.sum(alpha_mask))
    layers = []
    for idx in np.unique(q_arr[alpha_mask]):
        layer_mask = (q_arr == idx) & alpha_mask
        count = int(np.sum(layer_mask))
        if count / max(1, total_opaque) < min_pixel_ratio:
            continue
        r = palette[idx * 3]
        g = palette[idx * 3 + 1]
        b = palette[idx * 3 + 2]
        hex_color = f"#{r:02x}{g:02x}{b:02x}"
        layers.append((count, hex_color, layer_mask))

    if not layers:
        layers.append((total_opaque, "#000000", alpha_mask))

    layers.sort(key=lambda x: x[0], reverse=True)
    return [(hex_color, mask) for _, hex_color, mask in layers[:max_colors]]


def add_rotated_fill(pattern, mask: np.ndarray, scale: float, row_step: int, angle_deg: float, stitch_type: str):
    h, w = mask.shape
    cx, cy = w / 2.0, h / 2.0
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    diag = int(math.hypot(w, h))
    half = diag // 2
    step = max(1, row_step)

    for idx, v in enumerate(range(-half, half + 1, step)):
        line_pts = []
        u_step = 2 if stitch_type == "stipple" else 1
        for u in range(-half, half + 1, u_step):
            x = int(round(cx + u * cos_a - v * sin_a))
            y = int(round(cy + u * sin_a + v * cos_a))
            if 0 <= x < w and 0 <= y < h and mask[y, x]:
                if stitch_type == "stipple":
                    y_wave = max(0, min(h - 1, y + int(round(math.sin(u * 0.25) * 1.5))))
                    line_pts.append((x, y_wave))
                else:
                    line_pts.append((x, y))

        if not line_pts:
            continue

        segments = []
        curr = [line_pts[0]]
        for p in line_pts[1:]:
            if math.hypot(p[0] - curr[-1][0], p[1] - curr[-1][1]) <= 3.5:
                curr.append(p)
            else:
                if len(curr) >= 2:
                    segments.append(curr)
                curr = [p]
        if len(curr) >= 2:
            segments.append(curr)

        if idx % 2 == 1:
            segments.reverse()

        for seg in segments:
            if idx % 2 == 1:
                seg.reverse()
            sx, sy = int(seg[0][0] * scale), int(seg[0][1] * scale)
            pattern.add_stitch_absolute(pyembroidery.JUMP, sx, sy)

            if stitch_type == "triple":
                for p in seg:
                    pattern.add_stitch_absolute(pyembroidery.STITCH, int(p[0] * scale), int(p[1] * scale))
                for p in reversed(seg):
                    pattern.add_stitch_absolute(pyembroidery.STITCH, int(p[0] * scale), int(p[1] * scale))
                for p in seg:
                    pattern.add_stitch_absolute(pyembroidery.STITCH, int(p[0] * scale), int(p[1] * scale))
            elif stitch_type in ("satin", "puff3d"):
                for p in seg[::2]:
                    pattern.add_stitch_absolute(pyembroidery.STITCH, int(p[0] * scale), int(p[1] * scale))
            else:
                stride = 3 if stitch_type == "tatami" else 4
                for p in seg[::stride]:
                    pattern.add_stitch_absolute(pyembroidery.STITCH, int(p[0] * scale), int(p[1] * scale))
                pattern.add_stitch_absolute(pyembroidery.STITCH, int(seg[-1][0] * scale), int(seg[-1][1] * scale))


@app.get("/")
def health_check():
    return {"status": "ok", "service": "Elmin Print & Embroidery Studio"}


@app.post("/remove-bg")
async def remove_background(
    file: UploadFile = File(...),
    width_cm: float = Form(10.0),
    height_cm: float = Form(10.0),
    tolerance: int = Form(35),
    out_format: str = Form("png"),
):
    raw = await file.read()
    img = Image.open(BytesIO(raw)).convert("RGBA")
    img = simple_remove_bg(img, tolerance=tolerance)
    img = resize_cm(img, width_cm, height_cm)

    buf, media_type, ext = save_image_buffer(img, out_format)
    return StreamingResponse(
        buf,
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename=elmin_dtf.{ext}"},
    )


@app.post("/white-layer")
async def create_white_layer(
    file: UploadFile = File(...),
    width_cm: float = Form(10.0),
    height_cm: float = Form(10.0),
    tolerance: int = Form(35),
    choke_px: int = Form(1),
    mode: str = Form("dtf"),
    out_format: str = Form("png"),
):
    raw = await file.read()
    img = Image.open(BytesIO(raw)).convert("RGBA")
    img = simple_remove_bg(img, tolerance=tolerance)
    img = resize_cm(img, width_cm, height_cm)

    out = build_white_layer_image(img, choke_px=max(0, min(5, choke_px)))
    buf, media_type, ext = save_image_buffer(out, out_format)
    filename = f"elmin_{mode}_white_layer_{width_cm}x{height_cm}cm.{ext}"
    return StreamingResponse(
        buf,
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.post("/puff-mask")
async def create_puff_mask(
    file: UploadFile = File(...),
    width_cm: float = Form(10.0),
    height_cm: float = Form(10.0),
    tolerance: int = Form(35),
    out_format: str = Form("png"),
):
    raw = await file.read()
    img = Image.open(BytesIO(raw)).convert("RGBA")
    img = simple_remove_bg(img, tolerance=tolerance)
    img = resize_cm(img, width_cm, height_cm)

    arr = np.array(img)
    mask = np.zeros_like(arr)
    mask[arr[:, :, 3] > 20] = [0, 0, 0, 255]

    out = Image.fromarray(mask, mode="RGBA")
    buf, media_type, ext = save_image_buffer(out, out_format)
    return StreamingResponse(
        buf,
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename=elmin_puff_mask.{ext}"},
    )


@app.post("/dtf-bundle")
async def create_dtf_bundle(
    file: UploadFile = File(...),
    width_cm: float = Form(10.0),
    height_cm: float = Form(10.0),
    tolerance: int = Form(35),
    color_count: int = Form(4),
    choke_px: int = Form(1),
    mode: str = Form("dtf"),      # dtf یا puff
    out_format: str = Form("tiff"),  # png یا tiff
):
    """ساخت پکیج ZIP: تمام لایه‌های رنگی جداگانه + لایه آخر همیشه سفید (مثلاً ۴ رنگ => لایه ۵ سفید)"""
    raw = await file.read()
    img = Image.open(BytesIO(raw)).convert("RGBA")
    img = simple_remove_bg(img, tolerance=tolerance)
    img = resize_cm(img, width_cm, height_cm)

    arr = np.array(img)
    color_count = max(1, min(12, color_count))
    layers = extract_color_layers(img, max_colors=color_count, min_pixel_ratio=0.005)
    ext = "tiff" if out_format.lower().strip() in ("tif", "tiff") else "png"

    zip_buf = BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # فایل کامل رنگی برای مرجع چاپخانه
        full_buf, _, _ = save_image_buffer(img, ext)
        zf.writestr(f"00_FULL_COLOR_REFERENCE.{ext}", full_buf.getvalue())

        # لایه‌های رنگی جداگانه (1 تا N)
        for i, (hex_color, mask) in enumerate(layers, start=1):
            layer_arr = np.zeros_like(arr)
            layer_arr[mask] = arr[mask]
            layer_img = Image.fromarray(layer_arr, mode="RGBA")
            l_buf, _, _ = save_image_buffer(layer_img, ext)
            safe_hex = hex_color.replace("#", "")
            zf.writestr(f"{i:02d}_COLOR_LAYER_{i}_{safe_hex}.{ext}", l_buf.getvalue())

        # لایه آخر = همیشه سفید (مثلاً اگر ۴ رنگ باشد، می‌شود لایه 05)
        white_layer_num = len(layers) + 1
        white_img = build_white_layer_image(img, choke_px=max(0, min(5, choke_px)))
        w_buf, _, _ = save_image_buffer(white_img, ext)
        zf.writestr(f"{white_layer_num:02d}_FINAL_WHITE_LAYER.{ext}", w_buf.getvalue())

        # در حالت برجسته، ماسک Puff هم اضافه می‌شود
        if mode == "puff":
            mask_arr = np.zeros_like(arr)
            mask_arr[arr[:, :, 3] > 20] = [0, 0, 0, 255]
            mask_img = Image.fromarray(mask_arr, mode="RGBA")
            m_buf, _, _ = save_image_buffer(mask_img, ext)
            zf.writestr(f"{white_layer_num + 1:02d}_PUFF_EMBOSS_MASK.{ext}", m_buf.getvalue())

    zip_buf.seek(0)
    filename = f"elmin_{mode}_{len(layers)}colors_plus_white_{ext}.zip"
    return StreamingResponse(
        zip_buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.post("/to-dst")
async def image_to_dst(
    file: UploadFile = File(...),
    width_cm: float = Form(8.0),
    step_mm: float = Form(0.45),
    tolerance: int = Form(35),
    fabric: str = Form("jersey_30_28"),
    stitch_type: str = Form("tatami"),
    angle_deg: float = Form(45.0),
    needles: int = Form(1),
    color_mode: str = Form("auto"),
    run_size: str = Form("low"),
):
    raw = await file.read()
    img = Image.open(BytesIO(raw)).convert("RGBA")
    img = simple_remove_bg(img, tolerance=tolerance)

    preset = FABRIC_PRESETS.get(fabric, FABRIC_PRESETS["jersey_30_28"])
    effective_angle = angle_deg if angle_deg > 0 else preset["angle"]
    effective_step_mm = 0.24 if stitch_type == "puff3d" else (step_mm if step_mm > 0 else preset["step_mm"])

    if color_mode == "auto":
        max_colors = 3 if run_size == "high" else (5 if run_size == "medium" else 8)
    else:
        max_colors = max(1, min(15, needles))

    aspect = img.height / max(1, img.width)
    target_w = 140
    target_h = max(1, int(target_w * aspect))
    small = img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    layers = extract_color_layers(small, max_colors=max_colors, min_pixel_ratio=0.015)
    detected_needles = len(layers)

    total_w_units = width_cm * 100.0
    scale = total_w_units / target_w
    row_step = max(1, int(round((effective_step_mm * 10.0) / max(0.1, scale))))

    pattern = pyembroidery.EmbPattern()
    for i, (hex_color, layer_mask) in enumerate(layers):
        pattern.add_thread({"hex": hex_color, "name": f"Elmin Needle {i + 1}"})
        if i > 0:
            pattern.add_command(pyembroidery.COLOR_CHANGE)

        if preset["underlay"] and stitch_type in ("tatami", "satin", "puff3d"):
            add_rotated_fill(
                pattern,
                layer_mask,
                scale,
                max(2, row_step * (4 if stitch_type == "puff3d" else 3)),
                effective_angle + 90.0,
                "running",
            )

        if stitch_type == "puff3d":
            pattern.add_command(pyembroidery.STOP)

        add_rotated_fill(pattern, layer_mask, scale, row_step, effective_angle, stitch_type)

    pattern.end()

    stitch_count = sum(1 for st in pattern.stitches if st[2] == pyembroidery.STITCH)

    buf = BytesIO()
    pyembroidery.write_dst(pattern, buf)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f"attachment; filename=elmin_{fabric}_{stitch_type}_{detected_needles}n_{stitch_count}st.dst",
            "X-Elmin-Stitch-Count": str(stitch_count),
            "X-Elmin-Needle-Count": str(detected_needles),
        },
    )
