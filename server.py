from io import BytesIO
import math
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image
import numpy as np
import pyembroidery

app = FastAPI(title="Elmin Print & Embroidery API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DPI = 300

# تنظیمات خودکار بر اساس جنس پارچه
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


def add_rotated_fill(pattern, mask: np.ndarray, scale: float, row_step: int, angle_deg: float, stitch_type: str):
    """تولید بخیه با زاویه دلخواه (مثل ۴۰ و ۴۵ درجه تاتامی) روی ماسک طرح"""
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
                    y_wave = y + int(round(math.sin(u * 0.25) * 1.5))
                    y_wave = max(0, min(h - 1, y_wave))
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
            elif stitch_type == "satin":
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
):
    raw = await file.read()
    img = Image.open(BytesIO(raw)).convert("RGBA")
    img = simple_remove_bg(img, tolerance=tolerance)
    img = resize_cm(img, width_cm, height_cm)

    buf = BytesIO()
    img.save(buf, format="PNG", dpi=(DPI, DPI))
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="image/png",
        headers={"Content-Disposition": "attachment; filename=elmin_dtf.png"},
    )


@app.post("/puff-mask")
async def create_puff_mask(
    file: UploadFile = File(...),
    width_cm: float = Form(10.0),
    height_cm: float = Form(10.0),
    tolerance: int = Form(35),
):
    raw = await file.read()
    img = Image.open(BytesIO(raw)).convert("RGBA")
    img = simple_remove_bg(img, tolerance=tolerance)
    img = resize_cm(img, width_cm, height_cm)

    arr = np.array(img)
    mask = np.zeros_like(arr)
    opaque = arr[:, :, 3] > 20
    mask[opaque] = [0, 0, 0, 255]

    out = Image.fromarray(mask, mode="RGBA")
    buf = BytesIO()
    out.save(buf, format="PNG", dpi=(DPI, DPI))
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="image/png",
        headers={"Content-Disposition": "attachment; filename=elmin_puff_mask.png"},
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
):
    raw = await file.read()
    img = Image.open(BytesIO(raw)).convert("RGBA")
    img = simple_remove_bg(img, tolerance=tolerance)

    preset = FABRIC_PRESETS.get(fabric, FABRIC_PRESETS["jersey_30_28"])
    effective_angle = angle_deg if angle_deg > 0 else preset["angle"]
    effective_step_mm = step_mm if step_mm > 0 else preset["step_mm"]

    aspect = img.height / max(1, img.width)
    target_w = 140
    target_h = max(1, int(target_w * aspect))
    small = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    arr = np.array(small)
    mask = arr[:, :, 3] > 80

    total_w_units = width_cm * 100.0
    scale = total_w_units / target_w
    row_step = max(1, int(round((effective_step_mm * 10.0) / max(0.1, scale))))

    pattern = pyembroidery.EmbPattern()
    pattern.add_thread({"hex": "#000000", "name": f"Elmin {stitch_type}"})

    if preset["underlay"] and stitch_type in ("tatami", "satin"):
        add_rotated_fill(
            pattern,
            mask,
            scale,
            max(2, row_step * 3),
            effective_angle + 90.0,
            "running",
        )

    add_rotated_fill(pattern, mask, scale, row_step, effective_angle, stitch_type)

    pattern.end()

    buf = BytesIO()
    pyembroidery.write_dst(pattern, buf)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f"attachment; filename=elmin_{fabric}_{stitch_type}.dst"},
    )
