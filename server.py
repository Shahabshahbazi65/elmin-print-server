from io import BytesIO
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


def resize_cm(img: Image.Image, width_cm: float, height_cm: float) -> Image.Image:
    w_px = max(1, round((width_cm / 2.54) * DPI))
    h_px = max(1, round((height_cm / 2.54) * DPI))
    return img.resize((w_px, h_px), Image.Resampling.LANCZOS)


def simple_remove_bg(img: Image.Image, tolerance: int = 35) -> Image.Image:
    arr = np.array(img.convert("RGBA"))
    # نمونه‌برداری رنگ پس‌زمینه از ۴ گوشه عکس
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
    step_mm: float = Form(1.5),
    tolerance: int = Form(35),
):
    raw = await file.read()
    img = Image.open(BytesIO(raw)).convert("RGBA")
    img = simple_remove_bg(img, tolerance=tolerance)

    aspect = img.height / max(1, img.width)
    target_w = 120
    target_h = max(1, int(target_w * aspect))
    small = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    arr = np.array(small)

    total_w_units = width_cm * 100
    scale = total_w_units / target_w
    row_step = max(1, int(round((step_mm * 10) / max(0.1, scale))))

    pattern = pyembroidery.EmbPattern()
    pattern.add_thread({"hex": "#000000", "name": "Elmin Main"})

    for y in range(0, target_h, row_step):
        xs = np.where(arr[y, :, 3] > 80)[0]
        if len(xs) == 0:
            continue
        if (y // row_step) % 2 == 1:
            xs = xs[::-1]

        pattern.add_stitch_absolute(pyembroidery.JUMP, int(xs[0] * scale), int(y * scale))
        for x in xs:
            pattern.add_stitch_absolute(pyembroidery.STITCH, int(x * scale), int(y * scale))

    pattern.end()

    buf = BytesIO()
    pyembroidery.write_dst(pattern, buf)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/octet-stream",
        headers={"Content-Disposition": "attachment; filename=elmin_embroidery.dst"},
    )
