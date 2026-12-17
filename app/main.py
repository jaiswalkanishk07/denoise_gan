import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from app import predict

MAX_BYTES = 10 * 1024 * 1024   # 10 MB upload limit
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

app = FastAPI(title="GAN Image Denoiser")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def home():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "models": list(predict.MODEL_FILES.keys())}


@app.post("/denoise")
def denoise(file: UploadFile = File(...), model: str = Form("ae"), sharpen: float = Form(0.0)):
    if model not in predict.MODEL_FILES:
        raise HTTPException(status_code=400, detail="model must be 'ae' or 'gan'")
    if sharpen < 0.0 or sharpen > 2.0:
        raise HTTPException(status_code=400, detail="sharpen must be between 0 and 2")

    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB")
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        png_bytes, size, resized = predict.denoise_bytes(data, model, sharpen)
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read this file as an image")

    headers = {
        "X-Output-Width": str(size[0]),
        "X-Output-Height": str(size[1]),
        "X-Resized": "yes" if resized else "no",
    }
    return Response(content=png_bytes, media_type="image/png", headers=headers)
