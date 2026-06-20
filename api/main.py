"""
FastAPI backend for AgriVision.

Usage:
    uvicorn api.main:app --reload
"""

import io
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from api.predict import predict_disease

app = FastAPI(title="AgriVision API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=422, detail="File must be an image.")

    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    result = predict_disease(image)
    return result
