import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
from pathlib import Path
import sys
# =============================
# CONFIG
# =============================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "dog_emotion_model.keras"  
IMG_SIZE = 224
CLASS_NAMES = ["angry", "happy", "sad", "relaxed"]

# =============================
# LOAD MODEL
# =============================

model = tf.keras.models.load_model(MODEL_PATH)

# =============================
# FASTAPI APP
# =============================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================
# IMAGE PREPROCESS FUNCTION
# =============================

def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

# =============================
# ROUTES
# =============================

@app.get("/")
def home():
    return {"message": "Emotion Detection API Running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    processed_image = preprocess_image(contents)

    predictions = model.predict(processed_image)
    predicted_class = CLASS_NAMES[np.argmax(predictions)]

    return {
        "emotion": predicted_class,
        "confidence": float(np.max(predictions))
    }
