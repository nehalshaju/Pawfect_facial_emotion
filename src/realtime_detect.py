# src/realtime_detect.py
import cv2
import tensorflow as tf
import numpy as np
import time
import os

MODEL_PATH = "models/dog_emotion_model.h5"
IMG_SIZE = (128,128)

model = tf.keras.models.load_model(MODEL_PATH)
class_labels = sorted([d for d in os.listdir("data") if os.path.isdir(os.path.join("data", d))])
print("Labels:", class_labels)

cap = cv2.VideoCapture(0)  # 0 = default camera
if not cap.isOpened():
    raise RuntimeError("Could not open camera")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Optionally detect dog face first (Haar cascade) — skip for now and use full frame
    img = cv2.resize(frame, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
    inp = np.expand_dims(img, axis=0)
    pred = model.predict(inp)[0]
    idx = np.argmax(pred)
    label = class_labels[idx]
    score = pred[idx]

    text = f"{label} ({score:.2f})"
    cv2.putText(frame, text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Dog Emotion Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
