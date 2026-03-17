"""
=============================================================================
 STEP 4 - REAL-TIME WEBCAM GESTURE RECOGNITION
=============================================================================
 Hand Gesture Recognition using CNN  |  LeapGestRecog Dataset
=============================================================================
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH   = "gesture_model.h5"
IMG_SIZE     = 64
CONFIDENCE_THRESHOLD = 0.6

ROI_TOP       = 100
ROI_BOTTOM    = 400
ROI_LEFT      = 350
ROI_RIGHT     = 650

try:
    CLASS_NAMES = np.load("class_names.npy", allow_pickle=True)
except FileNotFoundError:
    CLASS_NAMES = ["palm", "l", "fist"]

def preprocess_frame(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    normalized = resized.astype("float32") / 255.0
    processed = normalized.reshape(1, IMG_SIZE, IMG_SIZE, 1)
    return processed

def main():
    print("[INFO] Loading model from", MODEL_PATH)
    model = load_model(MODEL_PATH)
    print("[INFO] Model loaded successfully!")
    print(f"[INFO] Class names: {list(CLASS_NAMES)}")
    print("[INFO] Press 'q' to quit the webcam feed.\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        cv2.rectangle(frame, (ROI_LEFT, ROI_TOP), (ROI_RIGHT, ROI_BOTTOM), (0, 255, 0), 2)
        cv2.putText(frame, "Place hand here", (ROI_LEFT, ROI_TOP - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        roi = frame[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]
        processed = preprocess_frame(roi)

        prediction = model.predict(processed, verbose=0)
        class_idx  = np.argmax(prediction[0])
        confidence = prediction[0][class_idx]
        label      = CLASS_NAMES[class_idx]

        if confidence >= CONFIDENCE_THRESHOLD:
            color = (0, 255, 0)
            text = f"{label} ({confidence * 100:.1f}%)"
        else:
            color = (0, 0, 255)
            text = f"Uncertain ({confidence * 100:.1f}%)"

        cv2.putText(frame, text, (ROI_LEFT, ROI_BOTTOM + 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.imshow("Hand Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Webcam released.")

if __name__ == "__main__":
    main()
