# test_asl_landmark_model.py
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import pyttsx3
import time

# Load your model
model = load_model("models/asl_mlp_model.h5")
print("✅ Model loaded successfully!")
print("Expected input:", model.input_shape)

# Labels (A-Z)
labels = [chr(ord('A') + i) for i in range(26)]

# Mediapipe hands setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Speech
engine = pyttsx3.init()
last_spoken = ""
speak_delay = 1.5
last_speak_time = 0

cap = cv2.VideoCapture(0)
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Convert to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract 21 (x, y) landmarks → 42 features
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y])  # normalized coords

            # Convert to numpy array (1, 42)
            features = np.array(landmarks).reshape(1, 42)

            # Predict
            preds = model.predict(features)
            pred_idx = np.argmax(preds)
            pred_label = labels[pred_idx]
            confidence = preds[0][pred_idx]

            # Display
            cv2.putText(frame, f"{pred_label} ({confidence*100:.1f}%)", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

            # Speak result every few seconds
            if confidence > 0.7 and (time.time() - last_speak_time > speak_delay):
                if pred_label != last_spoken:
                    engine.say(pred_label)
                    engine.runAndWait()
                    last_spoken = pred_label
                    last_speak_time = time.time()

    cv2.imshow("ASL Landmark Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Done.")
