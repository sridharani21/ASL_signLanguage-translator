from flask import Flask, render_template, Response, request, jsonify
import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
import pickle
import os
import time
import threading
import queue
from gtts import gTTS
from playsound import playsound
from googletrans import Translator

app = Flask(__name__)

# ---------- LOAD MODEL & ENCODER ----------
MODEL_FILE = 'models/asl_mlp_model.h5'
ENCODER_FILE = 'models/label_encoder.pickle'

model = load_model(MODEL_FILE)
with open(ENCODER_FILE, 'rb') as f:
    le = pickle.load(f)

# ---------- MEDIAPIPE HANDS ----------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# ---------- CAMERA ----------
cap = cv2.VideoCapture(0)
camera_running = False

# ---------- GLOBAL VARIABLES ----------
predicted_letters_sequence = []
last_prediction_time = 0
last_letter_predicted = ''
neutral_frame_count = 0

# ---------- TRANSLATION ----------
translator = Translator()

# ---------- TTS QUEUE ----------
tts_queue = queue.Queue()

def tts_worker():
    while True:
        data = tts_queue.get()
        if data is None:
            break
        text = data.get("text", "")
        lang = data.get("lang", "en")
        if text.strip() == "":
            tts_queue.task_done()
            continue
        try:
            tts_file = f"static/tts_{int(time.time()*1000)}.mp3"
            tts = gTTS(text=text, lang=lang)
            tts.save(tts_file)
            playsound(tts_file)
            os.remove(tts_file)
        except Exception as e:
            print("TTS Error:", e)
        tts_queue.task_done()

threading.Thread(target=tts_worker, daemon=True).start()

# ---------- HELPER FUNCTIONS ----------
def extract_hand_landmarks(hand_landmarks):
    x_list, y_list = [], []
    for lm in hand_landmarks.landmark:
        x_list.append(lm.x)
        y_list.append(lm.y)
    data_aux = []
    for i in range(len(hand_landmarks.landmark)):
        data_aux.append(x_list[i] - min(x_list))
        data_aux.append(y_list[i] - min(y_list))
    return np.array([data_aux])

def gen_frames():
    global predicted_letters_sequence, last_prediction_time, last_letter_predicted, neutral_frame_count, camera_running
    while camera_running:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        predicted_letter = ''
        hand_detected = False

        if results.multi_hand_landmarks:
            hand_detected = True
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                data_aux = extract_hand_landmarks(hand_landmarks)
                prediction = model.predict(data_aux, verbose=0)
                predicted_letter = le.inverse_transform([np.argmax(prediction)])[0]

        current_time = time.time()

        # Neutral hand detection
        if not hand_detected or predicted_letter.lower() == 'neutral':
            neutral_frame_count += 1
            if neutral_frame_count >= 2:
                if len(predicted_letters_sequence) > 0 and predicted_letters_sequence[-1] != ' ':
                    predicted_letters_sequence.append(' ')
                neutral_frame_count = 0
            last_letter_predicted = ''
        else:
            neutral_frame_count = 0
            if predicted_letter != last_letter_predicted:
                last_prediction_time = current_time
                last_letter_predicted = predicted_letter
            elif current_time - last_prediction_time >= 1.5:
                predicted_letters_sequence.append(predicted_letter)
                last_prediction_time = current_time

        # Display predicted letter on camera
        cv2.putText(frame, predicted_letter, (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ---------- ROUTES ----------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera', methods=['POST'])
def start_camera():
    global camera_running
    camera_running = True
    return jsonify({"status": "started"})

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    global camera_running
    camera_running = False
    return jsonify({"status": "stopped"})

@app.route('/get_sentence', methods=['GET'])
def get_sentence():
    return jsonify({"sentence": "".join(predicted_letters_sequence)})

@app.route('/clear_sentence', methods=['POST'])
def clear_sentence():
    global predicted_letters_sequence
    predicted_letters_sequence = []
    return jsonify({"status": "cleared"})

@app.route('/backspace', methods=['POST'])
def backspace():
    global predicted_letters_sequence
    if predicted_letters_sequence:
        predicted_letters_sequence.pop()
    return jsonify({"status": "backspaced"})

# ---------- TTS FOR ASL ----------
@app.route('/speak_sentence', methods=['POST'])
def speak_sentence():
    sentence = "".join(predicted_letters_sequence).strip()
    if sentence != "":
        tts_queue.put({"text": sentence, "lang": "en"})
        return jsonify({"status": "spoken", "sentence": sentence})
    else:
        return jsonify({"status": "empty"})

# ---------- MULTI-LANGUAGE TRANSLATION ----------
@app.route('/translate_sentence', methods=['POST'])
def translate_sentence():
    data = request.json
    target_lang = data.get("lang", "en")
    # Join letters into a proper word before translation
    sentence = "".join(predicted_letters_sequence).replace(" ", "").strip()

    if sentence == "":
        return jsonify({"status": "empty", "translated": ""})
    
    try:
        translated = translator.translate(sentence, dest=target_lang).text
        return jsonify({"status": "translated", "translated": translated})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

# ---------- TTS FOR TRANSLATED TEXT ----------
@app.route('/speak_translated', methods=['POST'])
def speak_translated():
    data = request.json
    text = data.get("text", "")
    lang = data.get("lang", "en")
    if text.strip() != "":
        tts_queue.put({"text": text, "lang": lang})
        return jsonify({"status": "spoken", "sentence": text})
    else:
        return jsonify({"status": "empty"})

@app.route('/get_asl_images', methods=['POST'])
def get_asl_images():
    letters = request.json.get('letters', '')
    images = []
    for letter in letters:
        if letter.strip() == "":
            continue
        path = f"static/alphabets/{letter.upper()}.png"
        if os.path.exists(path):
            # Return relative path for browser
            images.append("/" + path.replace("\\", "/"))
    return jsonify(images=images)


