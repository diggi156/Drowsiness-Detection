import os
import cv2
import numpy as np
from pygame import mixer
from drowsiness_model import create_model  # Import the model definition

# ---- CONFIG ----
MODEL_PATH = os.path.join("models", "cnnCat2.h5")
HAAR_DIR = "haar cascade files"
ALARM_PATH = "alarm.wav"
WEBCAM_INDEX = 0       # change if needed
EYE_SHAPE = (24, 24)
SCORE_THRESHOLD = 15   # adjust sensitivity

# ---- INIT ----
mixer.init()
sound = None
if os.path.exists(ALARM_PATH):
    try:
        sound = mixer.Sound(ALARM_PATH)
    except Exception as e:
        print("Warning: cannot load alarm sound:", e)

face_cascade = cv2.CascadeClassifier(os.path.join(HAAR_DIR, "haarcascade_frontalface_alt.xml"))
leye_cascade = cv2.CascadeClassifier(os.path.join(HAAR_DIR, "haarcascade_lefteye_2splits.xml"))
reye_cascade = cv2.CascadeClassifier(os.path.join(HAAR_DIR, "haarcascade_righteye_2splits.xml"))

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model weights not found at {MODEL_PATH}")

# ---- LOAD MODEL & WEIGHTS ----
model = create_model()
model.load_weights(MODEL_PATH)

# ---- START VIDEO CAPTURE ----
cap = cv2.VideoCapture(WEBCAM_INDEX)
if not cap.isOpened():
    raise RuntimeError(f"Could not open webcam (index={WEBCAM_INDEX})")

font = cv2.FONT_HERSHEY_COMPLEX_SMALL
score = 0
thicc = 2

print("Starting drowsiness detection. Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    left_eye = leye_cascade.detectMultiScale(gray)
    right_eye = reye_cascade.detectMultiScale(gray)

    rpred = [99]
    lpred = [99]

    # ---- Right Eye Prediction ----
    for (x, y, w, h) in right_eye:
        r_eye = frame[y:y + h, x:x + w]
        try:
            r_eye_gray = cv2.cvtColor(r_eye, cv2.COLOR_BGR2GRAY)
            r_eye_resized = cv2.resize(r_eye_gray, EYE_SHAPE)
            r_eye_norm = r_eye_resized.astype("float32") / 255.0
            r_eye_input = r_eye_norm.reshape(1, EYE_SHAPE[0], EYE_SHAPE[1], 1)
            preds = model.predict(r_eye_input, verbose=0)
            if preds.shape[-1] == 1:
                rpred = [1 if preds[0][0] > 0.5 else 0]
            else:
                rpred = [int(np.argmax(preds[0]))]
        except Exception:
            rpred = [99]
        break

    # ---- Left Eye Prediction ----
    for (x, y, w, h) in left_eye:
        l_eye = frame[y:y + h, x:x + w]
        try:
            l_eye_gray = cv2.cvtColor(l_eye, cv2.COLOR_BGR2GRAY)
            l_eye_resized = cv2.resize(l_eye_gray, EYE_SHAPE)
            l_eye_norm = l_eye_resized.astype("float32") / 255.0
            l_eye_input = l_eye_norm.reshape(1, EYE_SHAPE[0], EYE_SHAPE[1], 1)
            preds = model.predict(l_eye_input, verbose=0)
            if preds.shape[-1] == 1:
                lpred = [1 if preds[0][0] > 0.5 else 0]
            else:
                lpred = [int(np.argmax(preds[0]))]
        except Exception:
            lpred = [99]
        break

    # ---- Update Score ----
    if rpred[0] == 0 and lpred[0] == 0:
        score += 1
        cv2.putText(frame, "Closed", (10, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        score -= 1
        cv2.putText(frame, "Open", (10, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)

    if score < 0:
        score = 0

    cv2.putText(frame, 'Score:' + str(score), (100, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)

    # ---- Trigger Alarm ----
    if score > SCORE_THRESHOLD:
        cv2.imwrite("drowsy_capture.jpg", frame)
        try:
            if sound:
                sound.play()
        except Exception:
            pass
        if thicc < 16:
            thicc += 2
        else:
            thicc -= 2
            if thicc < 2:
                thicc = 2
        cv2.rectangle(frame, (0, 0), (width, height), (0, 0, 255), thicc)

    cv2.imshow("Drowsiness Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
