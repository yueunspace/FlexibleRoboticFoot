# import serial
import time
import cv2
import numpy as np
import tensorflow as tf
from collections import deque

MODEL_PATH = "steepness_best.keras" 
IMG_SIZE = (224, 224)
SMOOTH_N = 10

model = tf.keras.models.load_model(MODEL_PATH)
classes = ["0_flat", "1_medium", "2_steep"]

# SERIAL_PORT = "COM12"
# BAUD_RATE = 115200
# last_idx = None
# ser = None

# try:
#     ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
#     time.sleep(2)
#     print("Serial connected:", SERIAL_PORT)
# except Exception as e:
#     print("Serial not connected (continuing without it):", e)

cap = cv2.VideoCapture(1)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam (index 0). Try VideoCapture(1).")

history = deque(maxlen=SMOOTH_N)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    img = cv2.resize(frame, IMG_SIZE)
    rgb = img[..., ::-1]  # BGR -> RGB
    x = np.expand_dims(rgb, axis=0).astype(np.float32)

    probs = model.predict(x, verbose=0)[0]
    history.append(probs)
    avg = np.mean(np.stack(history, axis=0), axis=0)

    idx = int(np.argmax(avg))

    
    conf = float(avg[idx])
    now = time.time()
    # if ser is not None and (idx != last_idx):
    #     try:
    #         ser.write(f"{idx}\n".encode())
    #         last_send = now
    #         last_idx = idx
    #     except Exception as e:
    #         print("Serial write failed:", e)
    #         ser = None
        
    label = f"{classes[idx]}  ({conf*100:.1f}%)"
    cv2.putText(frame, label, (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    y0 = 80
    for i, c in enumerate(classes):
        p = float(avg[i])
        cv2.putText(frame, f"{c}: {p*100:.1f}%", (20, y0 + i*30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("steepness", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
    