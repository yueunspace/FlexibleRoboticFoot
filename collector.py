import cv2, os, time

CLASSES = ["0_flat", "1_medium", "2_steep"]
BASE_DIR = "data"
SAVE_EVERY_SEC = 0.20  

def ensure_dirs():
    for split in ["train", "val"]:
        for c in CLASSES:
            os.makedirs(os.path.join(BASE_DIR, split, c), exist_ok=True)

ensure_dirs()

cap = cv2.VideoCapture(2)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam (index 0). Try changing VideoCapture(0) to (1).")

use_val = False
last_save = 0.0

print("Controls: 0/1/2 save | v toggle train/val | ESC quit")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    split = "val" if use_val else "train"
    overlay = f"Saving to: {BASE_DIR}/{split} | keys: 0/1/2 save, v toggle, ESC quit"
    cv2.putText(frame, overlay, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.imshow("collector", frame)

    k = cv2.waitKey(1) & 0xFF
    if k == 27:
        break
    if k == ord('v'):
        use_val = not use_val
        time.sleep(0.15)

    if k in (ord('0'), ord('1'), ord('2')):
        now = time.time()
        if now - last_save >= SAVE_EVERY_SEC:
            idx = int(chr(k))
            cls = CLASSES[idx]
            out_dir = os.path.join(BASE_DIR, split, cls)
            fn = f"{int(now * 1000)}.jpg"
            path = os.path.join(out_dir, fn)
            cv2.imwrite(path, frame)
            print("saved:", path)
            last_save = now

cap.release()
cv2.destroyAllWindows()
