import serial
import time


SERIAL_PORT = "COM12"
BAUD_RATE = 115200

ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
time.sleep(2)

for level in [0,1,2, 1,0]:
    msg = f"{level}\n"
    ser.write(msg.encode("utf-8"))
    print("Sent:", level)

    #reply = ser.readline().decode("utf-8", errors="ignore").strip()
    #print("Recv:", reply)
    time.sleep(1)

ser.close
print("done")