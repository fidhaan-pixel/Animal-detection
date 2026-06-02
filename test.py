from ultralytics import YOLO
import cv2
import time
import csv
import os
from datetime import date, datetime
import matplotlib.pyplot as plt
import yagmail
from twilio.rest import Client
import winsound  # Windows only

# ================= SETTINGS =================
TARGET_ANIMAL = "Tiger"
MAX_ALLOWED_TIME = 5  # seconds
ZONE_X1, ZONE_Y1 = 200, 150
ZONE_X2, ZONE_Y2 = 500, 450

EMAIL_ALERT = True
WHATSAPP_ALERT = True

EMAIL_TO = "mmuhammedfidhan111@gmail.com"
EMAIL_FROM = "mmuhammedfidhan111@gmail.com"
EMAIL_PASSWORD = "idmljasdnayqjrdc"   # Gmail App password

TWILIO_SID = "AC146f519608cac70874ef1c9400fc49e8"
TWILIO_AUTH = "f0e328482b1cbdc634861f59ef59f15a"
TWILIO_WHATSAPP_FROM = "whatsapp:+14155238886"
TWILIO_WHATSAPP_TO = "whatsapp:+918891426486"
# ============================================

# Load model & camera
model = YOLO("best.pt")
cap = cv2.VideoCapture(0)

track_data = {}
daily_total_time = 0
today = str(date.today())

os.makedirs("snapshots", exist_ok=True)

csv_file = f"animal_data_{today}.csv"
if not os.path.exists(csv_file):
    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Animal", "Track ID", "Entry Time", "Exit Time", "Duration (sec)"
        ])

# Initialize alerts
if EMAIL_ALERT:
    yag = yagmail.SMTP(EMAIL_FROM, EMAIL_PASSWORD)

if WHATSAPP_ALERT:
    twilio_client = Client(TWILIO_SID, TWILIO_AUTH)

# ================= FUNCTIONS =================
def inside_zone(x, y):
    return ZONE_X1 <= x <= ZONE_X2 and ZONE_Y1 <= y <= ZONE_Y2

def trigger_alert(message, snapshot_path=None):
    winsound.Beep(1000, 500)

    if EMAIL_ALERT:
        contents = [message]
        if snapshot_path:
            contents.append(snapshot_path)
        yag.send(EMAIL_TO, f"Animal Alert: {TARGET_ANIMAL}", contents)

    if WHATSAPP_ALERT:
        body = message
        if snapshot_path:
            body += f"\nSnapshot: {snapshot_path}"
        twilio_client.messages.create(
            body=body,
            from_=TWILIO_WHATSAPP_FROM,
            to=TWILIO_WHATSAPP_TO
        )

# ================= MAIN LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    now = time.time()
    results = model.track(frame, persist=True, conf=0.5)

    boxes = results[0].boxes
    names = results[0].names
    annotated = results[0].plot()

    # Draw zone
    cv2.rectangle(annotated, (ZONE_X1, ZONE_Y1), (ZONE_X2, ZONE_Y2), (255, 0, 0), 2)
    cv2.putText(annotated, "ZONE", (ZONE_X1, ZONE_Y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    if boxes.id is not None:
        for box, tid in zip(boxes, boxes.id):
            tid = int(tid)
            cls_id = int(box.cls[0])
            animal = names[cls_id]

            if animal != TARGET_ANIMAL:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            if not inside_zone(cx, cy):
                continue

            if tid not in track_data:
                track_data[tid] = {
                    "start": now,
                    "last": now,
                    "alerted": False
                }
                snapshot_path = f"snapshots/{TARGET_ANIMAL}_{tid}_{int(now)}.jpg"
                cv2.imwrite(snapshot_path, frame)

            track_data[tid]["last"] = now
            duration = now - track_data[tid]["start"]

            if duration > MAX_ALLOWED_TIME and not track_data[tid]["alerted"]:
                trigger_alert(f"{TARGET_ANIMAL} stayed too long in zone!", snapshot_path)
                track_data[tid]["alerted"] = True

            label = f"{TARGET_ANIMAL} | {int(duration)}s"
            cv2.putText(annotated, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Handle exit
    for tid in list(track_data.keys()):
        if now - track_data[tid]["last"] > 2:
            start = track_data[tid]["start"]
            end = track_data[tid]["last"]
            duration = int(end - start)
            daily_total_time += duration

            with open(csv_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    TARGET_ANIMAL,
                    tid,
                    time.strftime("%H:%M:%S", time.localtime(start)),
                    time.strftime("%H:%M:%S", time.localtime(end)),
                    duration
                ])

            del track_data[tid]

    cv2.putText(annotated,
                f"Total {TARGET_ANIMAL} Time Today: {daily_total_time}s",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2)

    cv2.imshow("Animal Monitoring System", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# ================= GRAPH REPORT =================

# ---- Graph 1: Per-instance duration ----
durations = []
with open(csv_file, "r") as f:
    next(f)
    for row in csv.reader(f):
        durations.append(int(row[4]))

plt.figure(figsize=(8, 5))
plt.bar(range(len(durations)), durations)
plt.xlabel("Animal Instance")
plt.ylabel("Time Spent (sec)")
plt.title(f"Daily Time Spent for {TARGET_ANIMAL} ({today})")
plt.show()

# ---- Graph 2: Total Time Per Hour ----
hourly_time = {h: 0 for h in range(24)}

with open(csv_file, "r") as f:
    reader = csv.reader(f)
    next(reader)

    for row in reader:
        entry = datetime.strptime(row[2], "%H:%M:%S")
        exit_ = datetime.strptime(row[3], "%H:%M:%S")

        start_h = entry.hour
        end_h = exit_.hour

        if start_h == end_h:
            hourly_time[start_h] += int(row[4])
        else:
            hourly_time[start_h] += int(
                (entry.replace(minute=59, second=59) - entry).total_seconds()
            )

            for h in range(start_h + 1, end_h):
                hourly_time[h] += 3600

            hourly_time[end_h] += int(
                (exit_ - exit_.replace(minute=0, second=0)).total_seconds()
            )

plt.figure(figsize=(10, 5))
plt.bar(hourly_time.keys(), hourly_time.values(), color="orange")
plt.xticks(range(24))
plt.xlabel("Hour of Day")
plt.ylabel("Total Time Spent (sec)")
plt.title(f"Hourly {TARGET_ANIMAL} Activity ({today})")
plt.grid(axis="y")
plt.show()
