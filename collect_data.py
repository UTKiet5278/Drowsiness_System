import cv2
from face_detection import DrowsinessDetector
from ui_alerts import render
import csv, os

CSV_FILE = "data.csv"

# Detector (dlib landmarks)
detector = DrowsinessDetector("shape_predictor_68_face_landmarks.dat")

# Tạo file CSV nếu chưa có
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["EAR", "MAR", "LABEL"])  # chỉ EAR, MAR, LABEL

# Biến theo dõi PERCLOS
TOTAL_FRAMES = 0
CLOSED_FRAMES = 0
EAR_THRESH = 0.25

cap = cv2.VideoCapture(0)

print("▶ Thu thập dữ liệu... (nhấn ESC để thoát)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame, face, le, re, mo, ear, mar, label, drowsy, yawn = detector.process_frame(frame)

    # --- Tính PERCLOS (chỉ để hiển thị) ---
    TOTAL_FRAMES += 1
    if ear < EAR_THRESH:
        CLOSED_FRAMES += 1
    perclos = CLOSED_FRAMES / float(TOTAL_FRAMES)

    # --- Vẽ giao diện (có PERCLOS) ---
    frame = render(frame, face, le, re, mo, ear, mar, label, drowsy, yawn, perclos)

    # --- Ghi dữ liệu vào CSV (KHÔNG có PERCLOS) ---
    data_label = 1 if drowsy or yawn else 0
    with open(CSV_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([ear, mar, data_label])

    cv2.imshow("Collecting Data", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC để thoát
        break

cap.release()
cv2.destroyAllWindows()
print(f"✅ Dữ liệu đã lưu vào {CSV_FILE}")
