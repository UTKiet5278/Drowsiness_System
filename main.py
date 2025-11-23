import cv2
from face_detection import DrowsinessDetector
from ui_alerts import render

detector = DrowsinessDetector("shape_predictor_68_face_landmarks.dat", model_path="lstm_model.pth")

# Biến theo dõi PERCLOS
TOTAL_FRAMES = 0
CLOSED_FRAMES = 0
EAR_THRESH = 0.25

cap = cv2.VideoCapture(0)

print("Phát hiện buồn ngủ... (nhấn ESC để thoát)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame, face, le, re, mo, ear, mar, label, drowsy, yawn = detector.process_frame(frame)

    # --- Tính PERCLOS ---
    TOTAL_FRAMES += 1
    if ear < EAR_THRESH:
        CLOSED_FRAMES += 1
    perclos = CLOSED_FRAMES / float(TOTAL_FRAMES)

    # --- Hiển thị ---
    frame = render(frame, face, le, re, mo, ear, mar, label, drowsy, yawn, perclos)

    cv2.imshow("Drowsiness Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC để thoát
        break

cap.release()
cv2.destroyAllWindows()
