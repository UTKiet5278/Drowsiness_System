import cv2
import dlib
import numpy as np
import torch
import time
import os
from attention_metrics import eye_aspect_ratio, mouth_aspect_ratio

# THÊM MODEL CLASS VÀO ĐẦU FILE
class SimpleDrowsinessModel(torch.nn.Module):
    def __init__(self, input_size=2, hidden_size=64, num_layers=2, num_classes=2):
        super(SimpleDrowsinessModel, self).__init__()
        self.lstm = torch.nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc1 = torch.nn.Linear(hidden_size, 32)
        self.fc2 = torch.nn.Linear(32, num_classes)
        self.dropout = torch.nn.Dropout(0.3)
        self.relu = torch.nn.ReLU()
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        x = self.relu(self.fc1(last_hidden))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class DrowsinessDetector:
    def __init__(self, predictor_path, model_path="simple_ddd_best_model.pth", device="cpu"):
        self.device = device
        
        # Dlib face detector + landmark predictor
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)
        
        # ✅ LOAD MODEL ĐÃ TRAIN
        self.model = None
        if os.path.exists(model_path):
            try:
                self.model = SimpleDrowsinessModel()
                state_dict = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                self.model.to(self.device)
                self.model.eval()
                print("✅ Trained model loaded successfully!")
                print("🎯 Using AI model for drowsiness detection")
            except Exception as e:
                print(f"{e}")
                self.model = None
        else:
            print("⚠️ No trained model found, using rule-based only")
        
        # ✅ SET NGƯỠNG = 0 (VÔ HIỆU HÓA RULE-BASED)
        self.EYE_AR_THRESH = 0.15      # Model sẽ tự quyết định
        self.MOUTH_AR_THRESH = 0.45    # Model sẽ tự quyết định
        
        # Thời gian duy trì (vẫn dùng cho logic phụ)
        self.DROWSY_TIME = 1.5
        self.YAWN_TIME = 1.5
        
        # Bộ đếm thời gian
        self.eye_start_time = None
        self.mouth_start_time = None
        
        # Chuỗi dữ liệu cho LSTM
        self.seq = []
        self.seq_len = 20  # Phải khớp với lúc train
    
    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self.detector(gray, 0)

        drowsy = False
        yawn = False
        label = 0  # mặc định = tỉnh táo
        ear, mar = 0, 0

        if len(rects) > 0:
            rect = rects[0]
            shape = self.predictor(gray, rect)
            shape = np.array([[p.x, p.y] for p in shape.parts()])

            leftEye = shape[36:42]
            rightEye = shape[42:48]
            mouth = shape[48:68]

            ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0
            mar = mouth_aspect_ratio(mouth)

            # ✅ THÊM DỮ LIỆU VÀO CHUỖI CHO MODEL
            self.seq.append([ear, mar])
            if len(self.seq) > self.seq_len:
                self.seq.pop(0)

            # ✅ DÙNG MODEL ĐỂ DỰ ĐOÁN (QUAN TRỌNG)
            if self.model is not None and len(self.seq) == self.seq_len:
                X = torch.tensor([self.seq], dtype=torch.float32).to(self.device)
                with torch.no_grad():
                    outputs = self.model(X)
                    probabilities = torch.softmax(outputs, dim=1)
                    confidence, predicted = torch.max(probabilities, 1)
                    
                    # Chỉ tin tưởng dự đoán khi confidence cao
                    if confidence > 0.6:  # Ngưỡng confidence
                        label = predicted.item()
                        
                        # Map kết quả model thành drowsy/yawn
                        if label == 1:  # Buồn ngủ
                            drowsy = True
                            # Có thể thêm logic phân biệt ngáp/buồn ngủ dựa trên MAR
                            if mar > 0.5:  # Nếu MAR cao thì coi như ngáp
                                yawn = True
                    else:
                        # Fallback to rule-based nếu confidence thấp
                        label = 0
            
            # ✅ VẪN GIỮ RULE-BASED LÀM BACKUP (NHƯNG NGƯỠNG = 0 NÊN KHÔNG HOẠT ĐỘNG)
            # Phần này chỉ chạy nếu không có model hoặc model confidence thấp
            if self.model is None:
                if ear < self.EYE_AR_THRESH:  # Sẽ không bao giờ True vì ngưỡng = 0
                    if self.eye_start_time is None:
                        self.eye_start_time = time.time()
                    elif time.time() - self.eye_start_time >= self.DROWSY_TIME:
                        drowsy = True
                        label = 1
                else:
                    self.eye_start_time = None

                if mar > self.MOUTH_AR_THRESH:  # Sẽ không bao giờ True vì ngưỡng = 0
                    if self.mouth_start_time is None:
                        self.mouth_start_time = time.time()
                    elif time.time() - self.mouth_start_time >= self.YAWN_TIME:
                        yawn = True
                else:
                    self.mouth_start_time = None

            return frame, rect, leftEye, rightEye, mouth, ear, mar, label, drowsy, yawn

        return frame, None, None, None, None, ear, mar, label, drowsy, yawn