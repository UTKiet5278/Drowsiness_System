import os
import cv2
import dlib
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from attention_metrics import eye_aspect_ratio, mouth_aspect_ratio

class SimpleDDDProcessor:
    def __init__(self, predictor_path):
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)
        self.data = []
        
    def extract_landmarks(self, image_path):
        """Trích xuất EAR và MAR từ ảnh"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                return None, None, None
                
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            rects = self.detector(gray, 0)
            
            if len(rects) == 0:
                return None, None, None
                
            rect = rects[0]
            shape = self.predictor(gray, rect)
            shape = np.array([[p.x, p.y] for p in shape.parts()])
            
            # Extract eyes and mouth landmarks
            left_eye = shape[36:42]
            right_eye = shape[42:48]
            mouth = shape[48:68]
            
            # Calculate EAR and MAR
            ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
            mar = mouth_aspect_ratio(mouth)
            
            return ear, mar, image
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None, None, None
        
    def process_dataset(self, data_dir, output_csv="simple_ddd_features.csv"):
        """Xử lý toàn bộ dataset và trích xuất features"""
        
        categories = {
            'Drowsy': 1,      # Buồn ngủ
            'Non Drowsy': 0   # Tỉnh táo
        }
        
        print("Processing Simple DDD dataset...")
        
        for category, label in categories.items():
            category_path = os.path.join(data_dir, category)
            
            if not os.path.exists(category_path):
                print(f"⚠️ Skipping {category} - directory not found")
                continue
                
            print(f"Processing {category}...")
            image_files = [f for f in os.listdir(category_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            successful = 0
            for image_file in tqdm(image_files, desc=category):
                image_path = os.path.join(category_path, image_file)
                
                ear, mar, image = self.extract_landmarks(image_path)
                
                if ear is not None and mar is not None:
                    self.data.append({
                        'image_path': image_path,
                        'EAR': ear,
                        'MAR': mar,
                        'label': label,
                        'category': category
                    })
                    successful += 1
                else:
                    # Ghi lại những ảnh không detect được face
                    self.data.append({
                        'image_path': image_path,
                        'EAR': np.nan,
                        'MAR': np.nan,
                        'label': label,
                        'category': category
                    })
            
            print(f"✅ {category}: {successful}/{len(image_files)} images processed successfully")
        
        # Lưu thành CSV
        df = pd.DataFrame(self.data)
        df.to_csv(output_csv, index=False)
        print(f"✅ Saved {len(df)} samples to {output_csv}")
        
        # Thống kê
        valid_df = df.dropna()
        print(f"📊 Valid samples: {len(valid_df)}")
        print(f"📊 Drowsy samples: {len(valid_df[valid_df['label'] == 1])}")
        print(f"📊 Non-Drowsy samples: {len(valid_df[valid_df['label'] == 0])}")
        
        return df
    
    def analyze_features(self, df):
        """Phân tích phân phối của EAR và MAR"""
        valid_df = df.dropna()
        
        if len(valid_df) == 0:
            print("⚠️ No valid data to analyze")
            return
            
        plt.figure(figsize=(15, 5))
        
        # Phân phối EAR
        plt.subplot(1, 3, 1)
        for label, color in [(0, 'green'), (1, 'red')]:
            data = valid_df[valid_df['label'] == label]['EAR']
            plt.hist(data, alpha=0.7, label=f'Label {label}', color=color, bins=20)
        plt.xlabel('EAR')
        plt.ylabel('Frequency')
        plt.legend()
        plt.title('EAR Distribution')
        
        # Phân phối MAR
        plt.subplot(1, 3, 2)
        for label, color in [(0, 'green'), (1, 'red')]:
            data = valid_df[valid_df['label'] == label]['MAR']
            plt.hist(data, alpha=0.7, label=f'Label {label}', color=color, bins=20)
        plt.xlabel('MAR')
        plt.ylabel('Frequency')
        plt.legend()
        plt.title('MAR Distribution')
        
        # Scatter plot EAR vs MAR
        plt.subplot(1, 3, 3)
        colors = ['green' if label == 0 else 'red' for label in valid_df['label']]
        plt.scatter(valid_df['EAR'], valid_df['MAR'], c=colors, alpha=0.6)
        plt.xlabel('EAR')
        plt.ylabel('MAR')
        plt.title('EAR vs MAR Scatter Plot')
        
        # Thêm ngưỡng tham khảo
        plt.axvline(x=0.25, color='blue', linestyle='--', alpha=0.7, label='EAR Thresh')
        plt.axhline(y=0.5, color='orange', linestyle='--', alpha=0.7, label='MAR Thresh')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('simple_ddd_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Tính ngưỡng tối ưu từ data
        self.calculate_optimal_thresholds(valid_df)
    
    def calculate_optimal_thresholds(self, df):
        """Tính ngưỡng tối ưu từ dữ liệu"""
        print("\n📈 Optimal Threshold Analysis:")
        
        # EAR threshold
        drowsy_ear = df[df['label'] == 1]['EAR']
        non_drowsy_ear = df[df['label'] == 0]['EAR']
        
        if len(drowsy_ear) > 0 and len(non_drowsy_ear) > 0:
            optimal_ear_thresh = (drowsy_ear.mean() + non_drowsy_ear.mean()) / 2
            print(f"📊 Optimal EAR threshold: {optimal_ear_thresh:.3f}")
            print(f"   Non-Drowsy EAR mean: {non_drowsy_ear.mean():.3f}")
            print(f"   Drowsy EAR mean: {drowsy_ear.mean():.3f}")
        
        # MAR threshold
        drowsy_mar = df[df['label'] == 1]['MAR']
        non_drowsy_mar = df[df['label'] == 0]['MAR']
        
        if len(drowsy_mar) > 0 and len(non_drowsy_mar) > 0:
            optimal_mar_thresh = (drowsy_mar.mean() + non_drowsy_mar.mean()) / 2
            print(f"📊 Optimal MAR threshold: {optimal_mar_thresh:.3f}")
            print(f"   Non-Drowsy MAR mean: {non_drowsy_mar.mean():.3f}")
            print(f"   Drowsy MAR mean: {drowsy_mar.mean():.3f}")

if __name__ == "__main__":
    # Xử lý dataset
    processor = SimpleDDDProcessor("shape_predictor_68_face_landmarks.dat")
    
    # Xử lý dataset (thay đổi đường dẫn cho phù hợp)
    dataset_path = "Driver Drowsiness Dataset (DDD)"  # Đường dẫn đến dataset của bạn
    df = processor.process_dataset(dataset_path, "simple_ddd_features.csv")
    
    # Phân tích features
    processor.analyze_features(df)