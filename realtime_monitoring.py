import cv2
import face_recognition
import numpy as np
import pickle
import mediapipe as mp
from mediapipe.python.solutions import face_mesh as mp_face_mesh
import time
import argparse
import threading
import multiprocessing
from scipy.spatial import distance as dist

class RealtimeMonitor:
    def __init__(self, encodings_path="encodings.pickle", detection_method="hog"):
        # 1. Load dữ liệu nhận diện khuôn mặt
        print("[INFO] Đang tải dữ liệu mã hóa khuôn mặt...")
        with open(encodings_path, "rb") as f:
            self.known_data = pickle.loads(f.read())
        
        self.detection_method = detection_method
        
        # 2. Khởi tạo MediaPipe Face Mesh
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # 3. Các chỉ số và ngưỡng (Thresholds)
        self.EAR_THRESHOLD = 0.25
        self.DROWSY_TIME_LIMIT = 3.0
        self.DISTRACTED_TIME_LIMIT = 5.0
        
        # Trạng thái theo dõi
        self.eye_closed_start_time = None
        self.distracted_start_time = None
        self.last_results = ([], []) # Khởi tạo để tránh lỗi
        
        # Biến dùng cho Đa tiến trình (Multiprocessing)
        self.input_queue = multiprocessing.Queue(maxsize=1)
        self.output_queue = multiprocessing.Queue(maxsize=1)
        self.is_running = multiprocessing.Value('b', True)
        
        # Khởi chạy tiến trình nhận diện khuôn mặt
        self.process = multiprocessing.Process(
            target=self._face_recognition_worker, 
            args=(self.input_queue, self.output_queue, self.is_running, encodings_path, detection_method),
            daemon=True
        )
        self.process.start()

        # Định nghĩa các chỉ số điểm mốc mắt
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    @staticmethod
    def _face_recognition_worker(input_queue, output_queue, is_running, encodings_path, detection_method):
        """Tiến trình chạy độc lập để không làm treo luồng giao diện"""
        import face_recognition # Import bên trong process để tránh chiếm bộ nhớ luồng chính
        import pickle
        
        # Load data bên trong process
        with open(encodings_path, "rb") as f:
            known_data = pickle.loads(f.read())
            
        while is_running.value:
            if not input_queue.empty():
                rgb_small = input_queue.get()
                
                # Thực hiện phát hiện và mã hóa
                boxes = face_recognition.face_locations(rgb_small, model=detection_method)
                names = []
                
                if len(boxes) > 0:
                    encodings = face_recognition.face_encodings(rgb_small, boxes)
                    for encoding in encodings:
                        matches = face_recognition.compare_faces(known_data["encodings"], encoding)
                        name = "Unknown"
                        face_distances = face_recognition.face_distance(known_data["encodings"], encoding)
                        best_match_index = np.argmin(face_distances)
                        if matches[best_match_index]:
                            name = known_data["names"][best_match_index]
                        names.append(name)
                
                # Gửi kết quả về
                if not output_queue.full():
                    output_queue.put((boxes, names))
                
                # Nghỉ một chút để giảm tải CPU cho máy
                time.sleep(0.5)
            else:
                time.sleep(0.1)

    def calculate_ear(self, landmarks, eye_indices, img_w, img_h):
        pts = []
        for idx in eye_indices:
            lm = landmarks[idx]
            pts.append((lm.x * img_w, lm.y * img_h))
        pts = np.array(pts)
        v1 = dist.euclidean(pts[1], pts[5])
        v2 = dist.euclidean(pts[2], pts[4])
        h1 = dist.euclidean(pts[0], pts[3])
        return (v1 + v2) / (2.0 * h1)

    def check_head_pose(self, landmarks):
        nose = landmarks[1]
        if nose.y > 0.7 or nose.x < 0.35 or nose.x > 0.65:
            return False
        return True

    def process_frame(self, frame):
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Gửi frame vào Process nhận diện (nếu Process đang rảnh)
        if self.input_queue.empty():
            small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.25, fy=0.25)
            self.input_queue.put(small_frame)

        # Kiểm tra xem có kết quả nhận diện mới không
        if not self.output_queue.empty():
            self.last_results = self.output_queue.get()

        # --- B. GIÁM SÁT HÀNH VI (MediaPipe) ---
        mp_input = cv2.resize(rgb_frame, (0, 0), fx=0.5, fy=0.5)
        results = self.face_mesh.process(mp_input)
        
        drowsy_alert = False
        distract_alert = False
        ear = 0.0
        face_rect = None # Để lưu vị trí khung mặt từ MediaPipe

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            
            # TÍNH TOÁN KHUNG MẶT TỪ MEDIAPIPE (Để vẽ mượt theo camera)
            x_coords = [lm.x for lm in landmarks]
            y_coords = [lm.y for lm in landmarks]
            left, top = int(min(x_coords) * w), int(min(y_coords) * h)
            right, bottom = int(max(x_coords) * w), int(max(y_coords) * h)
            face_rect = (left, top, right, bottom)

            # Tính EAR
            ear = (self.calculate_ear(landmarks, self.LEFT_EYE, w, h) + 
                   self.calculate_ear(landmarks, self.RIGHT_EYE, w, h)) / 2.0
            
            if ear < self.EAR_THRESHOLD:
                if self.eye_closed_start_time is None: self.eye_closed_start_time = time.time()
                elif time.time() - self.eye_closed_start_time > self.DROWSY_TIME_LIMIT: drowsy_alert = True
            else: self.eye_closed_start_time = None
            
            if not self.check_head_pose(landmarks):
                if self.distracted_start_time is None: self.distracted_start_time = time.time()
                elif time.time() - self.distracted_start_time > self.DISTRACTED_TIME_LIMIT: distract_alert = True
            else: self.distracted_start_time = None

        # --- A. VẼ KẾT QUẢ NHẬN DIỆN (Sử dụng khung từ MediaPipe + Tên từ luồng nhận diện) ---
        _, names = self.last_results
        name = names[0] if len(names) > 0 else "Scanning..."
        
        if face_rect:
            (l, t, r, b) = face_rect
            # Thêm lề một chút cho khung đẹp hơn
            padding = 20
            l, t, r, b = max(0, l-padding), max(0, t-padding), min(w, r+padding), min(h, b+padding)
            
            cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
            # Vẽ nền cho tên
            cv2.rectangle(frame, (l, t - 30), (r, t), (0, 255, 0), -1)
            cv2.putText(frame, name, (l + 5, t - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if drowsy_alert:
            cv2.putText(frame, "CANH BAO: DANG BUON NGU!", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        if distract_alert:
            cv2.putText(frame, "CANH BAO: MAT TAP TRUNG!", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

        cv2.putText(frame, f"EAR: {ear:.2f}", (w - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return frame

    def stop(self):
        self.is_running.value = False
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-e", "--encodings", default="encodings.pickle")
    ap.add_argument("-d", "--detection-method", type=str, default="hog")
    args = vars(ap.parse_args())

    monitor = RealtimeMonitor(encodings_path=args["encodings"], detection_method=args["detection_method"])
    vs = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    # Thiết lập camera
    vs.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    vs.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    vs.set(cv2.CAP_PROP_FPS, 30)

    prev_time = 0
    while True:
        ret, frame = vs.read()
        if not ret: break
        
        # Tính toán FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        # Xử lý frame
        processed_frame = monitor.process_frame(frame)
        
        # Hiển thị FPS
        cv2.putText(processed_frame, f"FPS: {int(fps)}", (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("He thong Giam sat Thong minh (Optimized)", processed_frame)
        
        if cv2.waitKey(1) & 0xFF == ord("q"): break

    monitor.stop()
    vs.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
