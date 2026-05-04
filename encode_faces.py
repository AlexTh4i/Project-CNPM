import os
import pickle
import cv2
import face_recognition
import argparse
from pathlib import Path

def encode_faces(dataset_path="dataset", encodings_path="encodings.pickle", detection_method="hog"):
    """
    Trích xuất facial encodings từ tập dữ liệu hình ảnh.
    
    Args:
        dataset_path (str): Đường dẫn đến thư mục chứa ảnh (mỗi thư mục con là một người).
        encodings_path (str): Đường dẫn file output để lưu dữ liệu mã hóa.
        detection_method (str): Phương pháp phát hiện khuôn mặt ('hog' hoặc 'cnn').
    """
    
    print("[INFO] Đang bắt đầu quá trình trích xuất đặc trưng khuôn mặt...")
    
    # Lấy danh sách tất cả các đường dẫn ảnh trong tập dữ liệu (.jpg, .jpeg, .png)
    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        image_paths.extend(list(Path(dataset_path).rglob(ext)))
    
    if len(image_paths) == 0:
        print("[ERROR] Không tìm thấy ảnh nào trong thư mục dataset!")
        return

    # Khởi tạo danh sách chứa các face encodings và tên tương ứng
    known_encodings = []
    known_names = []

    # Duyệt qua từng đường dẫn ảnh
    for (i, image_path) in enumerate(image_paths):
        # Chuyển image_path sang chuỗi để xử lý
        image_path_str = str(image_path)
        
        # Trích xuất tên từ tên thư mục cha (định dạng [tên]_[id])
        name = image_path.parent.name
        
        print(f"[INFO] Đang xử lý ảnh {i + 1}/{len(image_paths)}: {image_path_str}")
        
        # Tải ảnh và chuyển đổi từ BGR (OpenCV) sang RGB (face_recognition)
        image = cv2.imread(image_path_str)
        if image is None:
            print(f"[WARNING] Không thể đọc ảnh: {image_path_str}. Bỏ qua...")
            continue
            
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Phát hiện tọa độ của khuôn mặt
        boxes = face_recognition.face_locations(rgb, model=detection_method)

        # Tính toán mã hóa 128 chiều
        encodings = face_recognition.face_encodings(rgb, boxes)

        # Duyệt qua các mã hóa vừa tìm được
        for encoding in encodings:
            known_encodings.append(encoding)
            known_names.append(name)

    # Tổng hợp dữ liệu vào dictionary
    print(f"[INFO] Đang lưu {len(known_encodings)} mã hóa vào ổ đĩa...")
    data = {"encodings": known_encodings, "names": known_names}
    
    with open(encodings_path, "wb") as f:
        f.write(pickle.dumps(data))
    
    print(f"[HOÀN THÀNH] Đã trích xuất và lưu vào {encodings_path} thành công!")

if __name__ == "__main__":
    # Thiết lập tham số dòng lệnh
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--dataset", default="dataset",
        help="đường dẫn đến thư mục dataset")
    ap.add_argument("-e", "--encodings", default="encodings.pickle",
        help="đường dẫn file lưu encodings")
    ap.add_argument("-d", "--detection-method", type=str, default="hog",
        choices=["hog", "cnn"],
        help="phương pháp phát hiện khuôn mặt: 'hog' (nhanh) hoặc 'cnn' (chính xác)")
    args = vars(ap.parse_args())

    # Chạy hàm xử lý chính
    encode_faces(
        dataset_path=args["dataset"],
        encodings_path=args["encodings"],
        detection_method=args["detection_method"]
    )
