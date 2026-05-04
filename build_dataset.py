import cv2
import os
import numpy as np
import random

def add_salt_and_pepper_noise(image, prob=0.01):
    """
    Thêm nhiễu Salt and Pepper vào ảnh.
    :param image: Ảnh đầu vào (Grayscale)
    :param prob: Xác suất xuất hiện nhiễu
    :return: Ảnh đã thêm nhiễu
    """
    noisy_image = image.copy()
    thres = 1 - prob
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            rdn = random.random()
            if rdn < prob:
                noisy_image[i][j] = 0  # Pepper (đen)
            elif rdn > thres:
                noisy_image[i][j] = 255  # Salt (trắng)
    return noisy_image

def main():
    # 1. Nhập thông tin người dùng
    print("--- Hệ thống thu thập dữ liệu khuôn mặt ---")
    name = input("Nhập tên nhân viên (không dấu, ví dụ: NguyenVanA): ").strip()
    user_id = input("Nhập ID nhân viên (ví dụ: 001): ").strip()

    # 2. Tạo cấu trúc thư mục
    # Định dạng: dataset/[name]_[id]/
    folder_path = os.path.join("dataset", f"{name}_{user_id}")
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"[INFO] Đã tạo thư mục: {folder_path}")
    else:
        print(f"[INFO] Thư mục {folder_path} đã tồn tại.")

    # 3. Khởi tạo bộ lọc Haar Cascade để phát hiện khuôn mặt
    # Sử dụng file có sẵn trong thư viện OpenCV
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # 4. Mở Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Không thể mở webcam.")
        return

    count = 0
    print("\n--- HƯỚNG DẪN ---")
    print("- Nhấn 's' hoặc 'k' để lưu ảnh.")
    print("- Nhấn 'q' để thoát.")
    print("- Hãy thực hiện các tư thế: nhìn thẳng, quay trái/phải, lên/xuống, mỉm cười, nhắm mắt.")
    print("- Mục tiêu: 10-20 ảnh.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Tạo bản sao để vẽ và hiển thị
        display_frame = frame.copy()
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Phát hiện khuôn mặt
        faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            # Vẽ khung chữ nhật quanh khuôn mặt để người dùng căn chỉnh
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Hiển thị thông báo trên khung hình
            cv2.putText(display_frame, f"Faces: {len(faces)}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Hiển thị số lượng ảnh đã chụp
        cv2.putText(display_frame, f"Captured: {count}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Hiển thị hướng dẫn động dựa trên số lượng ảnh
        guide_text = ""
        if count < 3: guide_text = "Nhin thang vao camera"
        elif count < 6: guide_text = "Nghieng dau sang trai/phai"
        elif count < 9: guide_text = "Dua mat lai gan/ra xa"
        elif count < 12: guide_text = "Mim cuoi hoac nham mat"
        else: guide_text = "Tiep tuc thay doi goc nhin..."
        
        cv2.putText(display_frame, guide_text, (10, display_frame.shape[0] - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

        cv2.imshow("Thu thap du lieu khuon mat - Nhan 'S' de luu, 'Q' de thoat", display_frame)

        key = cv2.waitKey(1) & 0xFF

        # 5. Lưu ảnh khi nhấn 's' hoặc 'k'
        if key == ord('s') or key == ord('k'):
            if len(faces) == 0:
                print("[WARNING] Không tìm thấy khuôn mặt để lưu!")
            elif len(faces) > 1:
                print("[WARNING] Có nhiều hơn 1 khuôn mặt trong khung hình!")
            else:
                # Chỉ lấy khuôn mặt đầu tiên phát hiện được
                (x, y, w, h) = faces[0]
                
                # Cắt vùng Face ROI (chỉ lấy khuôn mặt)
                face_roi = gray_frame[y:y+h, x:x+w]
                
                # Resize về kích thước chuẩn (ví dụ 200x200) để đồng bộ dữ liệu
                face_roi = cv2.resize(face_roi, (200, 200))

                # Thêm nhiễu Salt and Pepper để tăng độ bền bỉ cho mô hình
                face_noisy = add_salt_and_pepper_noise(face_roi, prob=0.01)

                # Lưu ảnh vào thư mục
                file_name = f"{name}_{user_id}_{count}.jpg"
                file_path = os.path.join(folder_path, file_name)
                cv2.imwrite(file_path, face_noisy)
                
                count += 1
                print(f"[SUCCESS] Đã lưu ảnh thứ {count}: {file_path}")

        # 6. Thoát khi nhấn 'q'
        elif key == ord('q'):
            print("[INFO] Đang dừng thu thập...")
            break

    # Kết thúc
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[HOÀN THÀNH] Đã thu thập tổng cộng {count} ảnh cho nhân viên {name}.")

if __name__ == "__main__":
    main()
