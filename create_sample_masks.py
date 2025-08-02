import cv2
import numpy as np
import os
from PIL import Image

# Hàm tạo mask tự động từ ảnh - tối ưu cho biển báo giao thông
def create_mask_for_sign(image_path, output_path=None):
    """Tạo mask tự động cho biển báo giao thông"""
    # Đọc ảnh
    img = cv2.imread(image_path)
    if img is None:
        print(f"Không thể đọc ảnh tại {image_path}")
        return None
        
    # Chuyển đổi sang không gian màu HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Lọc ra các màu phổ biến của biển báo (đỏ, xanh, vàng)
    # Lọc màu đỏ
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 100])
    upper_red2 = np.array([180, 255, 255])
    
    # Lọc màu xanh
    lower_blue = np.array([100, 100, 100])
    upper_blue = np.array([130, 255, 255])
    
    # Lọc màu vàng
    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([30, 255, 255])
    
    # Tạo mask cho từng màu
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # Kết hợp các mask
    mask = mask_red1 | mask_red2 | mask_blue | mask_yellow
    
    # Áp dụng phép lọc để loại bỏ nhiễu
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Tìm contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Vẽ contours lớn nhất
    final_mask = np.zeros_like(mask)
    if contours:
        # Lọc các contour quá nhỏ
        valid_contours = [contour for contour in contours if cv2.contourArea(contour) > 500]
        cv2.drawContours(final_mask, valid_contours, -1, 255, -1)
    
    # Nếu không tìm thấy contour phù hợp, thử phương pháp 2: Canny edge detection
    if np.sum(final_mask) == 0:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        # Làm dày cạnh
        dilated = cv2.dilate(edges, kernel, iterations=2)
        
        # Tìm contours từ cạnh
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Lấy contour có diện tích lớn nhất
            largest_contour = max(contours, key=cv2.contourArea)
            cv2.drawContours(final_mask, [largest_contour], 0, 255, -1)
    
    # Resize về kích thước đồng nhất nếu cần
    final_mask = cv2.resize(final_mask, (224, 224), interpolation=cv2.INTER_NEAREST)
    
    # Lưu mask nếu có đường dẫn
    if output_path:
        cv2.imwrite(output_path, final_mask)
        print(f"Đã lưu mask tại {output_path}")
    
    return final_mask

def main():
    # Tạo mask cho các ảnh có sẵn
    if os.path.exists("sample.jpg"):
        create_mask_for_sign("sample.jpg", "sample_mask.jpg")
    
    # Thử tìm các ảnh khác trong thư mục hiện tại
    for filename in os.listdir("."):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')) and filename != "sample.jpg" and not filename.endswith("_mask.jpg"):
            output_path = os.path.splitext(filename)[0] + "_mask.jpg"
            create_mask_for_sign(filename, output_path)

if __name__ == "__main__":
    main() 