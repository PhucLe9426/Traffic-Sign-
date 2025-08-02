import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import os
import io
import matplotlib.pyplot as plt
import pandas as pd
import sys

# Thêm đường dẫn hiện tại vào sys.path để có thể import từ thư mục hiện tại
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import sau khi đã thêm đường dẫn
try:
    from segmentation import create_mask, transform_seg, calculate_iou, calculate_dice, calculate_pixel_accuracy
except ImportError as e:
    st.error(f"Không thể import từ segmentation.py: {e}")
    transform_seg = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    
    # Định nghĩa các hàm đánh giá nếu không import được
    def create_mask(image_path):
        # Triển khai dự phòng
        img = np.array(Image.open(image_path).convert('L'))
        return img > 128
        
    def calculate_iou(pred_mask, true_mask, smooth=1e-6):
        intersection = np.logical_and(pred_mask, true_mask).sum()
        union = np.logical_or(pred_mask, true_mask).sum()
        return (intersection + smooth) / (union + smooth)
        
    def calculate_dice(pred_mask, true_mask, smooth=1e-6):
        intersection = np.logical_and(pred_mask, true_mask).sum()
        return (2. * intersection + smooth) / (pred_mask.sum() + true_mask.sum() + smooth)
        
    def calculate_pixel_accuracy(pred_mask, true_mask):
        correct_pixels = (pred_mask == true_mask).sum()
        total_pixels = pred_mask.size
        return correct_pixels / total_pixels

# Thiết lập trang
st.set_page_config(
    page_title="Phân đoạn ảnh", 
    page_icon="🖼️", 
    layout="wide"
)

# Khởi tạo thiết bị
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Tạo mô hình DeepLabV3 và load weights
@st.cache_resource
def load_model(model_path):
    try:
        model = models.segmentation.deeplabv3_resnet50(weights=None).to(device)
        model.classifier[4] = nn.Conv2d(256, 2, kernel_size=1).to(device)
        
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        metrics = None
        history = None
        
        # Kiểm tra xem checkpoint có chứa thông tin metrics và history không
        if 'val_iou' in checkpoint:
            metrics = {
                'IoU': checkpoint['val_iou'],
                'Dice': checkpoint['val_dice'],
                'Accuracy': checkpoint['val_accuracy'],
                'Loss': checkpoint['val_loss']
            }
        
        if 'history' in checkpoint:
            history = checkpoint['history']
            
        return model, True, metrics, history
    except Exception as e:
        st.error(f"Không thể load mô hình: {e}")
        return None, False, None, None

# Xử lý ảnh đầu vào
def preprocess_image(image):
    try:
        return transform_seg(image).unsqueeze(0).to(device)
    except Exception as e:
        st.error(f"Lỗi khi tiền xử lý ảnh: {e}")
        # Trả về tensor rỗng nếu có lỗi
        return torch.zeros((1, 3, 224, 224), device=device)

# Hàm tạo mask từ ảnh
def generate_mask(image, model):
    try:
        # Chuyển đổi sang tensor
        input_tensor = preprocess_image(image)
        
        # Dự đoán
        with torch.no_grad():
            output = model(input_tensor)['out']
            mask = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
        
        return mask
    except Exception as e:
        st.error(f"Lỗi khi tạo mask: {e}")
        # Trả về mask trống nếu có lỗi
        return np.zeros((224, 224), dtype=np.uint8)

# Áp dụng mask lên ảnh gốc để hiển thị kết quả
def apply_mask_to_image(image, mask):
    try:
        # Chuyển đổi ảnh từ PIL sang numpy
        img_np = np.array(image.resize((224, 224)))
        
        # Tạo overlay màu đỏ cho các vùng đối tượng
        overlay = np.zeros_like(img_np)
        overlay[mask == 1] = [255, 0, 0]  # Đỏ cho vùng đối tượng
        
        # Kết hợp ảnh gốc và overlay (70% ảnh gốc, 30% overlay)
        combined = cv2.addWeighted(img_np, 0.7, overlay, 0.3, 0)
        
        return combined
    except Exception as e:
        st.error(f"Lỗi khi áp dụng mask: {e}")
        return np.array(image.resize((224, 224)))

# Hàm hiển thị kết quả
def display_results(original, mask):
    try:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.image(original, caption="Ảnh gốc", use_column_width=True)
        
        with col2:
            # Hiển thị mask nhị phân
            st.image(mask * 255, caption="Mask phân đoạn", use_column_width=True)
        
        with col3:
            # Hiển thị mask đè lên ảnh gốc
            combined = apply_mask_to_image(original, mask)
            st.image(combined, caption="Kết quả phân đoạn", use_column_width=True)
        
        # Tính tỷ lệ phần trăm vùng đối tượng
        object_percentage = np.mean(mask) * 100
        st.info(f"Tỷ lệ vùng đối tượng trong ảnh: {object_percentage:.2f}%")
    except Exception as e:
        st.error(f"Lỗi khi hiển thị kết quả: {e}")

# Hàm vẽ biểu đồ lịch sử huấn luyện
def plot_history(history):
    try:
        if not history:
            st.warning("Không có dữ liệu lịch sử huấn luyện")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Loss
        axes[0, 0].plot(history['train_loss'], label='Train Loss')
        axes[0, 0].plot(history['val_loss'], label='Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].set_title('Loss')
        
        # IoU
        axes[0, 1].plot(history['val_iou'], label='IoU')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('IoU')
        axes[0, 1].legend()
        axes[0, 1].set_title('IoU (Intersection over Union)')
        
        # Dice
        axes[1, 0].plot(history['val_dice'], label='Dice')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Dice')
        axes[1, 0].legend()
        axes[1, 0].set_title('Dice Coefficient')
        
        # Accuracy
        axes[1, 1].plot(history['val_accuracy'], label='Accuracy')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].legend()
        axes[1, 1].set_title('Pixel Accuracy')
        
        plt.tight_layout()
        st.pyplot(fig)
    except Exception as e:
        st.error(f"Lỗi khi vẽ biểu đồ: {e}")

# Tính toán và hiển thị metrics cho ảnh dự đoán
def calculate_metrics_for_image(mask_pred, mask_true):
    try:
        if mask_true is None:
            st.warning("Không có mask thật để so sánh")
            return
        
        iou = calculate_iou(mask_pred, mask_true)
        dice = calculate_dice(mask_pred, mask_true)
        accuracy = calculate_pixel_accuracy(mask_pred, mask_true)
        
        metrics_df = pd.DataFrame({
            'Metric': ['IoU', 'Dice', 'Pixel Accuracy'],
            'Value': [iou, dice, accuracy]
        })
        
        st.table(metrics_df)
        
        # Hiển thị gauge charts cho các metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("IoU Score", f"{iou:.4f}")
        with col2:
            st.metric("Dice Coefficient", f"{dice:.4f}")
        with col3:
            st.metric("Pixel Accuracy", f"{accuracy:.4f}")
    except Exception as e:
        st.error(f"Lỗi khi tính toán metrics: {e}")

# Giao diện chính
def main():
    st.title("Ứng dụng phân đoạn ảnh")
    st.markdown("""
    Ứng dụng này sử dụng mô hình DeepLabV3 để phân đoạn đối tượng trong ảnh.
    Tải lên một ảnh và xem kết quả phân đoạn!
    """)
    
    # Sidebar - Cài đặt
    with st.sidebar:
        st.header("Cài đặt")
        
        # Tự động phát hiện đường dẫn mô hình
        default_model_path = "deeplabv3_best.pth"
        if os.path.exists("deeplabv3_best.pth"):
            default_model_path = "deeplabv3_best.pth"
        elif os.path.exists(os.path.join(os.getcwd(), "deeplabv3_best.pth")):
            default_model_path = os.path.join(os.getcwd(), "deeplabv3_best.pth")
            
        model_path = st.text_input("Đường dẫn đến mô hình", value=default_model_path)
        
        # Load mô hình
        model, model_loaded, metrics, history = load_model(model_path)
        
        if model_loaded:
            st.success("✅ Mô hình đã được tải thành công!")
            
            # Hiển thị metrics tổng quan nếu có
            if metrics:
                st.subheader("Thông số đánh giá mô hình")
                metrics_df = pd.DataFrame({
                    'Metric': list(metrics.keys()),
                    'Value': list(metrics.values())
                })
                st.dataframe(metrics_df)
        else:
            st.warning("⚠️ Chưa tải được mô hình. Hãy kiểm tra đường dẫn!")
        
        st.markdown("---")
        st.markdown("### Thông tin")
        st.info("Mô hình phân đoạn sử dụng DeepLabV3 với backbone ResNet-50")
        st.info(f"Sử dụng thiết bị: {device}")
    
    # Main area
    tab1, tab2, tab3 = st.tabs(["Phân đoạn", "Đánh giá mô hình", "Hướng dẫn"])
    
    with tab1:
        try:
            # Upload ảnh
            uploaded_file = st.file_uploader("Chọn một ảnh...", type=["jpg", "jpeg", "png"])
            
            col1, col2 = st.columns(2)
            with col1:
                use_example = st.checkbox("Hoặc sử dụng ảnh mẫu")
            
            if use_example:
                # Sử dụng ảnh mẫu
                sample_paths = ["sample.jpg", "example.jpg", "test.jpg"]
                sample_found = False
                
                for path in sample_paths:
                    if os.path.exists(path):
                        sample_found = True
                        image = Image.open(path).convert('RGB')
                        break
                        
                if not sample_found:
                    st.warning("Không tìm thấy ảnh mẫu. Tạo ảnh trống.")
                    image = Image.new('RGB', (224, 224), color=(255, 255, 255))
                
                st.image(image, caption="Ảnh mẫu", use_column_width=True)
                
                if st.button("Phân đoạn ảnh mẫu") and model_loaded:
                    with st.spinner("Đang xử lý..."):
                        mask = generate_mask(image, model)
                        display_results(image, mask)
            
            elif uploaded_file is not None:
                # Hiển thị ảnh đã tải lên
                try:
                    image = Image.open(uploaded_file).convert('RGB')
                    st.image(image, caption="Ảnh đã tải lên", use_column_width=True)
                    
                    if st.button("Phân đoạn ảnh") and model_loaded:
                        with st.spinner("Đang xử lý..."):
                            mask = generate_mask(image, model)
                            display_results(image, mask)
                            
                            # Tùy chọn: Tải lên mask thật để so sánh
                            st.markdown("### So sánh với mask thật (tùy chọn)")
                            true_mask_file = st.file_uploader("Tải lên mask thật để đánh giá độ chính xác", type=["jpg", "jpeg", "png"], key="true_mask")
                            
                            if true_mask_file:
                                try:
                                    true_mask_img = Image.open(true_mask_file).convert('L')
                                    true_mask = np.array(true_mask_img.resize((224, 224))) > 0
                                    
                                    st.image(true_mask * 255, caption="Mask thật", width=200)
                                    
                                    # Tính toán và hiển thị metrics
                                    st.markdown("### Đánh giá độ chính xác")
                                    calculate_metrics_for_image(mask, true_mask)
                                except Exception as e:
                                    st.error(f"Lỗi khi xử lý mask thật: {e}")
                except Exception as e:
                    st.error(f"Lỗi khi đọc ảnh: {e}")
        except Exception as e:
            st.error(f"Lỗi trong tab phân đoạn: {e}")
    
    with tab2:
        try:
            st.header("Đánh giá mô hình")
            
            if not model_loaded:
                st.warning("Vui lòng tải mô hình trước khi xem đánh giá")
            else:
                # Hiển thị biểu đồ lịch sử huấn luyện nếu có
                if history:
                    st.subheader("Lịch sử huấn luyện")
                    plot_history(history)
                    
                    # Hiển thị bảng giá trị cuối cùng
                    last_epoch = len(history['train_loss']) - 1
                    final_metrics = {
                        'Train Loss': history['train_loss'][last_epoch],
                        'Validation Loss': history['val_loss'][last_epoch],
                        'IoU': history['val_iou'][last_epoch],
                        'Dice': history['val_dice'][last_epoch],
                        'Accuracy': history['val_accuracy'][last_epoch]
                    }
                    
                    st.subheader("Kết quả cuối cùng")
                    final_df = pd.DataFrame({
                        'Metric': list(final_metrics.keys()),
                        'Value': list(final_metrics.values())
                    })
                    st.table(final_df)
                else:
                    st.info("Mô hình không chứa dữ liệu lịch sử huấn luyện")
        except Exception as e:
            st.error(f"Lỗi trong tab đánh giá: {e}")
    
    with tab3:
        st.header("Hướng dẫn sử dụng")
        st.markdown("""
        ### Cách sử dụng ứng dụng
        1. Đảm bảo mô hình đã được tải thành công (điều này được hiển thị ở thanh bên).
        2. Tải lên một ảnh từ thiết bị của bạn hoặc sử dụng ảnh mẫu.
        3. Nhấn nút "Phân đoạn ảnh" để bắt đầu quá trình phân đoạn.
        4. Kết quả sẽ hiển thị bao gồm ảnh gốc, mask phân đoạn và ảnh kết quả có hiển thị vùng phân đoạn.
        5. Nếu bạn có mask thật, bạn có thể tải lên để so sánh và đánh giá độ chính xác.
        
        ### Các độ đo đánh giá
        - **IoU (Intersection over Union)**: Đo lường sự chồng chéo giữa mask dự đoán và mask thật, giá trị từ 0 đến 1, càng cao càng tốt.
        - **Dice Coefficient**: Tương tự IoU nhưng nhạy hơn với vùng chồng lấp, giá trị từ 0 đến 1.
        - **Pixel Accuracy**: Tỷ lệ pixel được phân loại chính xác, giá trị từ 0 đến 1.
        
        ### Về phương pháp phân đoạn
        Ứng dụng sử dụng DeepLabV3 với backbone ResNet-50 đã được huấn luyện để phân đoạn đối tượng trong ảnh.
        Mô hình có thể phân biệt 2 lớp:
        - Lớp 0: Nền
        - Lớp 1: Đối tượng
        """)

if __name__ == "__main__":
    try:
        import os
        import pandas as pd
        main()
    except Exception as e:
        st.error(f"Lỗi khi khởi chạy ứng dụng: {e}")
        st.info("Thử khởi động lại ứng dụng bằng lệnh: streamlit run segmentation_app.py") 