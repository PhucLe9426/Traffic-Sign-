import streamlit as st
from PIL import Image
import numpy as np
import cv2
import os
from torchvision import transforms
import torch  # Thêm import torch ở đây

# Tải model_loader trước khi import Streamlit (để giúp khắc phục lỗi no running event loop)
print("Khởi tạo mô hình trước khi import Streamlit...")
import model_loader

# Đặt tiêu đề trang
st.set_page_config(
    page_title="Phân đoạn ảnh biển báo", 
    page_icon="🚦"
)

st.title("Ứng dụng phân đoạn biển báo giao thông")
st.write("Ứng dụng này sử dụng mô hình DeepLabV3 để phân đoạn biển báo giao thông trong ảnh.")

# Transform cho ảnh đầu vào
transform_seg = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Xử lý ảnh đầu vào
def preprocess_image(image):
    return transform_seg(image).unsqueeze(0).to(model_loader.device)

# Hàm tạo mask từ ảnh
def generate_mask(image, model):
    # Chuyển đổi sang tensor
    input_tensor = preprocess_image(image)
    
    # Dự đoán
    with torch.no_grad():
        output = model(input_tensor)['out']
        mask = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
    
    return mask

# Áp dụng mask lên ảnh gốc
def apply_mask_to_image(image, mask):
    # Chuyển đổi ảnh sang numpy
    img_np = np.array(image.resize((224, 224)))
    
    # Tạo overlay màu đỏ cho các vùng đối tượng
    overlay = np.zeros_like(img_np)
    overlay[mask == 1] = [255, 0, 0]  # Đỏ cho vùng đối tượng
    
    # Kết hợp ảnh gốc và overlay
    combined = cv2.addWeighted(img_np, 0.7, overlay, 0.3, 0)
    
    return combined

# Sidebar - thông tin
with st.sidebar:
    st.header("Cài đặt")
    
    # Hiển thị thông tin
    st.info(f"PyTorch version: {model_loader.torch.__version__}")
    st.info(f"Thiết bị: {model_loader.device}")
    
    # Tùy chọn sử dụng mô hình pretrained
    use_pretrained = st.checkbox("Sử dụng mô hình pretrained", value=False)
    
    # Tùy chọn đường dẫn mô hình
    model_path = st.text_input("Đường dẫn đến mô hình", value="deeplabv3_best.pth")
    
    # Tải mô hình khi nhấn nút
    if st.button("Tải mô hình"):
        with st.spinner("Đang tải mô hình..."):
            # Tải mô hình 
            model, metrics = model_loader.get_model(
                model_path=model_path if not use_pretrained else None, 
                use_pretrained=use_pretrained,
                force_reload=True
            )
            
            if model is not None:
                st.success("Tải mô hình thành công!")
                
                # Hiển thị metrics nếu có
                if metrics:
                    st.subheader("Thông số mô hình")
                    for key, value in metrics.items():
                        st.metric(key, f"{value:.4f}")
            else:
                st.error("Không thể tải mô hình")
    else:
        # Lấy mô hình đã tải (nếu có)
        model, _ = model_loader.get_model(
            model_path=model_path if not use_pretrained else None,
            use_pretrained=use_pretrained
        )

# Upload ảnh
uploaded_file = st.file_uploader("Chọn một ảnh...", type=["jpg", "jpeg", "png"])

col1, col2 = st.columns(2)
with col1:
    use_example = st.checkbox("Hoặc sử dụng ảnh mẫu")

# Xử lý ảnh
if use_example:
    # Kiểm tra các ảnh mẫu
    sample_paths = ["sample.jpg", "example.jpg", "test.jpg"]
    sample_found = False
    
    for path in sample_paths:
        if os.path.exists(path):
            sample_found = True
            image = Image.open(path).convert('RGB')
            st.image(image, caption="Ảnh mẫu", use_column_width=True)
            break
            
    if not sample_found:
        st.warning("Không tìm thấy ảnh mẫu. Tạo ảnh trống.")
        image = Image.new('RGB', (224, 224), color=(255, 255, 255))
        st.image(image, caption="Ảnh trống", use_column_width=True)
    
    if st.button("Phân đoạn ảnh mẫu"):
        if model_loader._loaded_model is None:
            st.error("Vui lòng tải mô hình trước!")
        else:
            with st.spinner("Đang xử lý..."):
                # Import torch ở đây để tránh lỗi khi khởi tạo
                import torch
                
                # Phân đoạn ảnh
                mask = generate_mask(image, model_loader._loaded_model)
                
                # Hiển thị kết quả
                cols = st.columns(3)
                with cols[0]:
                    st.image(image, caption="Ảnh gốc", use_column_width=True)
                with cols[1]:
                    st.image(mask * 255, caption="Mask phân đoạn", use_column_width=True)
                with cols[2]:
                    combined = apply_mask_to_image(image, mask)
                    st.image(combined, caption="Kết quả phân đoạn", use_column_width=True)

elif uploaded_file is not None:
    # Hiển thị ảnh đã tải lên
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Ảnh đã tải lên", use_column_width=True)
    
    if st.button("Phân đoạn ảnh"):
        if model_loader._loaded_model is None:
            st.error("Vui lòng tải mô hình trước!")
        else:
            with st.spinner("Đang xử lý..."):
                # Import torch ở đây để tránh lỗi khi khởi tạo
                import torch
                
                # Phân đoạn ảnh
                mask = generate_mask(image, model_loader._loaded_model)
                
                # Hiển thị kết quả
                cols = st.columns(3)
                with cols[0]:
                    st.image(image, caption="Ảnh gốc", use_column_width=True)
                with cols[1]:
                    st.image(mask * 255, caption="Mask phân đoạn", use_column_width=True)
                with cols[2]:
                    combined = apply_mask_to_image(image, mask)
                    st.image(combined, caption="Kết quả phân đoạn", use_column_width=True)

# Hướng dẫn sử dụng
st.markdown("---")
st.header("Lưu ý về lỗi PyTorch 2.6+")
st.markdown("""
Nếu bạn gặp lỗi khi tải mô hình trong PyTorch 2.6+:
1. Lỗi về `weights_only`: PyTorch 2.6 đã thay đổi tham số mặc định từ `False` sang `True`
2. Lỗi về `aux_classifier`: Kiểm tra cấu trúc mô hình DeepLabV3

Ứng dụng này sử dụng module `model_loader.py` để khắc phục các vấn đề trên.
Dù có thông báo lỗi "no running event loop" ở console, ứng dụng vẫn hoạt động bình thường.
""") 