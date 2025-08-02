import torch
import torch.nn as nn
from torchvision import models
import os
import numpy as np

# Fix cho torch.load trong PyTorch 2.6+
try:
    import torch.serialization
    from numpy._core.multiarray import scalar
    torch.serialization.add_safe_globals([scalar])
    print("Đã thêm numpy scalar vào danh sách globals an toàn")
except Exception as e:
    print(f"Cảnh báo: Không thể thêm numpy scalar vào danh sách globals an toàn: {e}")
    try:
        import torch.serialization
        scalar_types = [np.int64, np.float64]
        torch.serialization.add_safe_globals(scalar_types)
        print("Đã thêm numpy scalar types vào danh sách globals an toàn")
    except Exception as e:
        print(f"Cảnh báo: Không thể thêm numpy scalar types vào danh sách globals an toàn: {e}")

# Thiết bị để chạy mô hình
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Tạo mô hình DeepLabV3
def create_model(num_classes=2, pretrained=False):
    """Tạo mô hình DeepLabV3 với cấu hình phù hợp"""
    model = models.segmentation.deeplabv3_resnet50(weights='DEFAULT' if pretrained else None)
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    
    # Xử lý aux_classifier nếu có
    if hasattr(model, 'aux_classifier') and model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    
    return model.to(device)

# Hàm tải mô hình an toàn
def safe_load_model(model_path, map_location=None):
    """Tải mô hình với các cài đặt an toàn cho PyTorch 2.6+"""
    # Danh sách các cách thử tải mô hình
    loading_methods = [
        # Phương pháp 1: Sử dụng weights_only=False
        lambda: torch.load(model_path, map_location=map_location, weights_only=False),
        
        # Phương pháp 2: Thêm numpy scalar và thử lại với weights_only=False
        lambda: (torch.serialization.add_safe_globals([np.int64, np.float64]) or
                torch.load(model_path, map_location=map_location, weights_only=False)),
        
        # Phương pháp 3: Thử với weights_only=True và làm các thủ tục an toàn
        lambda: torch.load(model_path, map_location=map_location, weights_only=True),
        
        # Phương pháp 4: Sử dụng pickle_loads mặc định (Legacy)
        lambda: torch.load(model_path, map_location=map_location, 
                         pickle_module=torch._C._pickle)
    ]
    
    # Thử từng phương pháp cho đến khi thành công
    last_error = None
    for i, method in enumerate(loading_methods):
        try:
            print(f"Đang thử phương pháp tải mô hình #{i+1}...")
            checkpoint = method()
            print(f"Đã tải mô hình thành công với phương pháp #{i+1}")
            return checkpoint
        except Exception as e:
            last_error = e
            print(f"Lỗi khi thử phương pháp #{i+1}: {e}")
            continue
    
    # Nếu tất cả phương pháp đều thất bại
    raise last_error

# Hàm tải mô hình hoàn chỉnh 
def load_segmentation_model(model_path=None, use_pretrained=False):
    """Tải mô hình phân đoạn từ file hoặc sử dụng mô hình pretrained"""
    
    # Sử dụng mô hình pretrained nếu được yêu cầu
    if use_pretrained:
        print("Sử dụng mô hình DeepLabV3 pretrained")
        model = create_model(num_classes=2, pretrained=True)
        model.eval()
        return model, True, None
    
    # Kiểm tra đường dẫn mô hình
    if model_path is None or not os.path.exists(model_path):
        # Tìm mô hình trong thư mục hiện tại
        default_paths = ["deeplabv3_best.pth", os.path.join(os.getcwd(), "deeplabv3_best.pth")]
        for path in default_paths:
            if os.path.exists(path):
                model_path = path
                break
        
        if model_path is None or not os.path.exists(model_path):
            print("Không tìm thấy file mô hình. Sử dụng mô hình pretrained.")
            model = create_model(num_classes=2, pretrained=True)
            model.eval()
            return model, True, None
    
    # Tải mô hình từ file
    try:
        print(f"Đang tải mô hình từ {model_path}...")
        checkpoint = safe_load_model(model_path, map_location=device)
        
        # Lấy số lớp từ checkpoint (nếu có) hoặc mặc định là 2
        num_classes = checkpoint.get('num_classes', 2)
        
        # Tạo mô hình với cấu hình phù hợp
        model = create_model(num_classes=num_classes, pretrained=False)
        
        # Tải trọng số mô hình
        try:
            model.load_state_dict(checkpoint['model_state_dict'])
            print("Đã tải trọng số mô hình thành công")
        except Exception as e:
            print(f"Lỗi khi tải state_dict: {e}")
            # Thử tải với strict=False
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            print("Đã tải trọng số mô hình với strict=False")
            
        model.eval()
        
        # Lấy thông tin metrics nếu có
        metrics = None
        if all(key in checkpoint for key in ['val_iou', 'val_dice', 'val_accuracy', 'val_loss']):
            metrics = {
                'IoU': checkpoint['val_iou'],
                'Dice': checkpoint['val_dice'],
                'Accuracy': checkpoint['val_accuracy'],
                'Loss': checkpoint['val_loss']
            }
            
        return model, True, metrics
    
    except Exception as e:
        print(f"Lỗi khi tải mô hình: {e}")
        # Sử dụng mô hình pretrained khi gặp lỗi
        model = create_model(num_classes=2, pretrained=True)
        model.eval()
        return model, False, None

# Lưu trữ mô hình đã tải để sử dụng lại
_loaded_model = None
_model_metrics = None

# Hàm để tải hoặc truy xuất mô hình đã tải
def get_model(model_path=None, use_pretrained=False, force_reload=False):
    """Lấy mô hình đã tải hoặc tải mô hình mới nếu cần"""
    global _loaded_model, _model_metrics
    
    if _loaded_model is None or force_reload:
        _loaded_model, success, _model_metrics = load_segmentation_model(model_path, use_pretrained)
        
    return _loaded_model, _model_metrics

# Kiểm tra khi chạy trực tiếp
if __name__ == "__main__":
    print(f"Thiết bị: {device}")
    print(f"PyTorch version: {torch.__version__}")
    
    # Thử tải mô hình
    model_paths = ["deeplabv3_best.pth", os.path.join(os.getcwd(), "deeplabv3_best.pth")]
    
    for path in model_paths:
        if os.path.exists(path):
            print(f"Đang kiểm tra tải mô hình từ {path}...")
            model, success, metrics = load_segmentation_model(path)
            if success:
                print("Tải mô hình thành công!")
                if metrics:
                    print(f"Metrics: IoU={metrics['IoU']:.4f}, Dice={metrics['Dice']:.4f}")
            else:
                print("Không thể tải mô hình.")
            break
    else:
        print("Không tìm thấy file mô hình. Sử dụng mô hình pretrained.")
        model, success, _ = load_segmentation_model(use_pretrained=True)
        print("Tải mô hình pretrained thành công!") 