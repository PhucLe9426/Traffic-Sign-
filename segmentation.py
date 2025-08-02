import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import datasets, transforms, models
import cv2
import numpy as np
import os
from PIL import Image
import multiprocessing
import matplotlib.pyplot as plt

# Fix cho PyTorch 2.6+ - thêm các globals an toàn cho numpy
import torch.serialization
try:
    # Thêm numpy scalar vào danh sách globals an toàn
    from numpy._core.multiarray import scalar
    torch.serialization.add_safe_globals([scalar])
except:
    print("Không thể thêm numpy scalar vào danh sách globals an toàn")

# Kiểm tra thiết bị (GPU nếu có, nếu không thì dùng CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Tiền xử lý dữ liệu
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Chuẩn hóa theo ImageNet
])

# Chuẩn bị transform cho ảnh đầu vào
transform_seg = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Hàm tạo mask tự động từ ảnh - đã tối ưu hóa
def create_mask(image_path):
    # Đọc ảnh và tiền xử lý
    img = cv2.imread(image_path)
    if img is None:
        return np.zeros((224, 224), dtype=np.uint8)
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Phát hiện cạnh với Canny
    edges = cv2.Canny(blurred, 50, 150)
    
    # Làm dày đường biên
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)
    
    # Tìm contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Tạo mask từ contour lớn nhất
    mask = np.zeros_like(gray)
    if contours:
        # Lấy contour có diện tích lớn nhất
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.fillPoly(mask, [largest_contour], 1)
    
    # Resize mask về kích thước đồng nhất
    mask = cv2.resize(mask, (224, 224), interpolation=cv2.INTER_NEAREST)
    return mask

# Các hàm đánh giá mô hình phân đoạn
def calculate_iou(pred_mask, true_mask, smooth=1e-6):
    """Tính toán IoU (Intersection over Union)"""
    intersection = np.logical_and(pred_mask, true_mask).sum()
    union = np.logical_or(pred_mask, true_mask).sum()
    iou = (intersection + smooth) / (union + smooth)
    return iou

def calculate_dice(pred_mask, true_mask, smooth=1e-6):
    """Tính toán Dice coefficient"""
    intersection = np.logical_and(pred_mask, true_mask).sum()
    dice = (2. * intersection + smooth) / (pred_mask.sum() + true_mask.sum() + smooth)
    return dice

def calculate_pixel_accuracy(pred_mask, true_mask):
    """Tính toán Pixel Accuracy"""
    correct_pixels = (pred_mask == true_mask).sum()
    total_pixels = pred_mask.size
    return correct_pixels / total_pixels

def evaluate_model(model, test_loader, criterion):
    """Đánh giá mô hình trên tập test và trả về các độ đo"""
    model.eval()
    val_loss = 0.0
    ious, dices, accuracies = [], [], []
    
    with torch.no_grad():
        for inputs, masks in test_loader:
            inputs, masks = inputs.to(device), masks.to(device)
            outputs = model(inputs)['out']
            loss = criterion(outputs, masks)
            val_loss += loss.item()
            
            # Chuyển đổi outputs thành mask nhị phân
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            true_masks = masks.cpu().numpy()
            
            # Tính toán các độ đo cho mỗi ảnh trong batch
            for i in range(preds.shape[0]):
                ious.append(calculate_iou(preds[i], true_masks[i]))
                dices.append(calculate_dice(preds[i], true_masks[i]))
                accuracies.append(calculate_pixel_accuracy(preds[i], true_masks[i]))
                
    # Tính trung bình cho toàn bộ tập test
    mean_iou = np.mean(ious)
    mean_dice = np.mean(dices)
    mean_accuracy = np.mean(accuracies)
    mean_loss = val_loss / len(test_loader)
    
    return {
        'loss': mean_loss,
        'iou': mean_iou,
        'dice': mean_dice,
        'accuracy': mean_accuracy
    }

# Hàm vẽ biểu đồ lịch sử huấn luyện
def plot_training_history(history, save_path='training_history.png'):
    """Vẽ biểu đồ lịch sử huấn luyện"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss')
    axes[0, 0].plot(history['val_loss'], label='Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].set_title('Loss')
    
    # IoU
    axes[0, 1].plot(history['val_iou'], label='Validation IoU')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('IoU')
    axes[0, 1].legend()
    axes[0, 1].set_title('IoU (Intersection over Union)')
    
    # Dice
    axes[1, 0].plot(history['val_dice'], label='Validation Dice')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Dice')
    axes[1, 0].legend()
    axes[1, 0].set_title('Dice Coefficient')
    
    # Accuracy
    axes[1, 1].plot(history['val_accuracy'], label='Validation Accuracy')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    axes[1, 1].set_title('Pixel Accuracy')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# Dataset cho phân đoạn ảnh
class SegmentationFromClassificationDataset(Dataset):
    def __init__(self, root_dir, transform_img=None, cache_masks=True):
        self.root_dir = root_dir
        self.transform_img = transform_img
        self.cache_masks = cache_masks
        self.image_paths = []
        self.labels = []
        self.masks_cache = {}
        
        # Thu thập tất cả đường dẫn ảnh và nhãn
        for class_idx, class_folder in enumerate(os.listdir(root_dir)):
            class_path = os.path.join(root_dir, class_folder)
            if os.path.isdir(class_path):
                for img_file in os.listdir(class_path):
                    if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        self.image_paths.append(os.path.join(class_path, img_file))
                        self.labels.append(class_idx)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # Đọc ảnh
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Trả về ảnh trống nếu không thể đọc
            img = Image.new('RGB', (224, 224))
            mask = torch.zeros((224, 224), dtype=torch.long)
            if self.transform_img:
                img = self.transform_img(img)
            return img, mask
        
        # Sử dụng cache để tăng tốc nếu có thể
        if self.cache_masks and img_path in self.masks_cache:
            mask = self.masks_cache[img_path]
        else:
            mask = create_mask(img_path)
            mask = torch.from_numpy(mask).long()
            if self.cache_masks:
                self.masks_cache[img_path] = mask
        
        # Apply transform
        if self.transform_img:
            img = self.transform_img(img)
        
        return img, mask

def analyze_dataset(dataset_path):
    """Phân tích dataset và in thông tin"""
    train_dataset = datasets.ImageFolder(root=dataset_path, transform=transform)
    
    train_size = int(0.8 * len(train_dataset))
    test_size = len(train_dataset) - train_size
    
    train_subset, test_subset = random_split(train_dataset, [train_size, test_size])
    
    print(f"Số mẫu trong tập huấn luyện: {len(train_subset)}")
    print(f"Số mẫu trong tập kiểm tra: {len(test_subset)}")
    
    # Kiểm tra số mẫu từng lớp
    class_counts = Counter(train_dataset.targets)
    for class_name, count in class_counts.items():
        class_label = list(train_dataset.class_to_idx.keys())[list(train_dataset.class_to_idx.values()).index(class_name)]
        print(f"Lớp {class_label}: {count} mẫu")

# Tạo và cấu hình mô hình DeepLabV3
def create_model(num_classes=2, pretrained=True):
    """Tạo mô hình DeepLabV3 với cấu hình phù hợp"""
    if pretrained:
        model = models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
    else:
        model = models.segmentation.deeplabv3_resnet50(weights=None)
    
    # Thay đổi lớp phân loại chính để phù hợp với số lớp của chúng ta
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    
    # Thay đổi auxiliary classifier nếu có
    if hasattr(model, 'aux_classifier') and model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    
    return model

def train_segmentation_model(dataset_path, model_save_path="deeplabv3_best.pth", num_epochs=1):
    """Huấn luyện mô hình phân đoạn"""
    # Load dataset
    train_dataset_seg = SegmentationFromClassificationDataset(
        root_dir=dataset_path, 
        transform_img=transform_seg,
        cache_masks=True
    )
    
    # Chia dataset thành tập train và test
    train_size = int(0.8 * len(train_dataset_seg))
    test_size = len(train_dataset_seg) - train_size
    train_dataset_seg, test_dataset_seg = random_split(train_dataset_seg, [train_size, test_size])

    # Tạo DataLoader với num_workers=0 để tránh lỗi trên Windows
    train_loader_seg = DataLoader(
        train_dataset_seg, 
        batch_size=4, 
        shuffle=True, 
        num_workers=0, 
        pin_memory=True, 
        drop_last=True
    )
    test_loader_seg = DataLoader(
        test_dataset_seg, 
        batch_size=4, 
        shuffle=False, 
        num_workers=0, 
        pin_memory=True, 
        drop_last=True
    )

    # Tạo mô hình DeepLabV3 với hàm create_model
    model_seg = create_model(num_classes=2, pretrained=True).to(device)

    # Định nghĩa loss function và optimizer
    criterion_seg = nn.CrossEntropyLoss(ignore_index=255)
    optimizer_seg = optim.Adam(model_seg.parameters(), lr=0.001)
    
    # Thêm scheduler để giảm learning rate theo thời gian
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_seg, 
        mode='min', 
        factor=0.5, 
        patience=3, 
        verbose=True
    )

    # Lưu lịch sử huấn luyện
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_iou': [],
        'val_dice': [],
        'val_accuracy': []
    }

    # Huấn luyện với Early Stopping
    patience = 5
    best_loss = float('inf')
    patience_counter = 0

    for epoch in range(num_epochs):
        # Training phase
        model_seg.train()
        running_loss_seg = 0.0

        for inputs, masks in train_loader_seg:
            inputs, masks = inputs.to(device), masks.to(device)
            optimizer_seg.zero_grad()
            outputs_seg = model_seg(inputs)['out']
            loss_seg = criterion_seg(outputs_seg, masks)
            loss_seg.backward()
            optimizer_seg.step()
            running_loss_seg += loss_seg.item()

        epoch_loss_seg = running_loss_seg / len(train_loader_seg)
        
        # Đánh giá mô hình trên tập validation
        metrics = evaluate_model(model_seg, test_loader_seg, criterion_seg)
        val_loss = metrics['loss']
        val_iou = metrics['iou']
        val_dice = metrics['dice']
        val_accuracy = metrics['accuracy']
        
        # Cập nhật lịch sử
        history['train_loss'].append(epoch_loss_seg)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)
        history['val_dice'].append(val_dice)
        history['val_accuracy'].append(val_accuracy)
        
        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {epoch_loss_seg:.4f}, Val Loss: {val_loss:.4f}")
        print(f"IoU: {val_iou:.4f}, Dice: {val_dice:.4f}, Accuracy: {val_accuracy:.4f}")
        
        # Cập nhật scheduler
        scheduler.step(val_loss)

        # Lưu mô hình tốt nhất
        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            print(f"Saving best model with validation loss: {val_loss:.4f}")
            
            # Lưu mô hình không sử dụng strict=False để tránh lỗi khi tải lại
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_seg.state_dict(),
                'optimizer_state_dict': optimizer_seg.state_dict(),
                'val_loss': val_loss,
                'val_iou': val_iou,
                'val_dice': val_dice,
                'val_accuracy': val_accuracy,
                'history': history,
                'num_classes': 2  # Lưu số lớp để dễ dàng tạo lại mô hình khi tải
            }, model_save_path, pickle_protocol=4)  # Sử dụng pickle protocol 4 cho khả năng tương thích cao hơn
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered!")
                break

    # Vẽ và lưu biểu đồ lịch sử huấn luyện
    plot_training_history(history, 'training_metrics.png')
    print("Huấn luyện phân đoạn hoàn tất!")
    return model_save_path

# Hàm dự đoán mask từ ảnh mới
def predict_segmentation(model, image_path):
    """Dự đoán phân đoạn từ một ảnh đầu vào"""
    # Load mô hình
    model.eval()
    
    # Đọc và xử lý ảnh
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform_seg(img).unsqueeze(0).to(device)
    
    # Dự đoán
    with torch.no_grad():
        output = model(img_tensor)['out']
        output = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
    
    return output

# Hàm tải mô hình an toàn với PyTorch 2.6+
def safe_load_model(model_path, map_location=None):
    """Tải mô hình với các cài đặt an toàn cho PyTorch 2.6+"""
    try:
        # Thử tải với weights_only=False (cách an toàn nhất khi bạn tin tưởng nguồn checkpoint)
        checkpoint = torch.load(model_path, map_location=map_location, weights_only=False)
        print("Đã tải mô hình thành công với weights_only=False")
        return checkpoint
    except Exception as e1:
        print(f"Lỗi khi tải với weights_only=False: {e1}")
        try:
            # Thêm numpy scalar vào danh sách globals an toàn (nếu chưa thêm)
            import numpy as np
            from numpy._core.multiarray import scalar
            torch.serialization.add_safe_globals([scalar])
            
            # Thử tải lại với weights_only=True
            checkpoint = torch.load(model_path, map_location=map_location, weights_only=True)
            print("Đã tải mô hình thành công với weights_only=True sau khi thêm scalar vào safe_globals")
            return checkpoint
        except Exception as e2:
            print(f"Vẫn không thể tải mô hình: {e2}")
            raise

# Hàm đánh giá mô hình đã huấn luyện trên tập test
def test_model(model_path, dataset_path):
    """Đánh giá mô hình đã huấn luyện trên tập test"""
    try:
        # Tải checkpoint
        checkpoint = safe_load_model(model_path, map_location=device)
        
        # Lấy số lớp từ checkpoint (hoặc mặc định là 2)
        num_classes = checkpoint.get('num_classes', 2)
        
        # Tạo mô hình với cấu hình giống khi huấn luyện
        model = create_model(num_classes=num_classes, pretrained=False).to(device)
        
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
        
        # Tạo dataset và dataloader cho test
        test_dataset = SegmentationFromClassificationDataset(
            root_dir=dataset_path,
            transform_img=transform_seg
        )
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=0)
        
        # Đánh giá
        criterion = nn.CrossEntropyLoss(ignore_index=255)
        metrics = evaluate_model(model, test_loader, criterion)
        
        print("\n===== Kết quả đánh giá mô hình =====")
        print(f"Loss: {metrics['loss']:.4f}")
        print(f"IoU: {metrics['iou']:.4f}")
        print(f"Dice: {metrics['dice']:.4f}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        
        return metrics
    except Exception as e:
        print(f"Lỗi trong quá trình test mô hình: {e}")
        return None

# Chạy code chính
if __name__ == "__main__":
    multiprocessing.freeze_support()
    
    # Đường dẫn đến dataset
    filtered_train_path = "Filtered_Train"
    
    # Phân tích dataset
    analyze_dataset(filtered_train_path)
    
    # Huấn luyện mô hình
    model_path = train_segmentation_model(filtered_train_path)
    
    # Đánh giá mô hình sau khi huấn luyện
    test_model(model_path, filtered_train_path)
    
    print(f"Model saved to {model_path}")
