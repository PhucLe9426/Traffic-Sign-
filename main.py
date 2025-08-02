import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import datasets, transforms, models
import cv2
import numpy as np
import os
from PIL import Image
import multiprocessing

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    transform_cls = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    filtered_train_path = r"H:\My Drive\DL_Dataset\Data\Filtered_Train"  # Update this path to your local path
    train_dataset_cls = datasets.ImageFolder(root=filtered_train_path, transform=transform_cls)

    train_size = int(0.8 * len(train_dataset_cls))
    test_size = len(train_dataset_cls) - train_size
    train_dataset_cls, test_dataset_cls = random_split(train_dataset_cls, [train_size, test_size])

    # Adjust num_workers based on CPU cores
    num_workers = min(4, multiprocessing.cpu_count())
    
    train_loader_cls = DataLoader(train_dataset_cls, batch_size=32, shuffle=True, 
                                num_workers=num_workers, pin_memory=True)
    test_loader_cls = DataLoader(test_dataset_cls, batch_size=32, shuffle=False, 
                               num_workers=num_workers, pin_memory=True)

    print(f"Number of training samples: {len(train_dataset_cls)}")
    print(f"Number of test samples: {len(test_dataset_cls)}")

    model_cls = models.resnet50(weights='DEFAULT').to(device)
    num_features = model_cls.fc.in_features
    model_cls.fc = nn.Linear(num_features, len(train_dataset_cls.dataset.classes)).to(device)
    criterion_cls = nn.CrossEntropyLoss()
    optimizer_cls = optim.Adam(model_cls.parameters(), lr=0.001)

    num_epochs = 5
    patience = 5
    best_acc = 0.0
    patience_counter = 0

    for epoch in range(num_epochs):
        model_cls.train()
        running_loss_cls = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader_cls:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer_cls.zero_grad()
            outputs_cls = model_cls(inputs)
            loss_cls = criterion_cls(outputs_cls, labels)
            loss_cls.backward()
            optimizer_cls.step()

            running_loss_cls += loss_cls.item()
            _, predicted = torch.max(outputs_cls.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss_cls = running_loss_cls / len(train_loader_cls)
        epoch_acc = 100 * correct / total

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss_cls:.4f}, Accuracy: {epoch_acc:.2f}%")

        # Validation phase
        model_cls.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in test_loader_cls:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model_cls(inputs)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        print(f"Validation Accuracy: {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_cls.state_dict(),
                'optimizer_state_dict': optimizer_cls.state_dict(),
                'best_acc': best_acc,
                'classes': train_dataset_cls.dataset.classes
            }, "best_model.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered!")
                break

    print("Training completed!")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()