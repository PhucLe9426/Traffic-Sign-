# Traffic Sign Classification with Deep Learning

## Overview
This project implements a comprehensive deep learning system for traffic sign classification and semantic segmentation using PyTorch and ResNet50 architecture.

## Features
- **Multi-class Image Classification**: ResNet50-based model trained on 5 traffic sign categories
- **Interactive Web Application**: Streamlit-based web app for real-time image classification
- **Semantic Segmentation**: DeepLabV3 model for traffic sign segmentation
- **Automated Mask Generation**: OpenCV-based system for creating training masks
- **Transfer Learning**: Leverages pre-trained models for improved performance

## Project Structure
```
├── app.py                 # Streamlit web application
├── main.py               # Training script for classification model
├── model_loader.py       # Model loading utilities
├── create_sample_masks.py # Automated mask generation
├── best_model.pth        # Trained classification model
├── deeplabv3_best.pth    # Trained segmentation model
└── Filtered_Train/       # Training dataset (5 classes)
    ├── 1/               # Class 1 images
    ├── 2/               # Class 2 images
    ├── 3/               # Class 3 images
    ├── 4/               # Class 4 images
    └── 5/               # Class 5 images
```

## Technologies Used
- **Python**: Core programming language
- **PyTorch**: Deep learning framework
- **ResNet50**: Pre-trained CNN architecture for classification
- **DeepLabV3**: Semantic segmentation model
- **Streamlit**: Web application framework
- **OpenCV**: Computer vision library for image processing
- **PIL**: Python Imaging Library
- **Transfer Learning**: Leveraging pre-trained models

## Installation
```bash
# Clone the repository
git clone https://github.com/PhucLe9426/Traffic-Sign-Classification.git
cd Traffic-Sign-Classification

# Install dependencies
pip install torch torchvision streamlit opencv-python pillow numpy
```

## Usage

### Training the Model
```bash
python main.py
```

### Running the Web Application
```bash
streamlit run app.py
```

### Creating Sample Masks
```bash
python create_sample_masks.py
```

## Model Performance
- Classification accuracy on validation set
- Semantic segmentation with IoU and Dice metrics
- Real-time inference with confidence scoring

## Dataset
The project uses a custom dataset with 5 traffic sign categories, containing thousands of images for training and validation.

## License
This project is open source and available under the MIT License.