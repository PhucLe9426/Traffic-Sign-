import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io

# Set page config
st.set_page_config(page_title="Image Classification App", layout="wide")

# Load model
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(weights='DEFAULT').to(device)
    checkpoint = torch.load("best_model.pth", map_location=device)
    num_classes = len(checkpoint['classes'])
    model.fc = nn.Linear(model.fc.in_features, num_classes).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint['classes'], device

# Image preprocessing
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

# Main app
def main():
    st.title("Image Classification App")
    st.write("Upload an image and the model will classify it!")

    try:
        model, classes, device = load_model()
    except Exception as e:
        st.error("Error loading model. Please make sure the model file exists.")
        return

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Uploaded Image', use_column_width=True)

        # Make prediction
        try:
            input_tensor = preprocess_image(image).to(device)
            with torch.no_grad():
                output = model(input_tensor)
                probabilities = torch.nn.functional.softmax(output[0], dim=0)
                predicted_class = torch.argmax(probabilities).item()

            # Display results
            st.write("## Prediction Results")
            st.write(f"Predicted Class: {classes[predicted_class]}")
            st.write(f"Confidence: {probabilities[predicted_class]*100:.2f}%")

            # Show top 3 predictions
            top_3_probs, top_3_indices = torch.topk(probabilities, 3)
            st.write("### Top 3 Predictions:")
            for i, (prob, idx) in enumerate(zip(top_3_probs, top_3_indices)):
                st.write(f"{i+1}. {classes[idx]}: {prob*100:.2f}%")

        except Exception as e:
            st.error(f"Error during prediction: {str(e)}")

if __name__ == "__main__":
    main() 