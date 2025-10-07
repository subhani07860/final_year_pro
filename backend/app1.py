# app.py
from flask import Flask, render_template, request, redirect
import torch
import tensorflow as tf
from PIL import Image
import cv2
import os
import numpy as np
from torchvision import transforms
from model import CBAM_EfficientNet_ViT, get_gradcam_heatmap, overlay_heatmap_on_image

app = Flask(__name__)

# Load the hybrid tuberculosis model
model = CBAM_EfficientNet_ViT()
model.load_state_dict(torch.load('hybrid_model.pth', map_location=torch.device('cpu')))
model.eval()

# Load the chest X-ray detector model
xray_detector = tf.keras.models.load_model('chest_xray_detector.h5')

os.makedirs('static', exist_ok=True)

# Define transformations for tuberculosis model
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)

    # Save the original image
    original_image_path = os.path.join('static', 'original_image.png')
    image = Image.open(file.stream).convert('RGB')
    image.save(original_image_path)  # Save the original image

    # Preprocess the image
    image_tensor = transform(image).unsqueeze(0)  # Ensure a batch dimension

    # Check if the image is a chest X-ray
    if not is_chest_xray(image):
        return render_template('result.html', error="The uploaded image is not a chest X-ray.")

    # Get model prediction and confidence
    output = model(image_tensor)
    pred_class = output.argmax(dim=1).item()
    confidence = torch.nn.functional.softmax(output, dim=1)[0, pred_class].item() * 100
    tb_detected = pred_class == 1  # Assuming 1 indicates tuberculosis

    # Generate Grad-CAM heatmap
    heatmap = get_gradcam_heatmap(model, image_tensor)
    image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    overlayed_image = overlay_heatmap_on_image(heatmap, image_cv, tb_detected)

    # Save the overlayed image
    overlayed_image_path = os.path.join('static', 'overlayed_image.png')
    cv2.imwrite(overlayed_image_path, overlayed_image)

    return render_template('result.html', 
                           original_image='static/original_image.png',  # Pass the original image path
                           image='static/overlayed_image.png', 
                           prediction="Tuberculosis Detected" if tb_detected else "Normal", 
                           confidence=f"{confidence:.2f}%")

def is_chest_xray(image):
    """
    Checks if the uploaded image is a chest X-ray using the chest_xray_detector model.
    """
    # Preprocess the image for the chest X-ray detector model
    xray_image = image.resize((224, 224))
    xray_array = np.array(xray_image) / 255.0
    xray_array = np.expand_dims(xray_array, axis=0)  # Add batch dimension

    # Debug: Print the image array details
    print("Image Shape:", xray_array.shape)
    print("Min Pixel Value:", np.min(xray_array))
    print("Max Pixel Value:", np.max(xray_array))

    # Predict if it's a chest X-ray
    prediction = xray_detector.predict(xray_array)
    print("Prediction:", prediction)  # Debug: Log the prediction

    # Threshold for detecting a chest X-ray (adjust if necessary)
    threshold = 0.5
    is_xray = prediction[0][0] > threshold
    print(f"Is Chest X-ray: {is_xray} (Threshold: {threshold})")  # Debug output

    return is_xray

if __name__ == '__main__':
    app.run(debug=True)
