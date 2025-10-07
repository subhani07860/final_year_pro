from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

model = load_model('chest_xray_detector.h5')

# Load and preprocess an image
image = Image.open('C://Users//Subha//OneDrive//Desktop//detect//validation//chest_xray//chest_xray-9.png').resize((224, 224))
image_array = np.array(image) / 255.0
if len(image_array.shape) == 2:
    image_array = np.stack([image_array] * 3, axis=-1)  # Handle grayscale
image_array = np.expand_dims(image_array, axis=0)

# Predict
prediction = model.predict(image_array)
print("Prediction:", prediction)
