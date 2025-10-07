# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras.callbacks import EarlyStopping
# from tensorflow.keras.applications import DenseNet121
# from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
# from tensorflow.keras.models import Model

# # Data Preprocessing with Augmentation for Chest X-ray Training Set
# train_datagen = ImageDataGenerator(
#     rescale=1./255,
#     rotation_range=10,
#     width_shift_range=0.1,
#     height_shift_range=0.1,
#     brightness_range=[0.8, 1.2],
#     horizontal_flip=True
# )

# validation_datagen = ImageDataGenerator(rescale=1./255)

# train_generator = train_datagen.flow_from_directory(
#     'C://Users//Subha//OneDrive//Desktop//detect//train',  # Path to the "train" folder
#     target_size=(224, 224),
#     batch_size=32,
#     class_mode='binary'  # Two classes: normal and tuberculosis (binary classification)
# )

# validation_generator = validation_datagen.flow_from_directory(
#     'C://Users//Subha//OneDrive//Desktop//detect//validation',  # Path to the "validation" folder
#     target_size=(224, 224),
#     batch_size=32,
#     class_mode='binary'  # Two classes: normal and tuberculosis
# )

# # Load DenseNet121 model pre-trained on ImageNet
# base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# # Build the model
# x = base_model.output
# x = GlobalAveragePooling2D()(x)
# x = Dense(1, activation='sigmoid')(x)
# model = Model(inputs=base_model.input, outputs=x)

# # Freeze the base model layers
# base_model.trainable = False

# # Compile the model
# model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# # Early Stopping Callback to Prevent Overfitting
# early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# # Train the model
# history = model.fit(
#     train_generator,
#     steps_per_epoch=len(train_generator),
#     epochs=3,  # You can adjust the number of epochs
#     validation_data=validation_generator,
#     validation_steps=len(validation_generator),
#     callbacks=[early_stopping]
# )

# # Save the model
# model.save('chest_xray_detector_densenet.h5')



import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models
import os

# Paths to your dataset
train_dir = 'C://Users//Subha//OneDrive//Desktop//detect//train'
validation_dir = 'C://Users//Subha//OneDrive//Desktop//detect//validation'

# Verify dataset structure
if not os.path.exists(train_dir) or not os.path.exists(validation_dir):
    raise Exception("Dataset directories not found. Ensure 'train/' and 'validation/' folders exist.")

# Data Generators
train_datagen = ImageDataGenerator(
    rescale=1.0/255,               # Normalize pixel values
    rotation_range=20,             # Augmentation: rotate
    width_shift_range=0.2,         # Augmentation: horizontal shift
    height_shift_range=0.2,        # Augmentation: vertical shift
    shear_range=0.2,               # Augmentation: shear
    zoom_range=0.2,                # Augmentation: zoom
    horizontal_flip=True           # Augmentation: flip
)

val_datagen = ImageDataGenerator(rescale=1.0/255)  # Only normalize for validation

# Train and Validation Data Generators
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),        # Resize images
    batch_size=32,                 # Batch size
    class_mode='binary'            # Binary classification (chest_xray vs non_chest_xray)
)

validation_generator = val_datagen.flow_from_directory(
    validation_dir,
    target_size=(224, 224),        # Resize images
    batch_size=32,                 # Batch size
    class_mode='binary'            # Binary classification
)

# Print class indices for verification
print("Class indices:", train_generator.class_indices)

# Model Definition
base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # Freeze base model

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')  # Sigmoid for binary classification
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train the Model
history = model.fit(
    train_generator,
    epochs=5,                     # Adjust epochs based on dataset size
    validation_data=validation_generator
)

# Save the model
model.save('chest_xray_detector.h5')
print("Model saved as 'chest_xray_detector.h5'")

# Test with an image (example usage)
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array

def predict_image(image_path, model):
    img = load_img(image_path, target_size=(224, 224))  # Resize image
    img_array = img_to_array(img) / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    prediction = model.predict(img_array)[0][0]  # Get sigmoid output
    if prediction > 0.5:
        return "The uploaded image is a chest X-ray."
    else:
        return "The uploaded image is not a chest X-ray."

# Example prediction
test_image_path = "path_to_test_image.jpg"
loaded_model = tf.keras.models.load_model('chest_xray_detector.h5')
print(predict_image(test_image_path, loaded_model))
