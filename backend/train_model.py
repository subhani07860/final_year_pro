# train_model.py
import os
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import CBAM_EfficientNet_ViT

# Paths to dataset directories
TRAIN_DIR = "C://Users//Subha//OneDrive//Desktop//TB_Chest_Radiography_Database-20250108T062923Z-001//TB_Chest_Radiography_Database//train"
VAL_DIR = "C://Users//Subha//OneDrive//Desktop//TB_Chest_Radiography_Database-20250108T062923Z-001//TB_Chest_Radiography_Database//validation"

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define data transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Load datasets
print("Loading datasets...")
train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform)
val_dataset = datasets.ImageFolder(VAL_DIR, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)  # Reduced batch size for testing
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

print(f"Loaded {len(train_dataset)} training samples and {len(val_dataset)} validation samples.")

# Initialize model, loss function, and optimizer
model = CBAM_EfficientNet_ViT(num_classes=2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters(), lr=0.001)

# Training loop
num_epochs = 2 
print("Starting training...")
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)  # Ensure data is on the correct device

        print(f"Batch {i+1}/{len(train_loader)} - images shape: {images.shape}, labels shape: {labels.shape}")

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Check for NaN loss 
        if torch.isnan(loss):
            print("Loss is NaN, skipping backward pass")
            continue

        # Backward pass and optimization
        optimizer.zero_grad()
        print(f"Before backward pass, loss: {loss.item()}")
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # Print loss every 100 batches
        if (i + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

    average_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Average Loss: {average_loss:.4f}")

# Save the trained model
torch.save(model.state_dict(), 'hybrid_model.pth')
print("Model saved as hybrid_model.pth")
