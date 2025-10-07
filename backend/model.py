# model.py
import torch
import torch.nn as nn
from torchvision import models
from transformers import ViTModel
import numpy as np
import cv2

# CBAM Module
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, ratio=8):
        super(ChannelAttention, self).__init__()
        self.fc1 = nn.Conv2d(in_channels, in_channels // ratio, 1, bias=False)
        self.fc2 = nn.Conv2d(in_channels // ratio, in_channels, 1, bias=False)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu(self.fc1(x.mean(dim=(2, 3), keepdim=True))))
        max_out = self.fc2(self.relu(self.fc1(x.amax(dim=(2, 3), keepdim=True))))
        return self.sigmoid(avg_out + max_out) * x

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = x.mean(dim=1, keepdim=True)
        max_out, _ = x.max(dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1))) * x

class CBAM(nn.Module):
    def __init__(self, in_channels, ratio=8, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, ratio)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

# CBAM_EfficientNet_ViT Model with CBAM Integrated
class CBAM_EfficientNet_ViT(nn.Module):
    def __init__(self, num_classes=2):
        super(CBAM_EfficientNet_ViT, self).__init__()
        
        # Load EfficientNet with CBAM
        self.efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        effnet_feature_dim = 320  # Based on the debug output from EfficientNet
        self.efficientnet.classifier = nn.Identity()  # Remove final classification layer

        # Add CBAM to specific layers in EfficientNet with corrected channel sizes
        self.cbam1 = CBAM(32)   # Layer 0
        self.cbam2 = CBAM(16)   # Layer 1
        self.cbam3 = CBAM(24)   # Layer 2
        self.cbam4 = CBAM(40)   # Layer 3
        self.cbam5 = CBAM(80)   # Layer 4
        self.cbam6 = CBAM(112)  # Layer 5
        
        # Vision Transformer (ViT)
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
        vit_feature_dim = 768  # Based on the debug output from ViT

        # Combined classifier
        combined_features_dim = effnet_feature_dim + vit_feature_dim  # 320 + 768 = 1088
        self.classifier = nn.Sequential(
            nn.Linear(combined_features_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, input_image):
        # EfficientNet with CBAM
        x = self.efficientnet.features[0](input_image)
        x = self.cbam1(x)

        x = self.efficientnet.features[1](x)
        x = self.cbam2(x)

        x = self.efficientnet.features[2](x)
        x = self.cbam3(x)

        x = self.efficientnet.features[3](x)
        x = self.cbam4(x)

        x = self.efficientnet.features[4](x)
        x = self.cbam5(x)

        x = self.efficientnet.features[5](x)
        x = self.cbam6(x)

        x = self.efficientnet.features[6](x)
        x = self.efficientnet.features[7](x)
        effnet_features = x.mean(dim=[2, 3])  # Global average pooling

        # Vision Transformer (ViT) features
        vit_features = self.vit(pixel_values=input_image).last_hidden_state[:, 0, :]

        # Concatenate EfficientNet and ViT features and classify
        combined_features = torch.cat((effnet_features, vit_features), dim=1)
        return self.classifier(combined_features)


# Grad-CAM Heatmap Generation
import torch.nn.functional as F


import torch
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt

def get_gradcam_heatmap(model, input_tensor):
    activations = []
    gradients = []

    def save_activation_hook(module, input, output):
        activations.append(output)

    def save_gradient_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    # Hook an intermediate layer (adjust if necessary)
    layer = model.efficientnet.features[3]
    hook_activation = layer.register_forward_hook(save_activation_hook)
    hook_gradient = layer.register_backward_hook(save_gradient_hook)

    output = model(input_tensor)
    pred_class = output.argmax(dim=1)
    
    model.zero_grad()
    one_hot_output = torch.zeros_like(output)
    one_hot_output[0][pred_class] = 1
    output.backward(one_hot_output)
    
    activation = activations[0]
    gradient = gradients[0]
    
    weights = F.adaptive_avg_pool2d(gradient, 1).view(-1)
    heatmap = torch.zeros(activation.size()[2:], dtype=torch.float32)
    
    for i in range(len(weights)):
        heatmap += weights[i] * activation[0, i, :, :]
    
    heatmap = F.relu(heatmap)
    heatmap /= heatmap.max() if heatmap.max() > 0 else 1e-6
    
    return heatmap.detach().cpu().numpy()

def overlay_heatmap_on_image(heatmap, original_image, tb_detected=False):
    heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    heatmap_resized = (heatmap_resized - heatmap_resized.min()) / (heatmap_resized.max() - heatmap_resized.min()) * 255
    heatmap_resized = np.uint8(heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    
    blended_image = cv2.addWeighted(original_image, 0.6, heatmap_colored, 0.4, 0)
    
    label = "Tuberculosis Detected" if tb_detected else "Normal"
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(blended_image, label, (20, 30), font, 1, (255, 255, 255), 2, cv2.LINE_AA)
    
    return blended_image

