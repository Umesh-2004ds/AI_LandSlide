#utils.py
#79
import h5py
import numpy as np
import cv2
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# --- PyTorch U-Net Architecture ---
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=14, out_channels=1):
        super(UNet, self).__init__()
        self.down1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(256, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv3 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv2 = DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv1 = DoubleConv(128, 64)
        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        d3 = self.down3(self.pool2(d2))
        bottleneck = self.bottleneck(self.pool3(d3))
        up3 = self.up3(bottleneck)
        up3 = torch.cat([up3, d3], dim=1)
        up3 = self.conv3(up3)
        up2 = self.up2(up3)
        up2 = torch.cat([up2, d2], dim=1)
        up2 = self.conv2(up2)
        up1 = self.up1(up2)
        up1 = torch.cat([up1, d1], dim=1)
        up1 = self.conv1(up1)
        return self.final(up1)

# --- Helper Functions ---
def load_pytorch_model(model_path, device):
    """Loads the trained PyTorch .pth model."""
    model = UNet(in_channels=14, out_channels=1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval() # Set to evaluation mode
    return model

def process_h5_file(file_path):
    """Reads .h5, creates an RGB view, and formats the tensor for PyTorch."""
    with h5py.File(file_path, 'r') as hf:
        # Dynamically grab the first key (usually 'img')
        key = list(hf.keys())[0]
        image = hf[key][:]
    
    # Create RGB view for display (Normalization for human eyes)
    img_display = (image - image.min()) / (image.max() - image.min() + 1e-5)
    rgb_view = img_display[:, :, :3] 
    
    # Process for PyTorch Model (matching your Colab dataset class)
    image_resized = cv2.resize(image, (128, 128))
    image_norm = image_resized / 255.0
    image_transposed = np.transpose(image_norm, (2, 0, 1)) # (Channels, H, W)
    
    # Convert to Tensor and add batch dimension -> (1, 14, 128, 128)
    tensor = torch.tensor(image_transposed, dtype=torch.float32).unsqueeze(0)
    
    return tensor, rgb_view

def visualize_prediction(rgb_img, prediction_mask):
    """Creates a side-by-side plot: Original vs Predicted."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    
    ax[0].imshow(rgb_img)
    ax[0].set_title("Satellite Image (RGB)")
    ax[0].axis("off")
    
    heatmap = ax[1].imshow(prediction_mask, cmap='gray')
    ax[1].set_title("Predicted Landslide Risk Map")
    ax[1].axis("off")
    
    return fig
