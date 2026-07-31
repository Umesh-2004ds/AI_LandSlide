    import os
    import time
    import torch
    from torch.utils.data import Dataset ,DataLoader
    import numpy as np
    import cv2
    import h5py
    import torch.nn as nn
    import torch.optim as optim

    train_image_dir = "D:/land/data/sample_images/TrainData/img"
    train_mask_dir  = "D:/land/data/sample_images/TrainData/mask"

    train_images = sorted([os.path.join(train_image_dir, f) for f in os.listdir(train_image_dir)])
    train_masks  = sorted([os.path.join(train_mask_dir, f) for f in os.listdir(train_mask_dir)])
    print(len(train_images), len(train_masks))



    class LandslideDataset(Dataset):
        def __init__(self, image_paths, mask_paths):
            self.image_paths = image_paths
            self.mask_paths = mask_paths

        def __len__(self):
            return len(self.image_paths)

        def __getitem__(self, idx):

            with h5py.File(self.image_paths[idx], 'r') as hf:
                image = hf['img'][:]

            image = cv2.resize(image, (128, 128))
            image = image / 255.0
            image = np.transpose(image, (2, 0, 1))

            with h5py.File(self.mask_paths[idx], 'r') as hf:
                mask = hf['mask'][:]

            mask = cv2.resize(mask, (128, 128))
            mask = np.expand_dims(mask, axis=0)

            return torch.tensor(image, dtype=torch.float32), \
                torch.tensor(mask, dtype=torch.float32)


    # ✅ CREATE DATASET OUTSIDE CLASS
    train_dataset = LandslideDataset(train_images, train_masks)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

    images, masks = next(iter(train_loader))
    print(images.shape)
    print(masks.shape)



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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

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
        
    model = UNet().to(device)

        

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)




    start = time.time()
    images, masks = next(iter(train_loader))
    end = time.time()

    print("Time to load one batch:", end - start, "seconds")



    num_epochs = 30
    best_loss = float("inf")

    model.train()

    for epoch in range(num_epochs):
        running_loss = 0.0

        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, masks)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")

        # Save best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), "best_model.pth")#0.0184