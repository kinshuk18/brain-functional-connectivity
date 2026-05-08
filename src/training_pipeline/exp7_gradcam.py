import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from monai.visualize import GradCAM
from torch.utils.data import Dataset, DataLoader

# 1. 3D CNN Architecture
class Brain3DCNN(nn.Module):
    def __init__(self):
        super(Brain3DCNN, self).__init__()
        self.conv1 = nn.Conv3d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv3d(16, 32, kernel_size=3, padding=1)
        # We will extract features from this final convolution layer!
        self.conv3 = nn.Conv3d(32, 64, kernel_size=3, padding=1) 
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc_lazy = nn.LazyLinear(128) 
        self.dropout = nn.Dropout(0.5)
        self.out = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = self.flatten(x)
        x = self.dropout(self.relu(self.fc_lazy(x)))
        x = self.out(x)
        return x

# 2. Dataset Loader (Simplified for inference)
class fMRIDataset(Dataset):
    def __init__(self, file_paths, labels):
        self.file_paths = file_paths
        self.labels = labels

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img = nib.load(self.file_paths[idx])
        data = img.get_fdata()
        if len(data.shape) == 4:
            data = np.mean(data, axis=3)
        data = np.nan_to_num(data)
        if np.max(data) > 0:
            data = data / np.max(data)
        tensor_data = torch.tensor(data, dtype=torch.float32).unsqueeze(0)
        return tensor_data, torch.tensor(self.labels[idx], dtype=torch.long)

def main():
    print("============================================================")
    print(" EXPERIMENT 7: Generating Grad-CAM Brain Heatmaps")
    print("============================================================")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Paths
    cn_files = glob.glob("/home/cse/Desktop/adni_project/fsl_processing/CN/*_func_filtered.nii.gz")
    mci_files = glob.glob("/home/cse/Desktop/adni_project/fsl_processing/MCI/*/func_mni.nii.gz")
    
    all_files = cn_files + mci_files
    labels = [0]*len(cn_files) + [1]*len(mci_files)
    dataset = fMRIDataset(all_files, labels)
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    model = Brain3DCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("[INFO] Quickly re-training to generate weights...")
    model.train()
    for epoch in range(5): # Just 5 epochs is enough to get features
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
    print("[SUCCESS] Model trained. Generating Grad-CAM...")
    model.eval()
    
    # Grab the very first MCI patient to visualize
    mci_patient_path = mci_files[0]
    img = nib.load(mci_patient_path)
    data = img.get_fdata()
    if len(data.shape) == 4:
        data = np.mean(data, axis=3)
    data = np.nan_to_num(data)
    if np.max(data) > 0:
        data = data / np.max(data)
        
    input_tensor = torch.tensor(data, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    
    # Initialize MONAI Grad-CAM looking at our 3rd convolutional layer
    cam = GradCAM(nn_module=model, target_layers="conv3")
    
    # Generate Heatmap for Class 1 (MCI)
    heatmap = cam(x=input_tensor, class_idx=1)
    
    # Convert back to CPU numpy for plotting
    heatmap = heatmap.squeeze().cpu().detach().numpy()
    original_img = input_tensor.squeeze().cpu().detach().numpy()
    
    # We plot the middle slice of the 3D volume (Z-axis)
    middle_slice = original_img.shape[2] // 2
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original MCI Brain Slice")
    plt.imshow(np.rot90(original_img[:, :, middle_slice]), cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.title("Grad-CAM Heatmap (What the AI sees)")
    plt.imshow(np.rot90(original_img[:, :, middle_slice]), cmap='gray')
    plt.imshow(np.rot90(heatmap[:, :, middle_slice]), cmap='jet', alpha=0.5) # Overlay heatmap
    plt.axis('off')
    
    output_path = "/home/cse/Desktop/adni_project/mci_gradcam_result.png"
    plt.savefig(output_path, bbox_inches='tight')
    print(f"\n[JACKPOT] Heatmap saved successfully at: {output_path}")

if __name__ == "__main__":
    main()
