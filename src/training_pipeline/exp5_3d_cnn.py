import os
import glob
import torch
import torch.nn as nn
import nibabel as nib
import numpy as np
from torch.utils.data import Dataset, DataLoader

# 1. Lightweight 3D CNN Architecture
class Brain3DCNN(nn.Module):
    def __init__(self):
        super(Brain3DCNN, self).__init__()
        # 3D Convolutions to extract spatial features
        self.conv1 = nn.Conv3d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv3d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv3d(32, 64, kernel_size=3, padding=1)
        
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        
        # LazyLinear automatically calculates the input size from the flattened 3D tensor!
        self.fc_lazy = nn.LazyLinear(128) 
        self.out = nn.Linear(128, 2) # 2 classes: CN (0) and MCI (1)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = self.flatten(x)
        x = self.relu(self.fc_lazy(x))
        x = self.out(x)
        return x

# 2. Custom NIfTI Dataset Loader
class fMRIDataset(Dataset):
    def __init__(self, file_paths, labels):
        self.file_paths = file_paths
        self.labels = labels

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # Load NIfTI file
        img = nib.load(self.file_paths[idx])
        data = img.get_fdata()
        
        # fMRI is 4D (X, Y, Z, Time). For spatial 3D CNN, we take the mean across the time axis
        if len(data.shape) == 4:
            data = np.mean(data, axis=3)
            
        # Normalize voxel values between 0 and 1
        data = np.nan_to_num(data)
        if np.max(data) > 0:
            data = data / np.max(data)
            
        # Convert to PyTorch Tensor: Add channel dimension (1, X, Y, Z)
        tensor_data = torch.tensor(data, dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return tensor_data, label

def main():
    print("============================================================")
    print(" EXPERIMENT 5: 3D CNN GPU Memory Test")
    print("============================================================")
    
    # NEW Local paths inside adni_project!
    cn_files = glob.glob("/home/cse/Desktop/adni_project/fsl_processing/CN/*_func_filtered.nii.gz")
    mci_files = glob.glob("/home/cse/Desktop/adni_project/fsl_processing/MCI/*/func_mni.nii.gz")
    
    if not cn_files or not mci_files:
        print("[ERROR] Could not find one or both sets of .nii files. Please check paths.")
        print(f"Found {len(cn_files)} CN scans and {len(mci_files)} MCI scans.")
        return
        
    print(f"[INFO] Successfully located {len(cn_files)} CN scans and {len(mci_files)} MCI scans.")
    
    all_files = cn_files + mci_files
    labels = [0]*len(cn_files) + [1]*len(mci_files)
    
    dataset = fMRIDataset(all_files, labels)
    
    # Using a small batch size of 2 to protect your RTX 3060's 12GB VRAM
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using compute device: {device}")
    
    model = Brain3DCNN().to(device)
    
    print("[INFO] Attempting to load a 3D batch and pass it through the GPU...")
    try:
        for batch_data, batch_labels in dataloader:
            # Move the massive 3D arrays to the GPU
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
            
            print(f"[SUCCESS] Loaded 3D Tensor Shape: {batch_data.shape}")
            
            # Forward pass through the network
            outputs = model(batch_data)
            print(f"[SUCCESS] Model Output Shape: {outputs.shape}")
            print("\n[JACKPOT] The RTX 3060 successfully processed the 3D NIfTI volumes without running out of memory!")
            break # We just want to test one batch to ensure it fits in VRAM
            
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("\n[FAILED] GPU Ran Out of Memory (OOM). We need to downsample the images or use mixed precision.")
        else:
            print(f"\n[ERROR] {e}")

if __name__ == "__main__":
    main()
