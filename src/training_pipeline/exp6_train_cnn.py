import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
import nibabel as nib
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split

# 1. 3D CNN Architecture
class Brain3DCNN(nn.Module):
    def __init__(self):
        super(Brain3DCNN, self).__init__()
        self.conv1 = nn.Conv3d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv3d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv3d(32, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc_lazy = nn.LazyLinear(128) 
        self.dropout = nn.Dropout(0.5) # Added dropout to prevent overfitting
        self.out = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = self.flatten(x)
        x = self.dropout(self.relu(self.fc_lazy(x)))
        x = self.out(x)
        return x

# 2. Dataset Loader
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
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return tensor_data, label

def main():
    print("============================================================")
    print(" EXPERIMENT 6: 3D CNN Training Loop")
    print("============================================================")
    
    # Load Paths
    cn_files = glob.glob("/home/cse/Desktop/adni_project/fsl_processing/CN/*_func_filtered.nii.gz")
    mci_files = glob.glob("/home/cse/Desktop/adni_project/fsl_processing/MCI/*/func_mni.nii.gz")
    
    all_files = cn_files + mci_files
    labels = [0]*len(cn_files) + [1]*len(mci_files)
    
    dataset = fMRIDataset(all_files, labels)
    
    # 80% Train, 20% Test Split
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Brain3DCNN().to(device)
    
    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 10
    print(f"[INFO] Starting Training on {device} for {epochs} Epochs...\n")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {running_loss/len(train_loader):.4f}")
        
    print("\n[SUCCESS] Training Complete! Validating Model...")
    
    # Validation Loop
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    accuracy = 100 * correct / total
    print(f"[RESULT] Model Accuracy on Test Set: {accuracy:.2f}%")

if __name__ == "__main__":
    main()
