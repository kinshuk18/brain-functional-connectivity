import os
import glob
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.svm import LinearSVC
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

def extract_dfc_variance(file_path):
    """Loads a 3D dFC array, calculates variance over time, and extracts 1D features."""
    try:
        # Load the 3D array (Expected shape: [Time_Windows, ROIs, ROIs])
        dfc_data = np.load(file_path)
        
        # Scrub hidden NaNs before math operations
        dfc_data = np.nan_to_num(dfc_data, nan=0.0)
        
        # Calculate the variance across the time axis (axis=0)
        variance_matrix = np.var(dfc_data, axis=0)
        
        # Extract the upper triangle to prevent duplicate features
        features = variance_matrix[np.triu_indices_from(variance_matrix, k=1)]
        return np.nan_to_num(features, nan=0.0)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None

def load_dynamic_dataset(cn_dir, mci_dir):
    """Iterates through directories to find and process dFC files, handling case-sensitivity."""
    X, y = [], []
    
    # Process Cognitively Normal (Class 0)
    cn_files = glob.glob(os.path.join(cn_dir, "**", "*_dfc.npy"), recursive=True)
    cn_files.extend(glob.glob(os.path.join(cn_dir, "**", "*_dFC.npy"), recursive=True))
    
    for f in cn_files:
        feats = extract_dfc_variance(f)
        if feats is not None:
            X.append(feats)
            y.append(0)
            
    # Process Mild Cognitive Impairment (Class 1)
    mci_files = glob.glob(os.path.join(mci_dir, "**", "*_dfc.npy"), recursive=True)
    mci_files.extend(glob.glob(os.path.join(mci_dir, "**", "*_dFC.npy"), recursive=True))
    
    for f in mci_files:
        feats = extract_dfc_variance(f)
        if feats is not None:
            X.append(feats)
            y.append(1)
            
    return np.array(X), np.array(y)

def main():
    print("============================================================")
    print(" EXPERIMENT 2 (Path A): Dynamic Functional Connectivity (dFC)")
    print("============================================================")
    
    # Pointing to your newly unified folders!
    cn_dir = "../dfc_matrices/CN"
    mci_dir = "../dfc_matrices/MCI"
    
    print("[1/3] Extracting Temporal Variance from dFC files...")
    X, y = load_dynamic_dataset(cn_dir, mci_dir)
    
    if len(X) == 0:
        print("Error: No dFC files found. Please ensure both PC1 and PC2 folders are merged into 'dfc_matrices'.")
        return
        
    print(f"      Successfully loaded {len(X)} subjects.")
    print(f"      Extracted {X.shape[1]} temporal flexibility features per subject.")
    
    print("\n[2/3] Initializing LOOCV Pipeline (StandardScaler -> Lasso -> SVM)...")
    loo = LeaveOneOut()
    y_true, y_pred = [], []
    
    lasso = Lasso(alpha=0.01, max_iter=10000, random_state=42)
    svm = LinearSVC(C=1.0, dual=False, random_state=42)
    
    print("[3/3] Training and Testing (Leave-One-Out)...")
    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        lasso.fit(X_train_scaled, y_train)
        selected_features = lasso.coef_ != 0
        
        if not np.any(selected_features):
            selected_features = np.ones(X_train.shape[1], dtype=bool)
            
        X_train_selected = X_train_scaled[:, selected_features]
        X_test_selected = X_test_scaled[:, selected_features]
        
        svm.fit(X_train_selected, y_train)
        pred = svm.predict(X_test_selected)
        
        y_true.append(y_test[0])
        y_pred.append(pred[0])
        
    acc = accuracy_score(y_true, y_pred)
    print("\n============================================================")
    print(f" dFC Variance Model Accuracy: {acc * 100:.2f}%")
    print("============================================================")
    print(classification_report(y_true, y_pred, target_names=['CN', 'MCI']))

if __name__ == "__main__":
    main()
