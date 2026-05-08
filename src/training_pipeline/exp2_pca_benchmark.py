import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso
from sklearn.svm import LinearSVC
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, precision_score, recall_score
import sys
import warnings
warnings.filterwarnings('ignore')

try:
    from data_loader import load_dataset
except ImportError:
    print("Error: Could not find data_loader.py. Ensure this is run from the scripts directory.")
    sys.exit(1)

def main():
    print("============================================================")
    print(" EXPERIMENT 2: Dimensionality Reduction Benchmark (PCA vs Lasso)")
    print("============================================================")

    # 1. Load Data
    print("[1/4] Loading Static FC Data...")
    cn_dir = "../advanced_augmented_data/CN"
    mci_dir = "../advanced_augmented_data/MCI"
    X, y, _ = load_dataset(cn_dir, mci_dir, verbose=False)
    X = np.nan_to_num(X, nan=0.0)
    
    # 2. Generate the PCA Variance Plot (For the Professor)
    print("[2/4] Analyzing PCA Variance...")
    scaler_full = StandardScaler()
    X_scaled_full = scaler_full.fit_transform(X)
    
    # Fit PCA on all components possible (N min(samples, features) = 40)
    pca_full = PCA()
    pca_full.fit(X_scaled_full)
    cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
    
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='-', color='b')
    plt.axhline(y=0.90, color='r', linestyle='--', label='90% Variance Threshold')
    plt.title("PCA Cumulative Explained Variance", fontweight='bold')
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig("exp2_pca_variance_plot_augmented.png", dpi=300, bbox_inches='tight')
    print("      -> Saved 'exp2_pca_variance_plot_augmented.png'")

    # Determine how many components are needed for 90% variance
    n_components_90 = np.argmax(cumulative_variance >= 0.90) + 1
    print(f"      -> {n_components_90} components explain 90% of the brain variance.")

    # 3. Setup the LOOCV Benchmark
    print("\n[3/4] Running LOOCV Benchmark on 3 Pipelines...")
    loo = LeaveOneOut()
    
    # Storage for predictions
    preds_raw = []
    preds_pca = []
    preds_lasso = []
    y_true = []

    # Initialize models
    svm_raw = LinearSVC(C=1.0, dual=False, random_state=42)
    svm_pca = LinearSVC(C=1.0, dual=False, random_state=42)
    svm_lasso = LinearSVC(C=1.0, dual=False, random_state=42)
    
    # Using the optimal components found above
    pca = PCA(n_components=n_components_90, random_state=42)
    lasso = Lasso(alpha=0.01, max_iter=10000, random_state=42)

    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        y_true.append(y_test[0])

        # Scale Data (Crucial to fit only on train to prevent leakage)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Pipeline A: Raw Features (All 1128) -> SVM
        svm_raw.fit(X_train_scaled, y_train)
        preds_raw.append(svm_raw.predict(X_test_scaled)[0])

        # Pipeline B: PCA -> SVM
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)
        svm_pca.fit(X_train_pca, y_train)
        preds_pca.append(svm_pca.predict(X_test_pca)[0])

        # Pipeline C: Lasso -> SVM (Your baseline)
        lasso.fit(X_train_scaled, y_train)
        selected_features = lasso.coef_ != 0
        if not np.any(selected_features):
            selected_features = np.ones(X_train.shape[1], dtype=bool)
        
        X_train_lasso = X_train_scaled[:, selected_features]
        X_test_lasso = X_test_scaled[:, selected_features]
        svm_lasso.fit(X_train_lasso, y_train)
        preds_lasso.append(svm_lasso.predict(X_test_lasso)[0])

    # 4. Results
    print("\n[4/4] Benchmark Complete. Generating Report...")
    print("\n============================================================")
    print(" PERFORMANCE COMPARISON (N=40, LOOCV)")
    print("============================================================")
    
    def print_metrics(name, y_true, y_pred):
        acc = accuracy_score(y_true, y_pred) * 100
        prec = precision_score(y_true, y_pred) * 100
        rec = recall_score(y_true, y_pred) * 100
        print(f"{name:.<25} Accuracy: {acc:>5.1f}% | Precision: {prec:>5.1f}% | Recall: {rec:>5.1f}%")

    print_metrics("1. Raw Features (No PCA)", y_true, preds_raw)
    print_metrics(f"2. PCA (n={n_components_90})", y_true, preds_pca)
    print_metrics("3. LASSO Selection", y_true, preds_lasso)
    print("============================================================\n")

if __name__ == "__main__":
    main()
