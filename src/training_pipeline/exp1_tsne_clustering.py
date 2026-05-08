import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import argparse
import sys
import os

# Import your existing data loader so we don't duplicate code
try:
    from data_loader import load_dataset
except ImportError:
    print("Error: Could not find data_loader.py. Ensure this is run from the scripts directory.")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Experiment 1: t-SNE Clustering (With and Without PCA)")
    parser.add_argument("--cn_dir", type=str, default="../data/CN_fc")
    parser.add_argument("--mci_dir", type=str, default="../data/MCI_fc")
    args = parser.parse_args()

    print("============================================================")
    print(" EXPERIMENT 1: t-SNE & PCA Manifold Learning")
    print("============================================================")

    # 1. Load and Clean Data
    print("[1/4] Loading Static FC Data...")
    X, y, _ = load_dataset(args.cn_dir, args.mci_dir, verbose=False)
    X = np.nan_to_num(X, nan=0.0) # Scrub NaNs mathematically
    print(f"      Dataset loaded: {X.shape[0]} subjects, {X.shape[1]} features.")

    # 2. Standardize Features
    print("[2/4] Applying StandardScaler...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Dimensionality Reduction
    print("[3/4] Computing Manifolds (Perplexity mathematically locked to 8 for N=40)...")
    
    # Approach A: Raw t-SNE (No PCA)
    # init='pca' is best practice to preserve global structure before local clustering
    tsne_raw = TSNE(n_components=2, perplexity=8, random_state=42, init='pca', learning_rate='auto')
    X_tsne_raw = tsne_raw.fit_transform(X_scaled)

    # Approach B: PCA Compression -> t-SNE
    pca = PCA(n_components=10, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    tsne_pca = TSNE(n_components=2, perplexity=8, random_state=42, init='pca', learning_rate='auto')
    X_tsne_pca = tsne_pca.fit_transform(X_pca)

    # 4. Visualization Generation
    print("[4/4] Generating Comparative Scatter Plots...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    colors = ['blue' if label == 0 else 'red' for label in y]
    labels = ['True CN' if label == 0 else 'True MCI' for label in y]

    # Plot A Logic
    for i in range(len(y)):
        axes[0].scatter(X_tsne_raw[i, 0], X_tsne_raw[i, 1], c=colors[i], s=50, alpha=0.7,
                        label=labels[i] if labels[i] not in axes[0].get_legend_handles_labels()[1] else "")
    axes[0].set_title("A: t-SNE on Raw FC Features (1128 -> 2)", fontweight="bold")
    axes[0].set_xlabel("t-SNE Dimension 1")
    axes[0].set_ylabel("t-SNE Dimension 2")
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # Plot B Logic
    for i in range(len(y)):
        axes[1].scatter(X_tsne_pca[i, 0], X_tsne_pca[i, 1], c=colors[i], s=50, alpha=0.7,
                        label=labels[i] if labels[i] not in axes[1].get_legend_handles_labels()[1] else "")
    axes[1].set_title("B: PCA + t-SNE (1128 -> 10 -> 2)", fontweight="bold")
    axes[1].set_xlabel("t-SNE Dimension 1")
    axes[1].set_ylabel("t-SNE Dimension 2")
    axes[1].grid(True, linestyle='--', alpha=0.5)

    # Clean up legends
    handles, labels_list = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels_list, handles))
    axes[0].legend(by_label.values(), by_label.keys(), loc='best')
    axes[1].legend(by_label.values(), by_label.keys(), loc='best')

    plt.suptitle("Manifold Analysis: Natural Separation of CN vs MCI", fontsize=16, fontweight="bold")
    plt.tight_layout()

    output_file = "exp1_tsne_comparison_augmented.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n[SUCCESS] Image saved as '{output_file}'")

if __name__ == "__main__":
    main()
