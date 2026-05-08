"""
run_pipeline.py
===============
Master orchestrator script for the CN vs. MCI resting-state fMRI
classification pipeline.

Usage
-----
python run_pipeline.py \\
    --cn_dir  /path/to/CN/results/fc \\
    --mci_dir /path/to/MCI/fc_matrices/MCI \\
    --method  lasso \\
    --top_k   10

The script will:
  1. Load and validate all FC matrices (data_loader.py).
  2. Run LOOCV and print accuracy / precision / recall / F1 / confusion
     matrix (model_pipeline.py).
  3. Train a final model on all 40 subjects and print the Top-K most
     discriminative functional connections (explainability.py).
"""

import argparse
import sys

from data_loader import load_dataset
from model_pipeline import evaluate_loocv, train_final_model
from explainability import run_explainability


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "End-to-end CN vs. MCI resting-state fMRI "
            "classification pipeline."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Data paths
    parser.add_argument(
        "--cn_dir",
        required=True,
        help=(
            "Directory containing CN FC matrices. "
            "Expected pattern: sub01_fc_matrix.npy … sub20_fc_matrix.npy"
        ),
    )
    parser.add_argument(
        "--mci_dir",
        required=True,
        help=(
            "Directory containing MCI FC matrices. "
            "Expected pattern: <SITE>_S_<ID>_FC.npy"
        ),
    )
    # Model hyper-parameters
    parser.add_argument(
        "--method",
        default="lasso",
        choices=["lasso", "pca"],
        help="Dimensionality-reduction strategy.",
    )
    parser.add_argument(
        "--lasso_alpha",
        type=float,
        default=0.01,
        help="L1 regularisation strength for Lasso feature selection.",
    )
    parser.add_argument(
        "--pca_components",
        type=int,
        default=20,
        help="Number of PCA components to retain.",
    )
    parser.add_argument(
        "--svm_C",
        type=float,
        default=1.0,
        help="SVM inverse regularisation (C). Smaller = more regularised.",
    )
    # Explainability
    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Number of top biomarker FC connections to display.",
    )
    parser.add_argument(
        "--save_matrix",
        action="store_true",
        help="Save the 48×48 SVM weight matrix to disk.",
    )
    parser.add_argument(
        "--output",
        default="svm_weight_matrix.npy",
        help="Output path for the SVM weight matrix.",
    )
    args = parser.parse_args()

    # ---------------------------------------------------------------------- #
    print("\n" + "█" * 60)
    print("  CN vs. MCI rsfMRI Classification Pipeline")
    print("█" * 60)

    # Step 1 – Data loading
    print("\n[Step 1/3] Loading FC matrices …")
    X, y, subject_ids = load_dataset(
        cn_fc_dir=args.cn_dir,
        mci_fc_dir=args.mci_dir,
        verbose=True,
    )

    import numpy as np
    X = np.nan_to_num(X, nan=0.0)

    # Step 2 – LOOCV evaluation
    print(f"\n[Step 2/3] Running LOOCV (method={args.method}) …")
    results = evaluate_loocv(
        X=X,
        y=y,
        reduction_method=args.method,
        lasso_alpha=args.lasso_alpha,
        pca_n_components=args.pca_components,
        svm_C=args.svm_C,
        verbose=True,
    )

    # Step 3 – Explainability
    print(f"\n[Step 3/3] Training final model & identifying top-{args.top_k} "
          "biomarkers …")
    final_pipeline = train_final_model(
        X=X,
        y=y,
        reduction_method=args.method,
        lasso_alpha=args.lasso_alpha,
        pca_n_components=args.pca_components,
        svm_C=args.svm_C,
    )
    weights_1d, weight_matrix, top_connections = run_explainability(
        X=X,
        y=y,
        fitted_pipeline=final_pipeline,
        top_k=args.top_k,
        save_weight_matrix=args.save_matrix,
        output_path=args.output,
    )

    print("\n" + "█" * 60)
    print("  Pipeline complete.")
    print(f"  LOOCV Accuracy : {results['accuracy']:.4f}")
    print(f"  LOOCV F1-Score : {results['f1']:.4f}")
    print("█" * 60 + "\n")


if __name__ == "__main__":
    sys.exit(main())
