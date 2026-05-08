"""
model_pipeline.py
=================
Training and evaluation module for the CN vs. MCI classification
pipeline using Leave-One-Out Cross-Validation (LOOCV).

Design rationale
----------------
With N=40 subjects and p=1,128 features we are firmly in the
"large-p, small-n" regime (p >> N).  A naïve SVM would over-fit
catastrophically.  The pipeline therefore applies two complementary
dimensionality-reduction strategies before the SVM:

Option A – L1-penalised Lasso (SelectFromModel)
    The Lasso drives many coefficients to exactly zero, performing
    embedded feature selection.  The surviving features are the most
    discriminative FC edges.  The regularisation strength α is chosen
    to keep the number of selected features << N.

Option B – PCA
    PCA projects the 1,128-dimensional feature space into a low-rank
    subspace that captures the dominant variance.  For N=40, retaining
    k << N components avoids over-parameterisation.

Both options are implemented; the caller selects via `reduction_method`.

LOOCV rationale
---------------
With N=40, k-fold CV (e.g. 10-fold → 4 samples per fold) introduces
high variance in the test estimates.  LOOCV is the gold standard for
tiny cohorts: every prediction is made on a subject whose data has
*never* been seen during training or feature selection, giving the
most unbiased estimate of generalisation error.

Important: StandardScaler and the dimensionality-reduction step are
fitted *inside* each LOOCV fold to prevent data leakage.
"""

import logging
from typing import Dict, Any, Literal

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import Lasso
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ---------------------------------------------------------------------------
# Module logger
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

# Type alias
ReductionMethod = Literal["lasso", "pca"]


# ---------------------------------------------------------------------------
# Pipeline factory
# ---------------------------------------------------------------------------

def build_pipeline(
    reduction_method: ReductionMethod = "lasso",
    lasso_alpha: float = 0.01,
    pca_n_components: int = 20,
    svm_C: float = 1.0,
) -> Pipeline:
    """
    Construct a scikit-learn Pipeline consisting of:
      1. StandardScaler        – zero-mean, unit-variance normalisation.
      2. Dimensionality reducer – Lasso-based feature selection OR PCA.
      3. Linear SVM             – with class_weight='balanced' to handle
                                  the equal but small class sizes.

    Parameters
    ----------
    reduction_method : {'lasso', 'pca'}
        Which dimensionality-reduction strategy to apply.
    lasso_alpha : float
        Regularisation strength for the Lasso (only used when
        ``reduction_method='lasso'``).  Larger values → sparser solutions.
    pca_n_components : int
        Number of principal components to retain (only used when
        ``reduction_method='pca'``).  Should be << N.
    svm_C : float
        Inverse regularisation strength for the SVM.  Smaller values
        produce a wider margin (more regularised).

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    scaler = StandardScaler()

    if reduction_method == "lasso":
        # Lasso with max_iter increased for convergence on high-dimensional data.
        lasso = Lasso(alpha=lasso_alpha, max_iter=10_000, random_state=42)
        reducer = SelectFromModel(estimator=lasso, prefit=False)
        step_name = f"lasso_select(alpha={lasso_alpha})"
    elif reduction_method == "pca":
        reducer = PCA(n_components=pca_n_components, random_state=42)
        step_name = f"pca(n={pca_n_components})"
    else:
        raise ValueError(
            f"reduction_method must be 'lasso' or 'pca', got '{reduction_method}'."
        )

    svm = SVC(
        kernel="linear",
        C=svm_C,
        class_weight="balanced",
        random_state=42,
        probability=False,  # not needed; speeds up training
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", scaler),
            ("reducer", reducer),
            ("svm", svm),
        ]
    )

    logger.info(
        "Pipeline built: StandardScaler → %s → LinearSVM(C=%s)",
        step_name,
        svm_C,
    )
    return pipeline


# ---------------------------------------------------------------------------
# LOOCV evaluation
# ---------------------------------------------------------------------------

def evaluate_loocv(
    X: np.ndarray,
    y: np.ndarray,
    reduction_method: ReductionMethod = "lasso",
    lasso_alpha: float = 0.01,
    pca_n_components: int = 20,
    svm_C: float = 1.0,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run Leave-One-Out Cross-Validation and compute classification metrics.

    The pipeline (scaler + reducer + SVM) is *refitted from scratch* on
    N-1 subjects for every fold to ensure no data leakage.

    Parameters
    ----------
    X : np.ndarray, shape (N, n_features)
        Feature matrix.
    y : np.ndarray, shape (N,)
        Binary labels (0 = CN, 1 = MCI).
    reduction_method : {'lasso', 'pca'}
        Dimensionality-reduction strategy.
    lasso_alpha : float
        Lasso regularisation strength (ignored if pca).
    pca_n_components : int
        PCA components to retain (ignored if lasso).
    svm_C : float
        SVM regularisation parameter.
    verbose : bool
        Print fold-by-fold progress and final metrics table.

    Returns
    -------
    results : dict
        Keys: 'y_true', 'y_pred', 'accuracy', 'precision', 'recall',
        'f1', 'confusion_matrix'.
    """
    # --- Validate inputs -------------------------------------------------- #
    if X.ndim != 2 or y.ndim != 1:
        raise ValueError(
            f"Expected X.ndim=2 and y.ndim=1; got {X.ndim} and {y.ndim}."
        )
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X has {X.shape[0]} rows but y has {y.shape[0]} elements."
        )
    n_samples = X.shape[0]

    # --- LOOCV ------------------------------------------------------------ #
    loo = LeaveOneOut()
    y_true: list = []
    y_pred: list = []

    logger.info(
        "Starting LOOCV (%d folds) with method='%s'.",
        n_samples,
        reduction_method,
    )

    for fold_idx, (train_idx, test_idx) in enumerate(loo.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        pipeline = build_pipeline(
            reduction_method=reduction_method,
            lasso_alpha=lasso_alpha,
            pca_n_components=pca_n_components,
            svm_C=svm_C,
        )

        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)

        y_true.append(int(y_test[0]))
        y_pred.append(int(pred[0]))

        if verbose:
            status = "✓" if pred[0] == y_test[0] else "✗"
            logger.info(
                "Fold %02d/%02d | true=%d pred=%d %s",
                fold_idx + 1,
                n_samples,
                y_test[0],
                pred[0],
                status,
            )

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    # --- Metrics ---------------------------------------------------------- #
    acc = accuracy_score(y_true_arr, y_pred_arr)
    prec = precision_score(
        y_true_arr, y_pred_arr, average="binary", zero_division=0
    )
    rec = recall_score(
        y_true_arr, y_pred_arr, average="binary", zero_division=0
    )
    f1 = f1_score(
        y_true_arr, y_pred_arr, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr)

    results: Dict[str, Any] = {
        "y_true": y_true_arr,
        "y_pred": y_pred_arr,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm,
    }

    # --- Print summary ---------------------------------------------------- #
    if verbose:
        _print_metrics(results, reduction_method)

    return results


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def _print_metrics(results: Dict[str, Any], method: str) -> None:
    """Print a formatted evaluation summary."""
    cm = results["confusion_matrix"]
    print("\n" + "=" * 60)
    print("  LOOCV Evaluation Results")
    print(f"  Dimensionality reduction : {method.upper()}")
    print("=" * 60)
    print(f"  Accuracy  : {results['accuracy']:.4f}  "
          f"({int(results['accuracy'] * len(results['y_true']))}"
          f"/{len(results['y_true'])} correct)")
    print(f"  Precision : {results['precision']:.4f}  "
          "(TP / (TP + FP))")
    print(f"  Recall    : {results['recall']:.4f}  "
          "(TP / (TP + FN))  [Sensitivity]")
    print(f"  F1-Score  : {results['f1']:.4f}  "
          "(harmonic mean of Precision & Recall)")
    print()
    print("  Confusion Matrix (rows=True, cols=Predicted):")
    print("             Pred CN  Pred MCI")
    print(f"  True CN  :   {cm[0, 0]:>4d}      {cm[0, 1]:>4d}")
    print(f"  True MCI :   {cm[1, 0]:>4d}      {cm[1, 1]:>4d}")
    print()
    print("  Full Classification Report:")
    print(
        classification_report(
            results["y_true"],
            results["y_pred"],
            target_names=["CN (0)", "MCI (1)"],
            zero_division=0,
        )
    )
    print("=" * 60)


# ---------------------------------------------------------------------------
# Convenience: train a final model on all data
# ---------------------------------------------------------------------------

def train_final_model(
    X: np.ndarray,
    y: np.ndarray,
    reduction_method: ReductionMethod = "lasso",
    lasso_alpha: float = 0.01,
    pca_n_components: int = 20,
    svm_C: float = 1.0,
) -> Pipeline:
    """
    Train the full pipeline on *all* available data.

    This model should NOT be used for performance evaluation (use
    ``evaluate_loocv`` for that).  Its purpose is biomarker extraction
    via ``explainability.py``.

    Parameters
    ----------
    X, y : np.ndarray
        Full feature matrix and labels.
    reduction_method, lasso_alpha, pca_n_components, svm_C : see above.

    Returns
    -------
    fitted Pipeline
    """
    pipeline = build_pipeline(
        reduction_method=reduction_method,
        lasso_alpha=lasso_alpha,
        pca_n_components=pca_n_components,
        svm_C=svm_C,
    )
    pipeline.fit(X, y)
    logger.info(
        "Final model trained on all %d subjects.", X.shape[0]
    )
    return pipeline


# ---------------------------------------------------------------------------
# Script entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from data_loader import load_dataset

    parser = argparse.ArgumentParser(
        description="Run LOOCV SVM pipeline for CN vs. MCI classification."
    )
    parser.add_argument("--cn_dir", required=True,
                        help="Path to CN fc/ directory.")
    parser.add_argument("--mci_dir", required=True,
                        help="Path to MCI fc_matrices/MCI/ directory.")
    parser.add_argument(
        "--method",
        default="lasso",
        choices=["lasso", "pca"],
        help="Dimensionality reduction method (default: lasso).",
    )
    parser.add_argument(
        "--lasso_alpha", type=float, default=0.01,
        help="Lasso regularisation alpha (default: 0.01).",
    )
    parser.add_argument(
        "--pca_components", type=int, default=20,
        help="PCA components to retain (default: 20).",
    )
    parser.add_argument(
        "--svm_C", type=float, default=1.0,
        help="SVM inverse regularisation strength (default: 1.0).",
    )
    args = parser.parse_args()

    X, y, subject_ids = load_dataset(
        cn_fc_dir=args.cn_dir,
        mci_fc_dir=args.mci_dir,
    )

    results = evaluate_loocv(
        X=X,
        y=y,
        reduction_method=args.method,
        lasso_alpha=args.lasso_alpha,
        pca_n_components=args.pca_components,
        svm_C=args.svm_C,
    )
