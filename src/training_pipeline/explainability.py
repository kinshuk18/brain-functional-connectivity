"""
explainability.py
=================
Biomarker identification module for the CN vs. MCI classification pipeline.

Mathematical rationale for SVM weight-based XAI
------------------------------------------------
For a linear SVM the decision function is:

    f(x) = w · x + b

where w ∈ ℝ^p is the weight vector learned in *feature space*.

After fitting on the full dataset (N=40), |w_i| encodes how much
feature i (= FC edge between ROI-pair (r, c)) influences the decision
boundary.  A large positive weight → higher FC pushes the classifier
toward MCI; a large negative weight → higher FC pushes toward CN.
Ranking by |w_i| identifies the most discriminative FC edges —
i.e., the candidate biomarkers for MCI.

When Lasso pre-selection is used, the SVM operates in the reduced
feature space.  The weights are mapped back to original feature indices
before constructing the 48×48 weight matrix.

Harvard-Oxford 48-Region Cortical Atlas labels
-----------------------------------------------
The Harvard-Oxford Cortical Structural Atlas parcellates each hemisphere
into 48 regions (bilateral → 48 unique cortical areas in the symmetric
half-brain version used here).  Labels are ordered as they appear in
the FSL atlas file.
"""

import logging
from typing import List, Optional, Tuple

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel

# ---------------------------------------------------------------------------
# Module logger
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Harvard-Oxford 48-region cortical atlas label list
# (bilateral, ordered as per FSL HarvardOxford-cort-maxprob-thr25-1mm)
# ---------------------------------------------------------------------------
HARVARD_OXFORD_48_LABELS: List[str] = [
    "Frontal Pole",                          # 0
    "Insular Cortex",                        # 1
    "Superior Frontal Gyrus",                # 2
    "Middle Frontal Gyrus",                  # 3
    "Inferior Frontal Gyrus, pars triangularis",  # 4
    "Inferior Frontal Gyrus, pars opercularis",   # 5
    "Precentral Gyrus",                      # 6
    "Temporal Pole",                         # 7
    "Superior Temporal Gyrus, anterior",     # 8
    "Superior Temporal Gyrus, posterior",    # 9
    "Middle Temporal Gyrus, anterior",       # 10
    "Middle Temporal Gyrus, posterior",      # 11
    "Middle Temporal Gyrus, temporooccipital",  # 12
    "Inferior Temporal Gyrus, anterior",     # 13
    "Inferior Temporal Gyrus, posterior",    # 14
    "Inferior Temporal Gyrus, temporooccipital",  # 15
    "Postcentral Gyrus",                     # 16
    "Superior Parietal Lobule",              # 17
    "Supramarginal Gyrus, anterior",         # 18
    "Supramarginal Gyrus, posterior",        # 19
    "Angular Gyrus",                         # 20
    "Lateral Occipital Cortex, superior",    # 21
    "Lateral Occipital Cortex, inferior",    # 22
    "Intracalcarine Cortex",                 # 23
    "Frontal Medial Cortex",                 # 24
    "Juxtapositional Lobule Cortex",         # 25
    "Subcallosal Cortex",                    # 26
    "Paracingulate Gyrus",                   # 27
    "Cingulate Gyrus, anterior",             # 28
    "Cingulate Gyrus, posterior",            # 29
    "Precuneous Cortex",                     # 30
    "Cuneal Cortex",                         # 31
    "Frontal Orbital Cortex",                # 32
    "Parahippocampal Gyrus, anterior",       # 33
    "Parahippocampal Gyrus, posterior",      # 34
    "Lingual Gyrus",                         # 35
    "Temporal Fusiform Cortex, anterior",    # 36
    "Temporal Fusiform Cortex, posterior",   # 37
    "Temporal Occipital Fusiform Cortex",    # 38
    "Occipital Fusiform Gyrus",              # 39
    "Frontal Operculum Cortex",              # 40
    "Central Opercular Cortex",              # 41
    "Parietal Operculum Cortex",             # 42
    "Planum Polare",                         # 43
    "Heschl's Gyrus",                        # 44
    "Planum Temporale",                      # 45
    "Supracalcarine Cortex",                 # 46
    "Occipital Pole",                        # 47
]

N_ROIS: int = len(HARVARD_OXFORD_48_LABELS)  # 48
N_FEATURES: int = N_ROIS * (N_ROIS - 1) // 2  # 1 128


# ---------------------------------------------------------------------------
# Weight extraction
# ---------------------------------------------------------------------------

def extract_svm_weights(fitted_pipeline: Pipeline) -> np.ndarray:
    """
    Extract and map SVM weight vector back to the original 1,128-feature
    space, accounting for any upstream dimensionality reduction.

    Handles two cases:
    - Lasso / SelectFromModel  → Boolean mask; weights are scattered into
      the selected feature positions.
    - PCA                      → Projection; weights are back-projected via
      the transpose of the component matrix:
          w_original = V^T · w_pca   (V = PCA components, shape k×p)

    Parameters
    ----------
    fitted_pipeline : sklearn.pipeline.Pipeline
        A fitted pipeline with steps ['scaler', 'reducer', 'svm'].

    Returns
    -------
    weights : np.ndarray, shape (1128,)
        SVM weights in the original feature space.  Each element
        corresponds to one upper-triangle FC edge.

    Raises
    ------
    KeyError
        If the expected pipeline steps are not found.
    ValueError
        If the weight vector has an unexpected shape.
    """
    try:
        svm = fitted_pipeline.named_steps["svm"]
        reducer = fitted_pipeline.named_steps["reducer"]
    except KeyError as exc:
        raise KeyError(
            "Pipeline must contain steps named 'svm' and 'reducer'."
        ) from exc

    # SVM coefficients in the (possibly reduced) feature space
    # coef_ shape: (1, n_features_in_svm) for binary classification
    svm_weights_reduced = svm.coef_.ravel()  # → (n_reduced_features,)

    # --- Back-project to original 1,128-feature space -------------------- #
    if isinstance(reducer, SelectFromModel):
        # Lasso/SelectFromModel: get boolean mask of selected features
        support_mask = reducer.get_support()  # shape (1128,)
        weights = np.zeros(N_FEATURES, dtype=float)
        weights[support_mask] = svm_weights_reduced
        n_selected = support_mask.sum()
        logger.info(
            "Lasso selected %d / %d features; "
            "remaining weights are zero.",
            n_selected,
            N_FEATURES,
        )

    elif isinstance(reducer, PCA):
        # PCA: back-project via component transpose
        # V shape: (k, p) where k = n_components, p = 1128
        # w_original = V^T · w_pca, shape (p,)
        V = reducer.components_  # (k, p)
        weights = V.T @ svm_weights_reduced  # (p,)
        logger.info(
            "PCA back-projection: %d components → %d original features.",
            V.shape[0],
            weights.shape[0],
        )

    else:
        # Fallback: assume no dimensionality reduction was applied
        if svm_weights_reduced.shape[0] != N_FEATURES:
            raise ValueError(
                f"SVM weight vector length {svm_weights_reduced.shape[0]} "
                f"does not match expected {N_FEATURES}. "
                "Cannot back-project; check pipeline structure."
            )
        weights = svm_weights_reduced
        logger.info("No recognised reducer; using SVM weights directly.")

    if weights.shape[0] != N_FEATURES:
        raise ValueError(
            f"Back-projected weight vector has length {weights.shape[0]}, "
            f"expected {N_FEATURES}."
        )

    return weights


# ---------------------------------------------------------------------------
# Weight → 2-D matrix mapping
# ---------------------------------------------------------------------------

def weights_to_matrix(weights: np.ndarray, n_rois: int = N_ROIS) -> np.ndarray:
    """
    Reconstruct the symmetric 48×48 weight matrix from the 1-D
    upper-triangle weight vector.

    The absolute weight |w_ij| at position (i,j) reflects the
    discriminative importance of the FC edge between ROI-i and ROI-j.

    Parameters
    ----------
    weights : np.ndarray, shape (1128,)
        Flat upper-triangle weight vector.
    n_rois : int
        Number of ROIs. Default 48.

    Returns
    -------
    W : np.ndarray, shape (48, 48)
        Symmetric weight matrix (upper and lower triangles filled,
        diagonal = 0).
    """
    if weights.shape[0] != n_rois * (n_rois - 1) // 2:
        raise ValueError(
            f"weights length {weights.shape[0]} does not match "
            f"n_rois={n_rois} (expected {n_rois*(n_rois-1)//2})."
        )

    W = np.zeros((n_rois, n_rois), dtype=float)
    row_idx, col_idx = np.triu_indices(n=n_rois, k=1)
    W[row_idx, col_idx] = weights
    W[col_idx, row_idx] = weights  # symmetrise
    return W


# ---------------------------------------------------------------------------
# Top-K biomarker identification
# ---------------------------------------------------------------------------

def identify_top_connections(
    weights: np.ndarray,
    atlas_labels: Optional[List[str]] = None,
    top_k: int = 10,
    verbose: bool = True,
) -> List[Tuple[int, int, str, str, float]]:
    """
    Identify the ``top_k`` most discriminative FC connections.

    Connections are ranked by |weight| in descending order.  A positive
    weight means greater FC in that edge is associated with MCI;
    a negative weight means greater FC is associated with CN.

    Parameters
    ----------
    weights : np.ndarray, shape (1128,)
        SVM weights in original feature space (from ``extract_svm_weights``).
    atlas_labels : list of str, optional
        Region names indexed by ROI number.
        Defaults to ``HARVARD_OXFORD_48_LABELS``.
    top_k : int
        Number of top connections to return. Default 10.
    verbose : bool
        Print a formatted table.

    Returns
    -------
    top_connections : list of (roi_i, roi_j, label_i, label_j, weight)
        Sorted by |weight| descending.
    """
    if atlas_labels is None:
        atlas_labels = HARVARD_OXFORD_48_LABELS

    if len(atlas_labels) != N_ROIS:
        raise ValueError(
            f"atlas_labels has {len(atlas_labels)} entries; "
            f"expected {N_ROIS}."
        )

    # Build index → ROI-pair mapping
    row_idx, col_idx = np.triu_indices(n=N_ROIS, k=1)

    # Rank by absolute weight
    abs_weights = np.abs(weights)
    ranked_indices = np.argsort(abs_weights)[::-1]  # descending

    top_connections: List[Tuple[int, int, str, str, float]] = []
    for rank, feat_idx in enumerate(ranked_indices[:top_k]):
        roi_i = int(row_idx[feat_idx])
        roi_j = int(col_idx[feat_idx])
        label_i = atlas_labels[roi_i]
        label_j = atlas_labels[roi_j]
        w = float(weights[feat_idx])
        top_connections.append((roi_i, roi_j, label_i, label_j, w))

    if verbose:
        _print_top_connections(top_connections)

    return top_connections


def _print_top_connections(
    top_connections: List[Tuple[int, int, str, str, float]]
) -> None:
    """Print a formatted table of the top discriminative FC edges."""
    print("\n" + "=" * 80)
    print("  Top Most Predictive Functional Connections (MCI vs. CN)")
    print("=" * 80)
    print(
        f"  {'Rank':<5} {'ROI-i':>5} {'ROI-j':>5}  "
        f"{'Weight':>10}  {'Direction':<8}  Connection"
    )
    print("-" * 80)
    for rank, (roi_i, roi_j, label_i, label_j, w) in enumerate(
        top_connections, start=1
    ):
        direction = "→ MCI" if w > 0 else "→ CN "
        print(
            f"  {rank:<5} {roi_i:>5} {roi_j:>5}  "
            f"{w:>+10.4f}  {direction}    "
            f"{label_i}  ↔  {label_j}"
        )
    print("=" * 80)
    print(
        "  Interpretation:\n"
        "    Positive weight: higher FC in this edge → model predicts MCI.\n"
        "    Negative weight: higher FC in this edge → model predicts CN.\n"
        "    |weight| magnitude encodes discriminative importance."
    )
    print("=" * 80)


# ---------------------------------------------------------------------------
# Full explainability workflow
# ---------------------------------------------------------------------------

def run_explainability(
    X: np.ndarray,
    y: np.ndarray,
    fitted_pipeline: Pipeline,
    top_k: int = 10,
    save_weight_matrix: bool = True,
    output_path: str = "svm_weight_matrix.npy",
) -> Tuple[np.ndarray, np.ndarray, List[Tuple]]:
    """
    End-to-end explainability workflow:
      1. Extract SVM weights and back-project to original feature space.
      2. Reconstruct the 48×48 weight matrix.
      3. Identify and print the top-k most predictive FC connections.
      4. Optionally save the weight matrix to disk.

    Parameters
    ----------
    X : np.ndarray, shape (N, 1128)
        Feature matrix (used only for logging context).
    y : np.ndarray, shape (N,)
        Labels.
    fitted_pipeline : sklearn.pipeline.Pipeline
        A pipeline already fitted on the full dataset.
    top_k : int
        Number of top biomarker connections to report.
    save_weight_matrix : bool
        If True, save the 48×48 weight matrix as a .npy file.
    output_path : str
        File path for the saved weight matrix.

    Returns
    -------
    weights_1d : np.ndarray, shape (1128,)
        Flat SVM weight vector.
    weight_matrix : np.ndarray, shape (48, 48)
        Symmetric weight matrix.
    top_connections : list
        Top-k connection tuples.
    """
    logger.info("Extracting SVM feature weights …")
    weights_1d = extract_svm_weights(fitted_pipeline)

    logger.info("Reconstructing 48×48 weight matrix …")
    weight_matrix = weights_to_matrix(weights_1d)

    logger.info("Identifying top-%d discriminative connections …", top_k)
    top_connections = identify_top_connections(
        weights=weights_1d,
        atlas_labels=HARVARD_OXFORD_48_LABELS,
        top_k=top_k,
        verbose=True,
    )

    if save_weight_matrix:
        np.save(output_path, weight_matrix)
        logger.info(
            "48×48 weight matrix saved to '%s' for visualisation.",
            output_path,
        )

    return weights_1d, weight_matrix, top_connections


# ---------------------------------------------------------------------------
# Script entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from data_loader import load_dataset
    from model_pipeline import train_final_model

    parser = argparse.ArgumentParser(
        description=(
            "Train final SVM on full dataset and extract "
            "Top-10 biomarker FC connections."
        )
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
        help="PCA components (default: 20).",
    )
    parser.add_argument(
        "--svm_C", type=float, default=1.0,
        help="SVM C parameter (default: 1.0).",
    )
    parser.add_argument(
        "--top_k", type=int, default=10,
        help="Number of top connections to display (default: 10).",
    )
    parser.add_argument(
        "--save_matrix", action="store_true",
        help="Save the 48×48 weight matrix to disk.",
    )
    parser.add_argument(
        "--output", default="svm_weight_matrix.npy",
        help="Output path for weight matrix (default: svm_weight_matrix.npy).",
    )
    args = parser.parse_args()

    # 1. Load data
    X, y, subject_ids = load_dataset(
        cn_fc_dir=args.cn_dir,
        mci_fc_dir=args.mci_dir,
    )

    # 2. Train final model on all 40 subjects
    final_pipeline = train_final_model(
        X=X,
        y=y,
        reduction_method=args.method,
        lasso_alpha=args.lasso_alpha,
        pca_n_components=args.pca_components,
        svm_C=args.svm_C,
    )

    # 3. Extract weights and identify biomarkers
    weights_1d, weight_matrix, top_connections = run_explainability(
        X=X,
        y=y,
        fitted_pipeline=final_pipeline,
        top_k=args.top_k,
        save_weight_matrix=args.save_matrix,
        output_path=args.output,
    )
