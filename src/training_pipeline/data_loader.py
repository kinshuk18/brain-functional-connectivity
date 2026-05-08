"""
data_loader.py
==============
Data ingestion and feature extraction module for the CN vs. MCI
resting-state fMRI classification pipeline.

Mathematical rationale for upper-triangle extraction
-----------------------------------------------------
A functional connectivity (FC) matrix F ∈ ℝ^(n×n) is symmetric by
construction (Pearson correlation: r_ij = r_ji) and has a trivial
diagonal (r_ii = 1.0 — a region is perfectly correlated with itself).
Therefore, *all* unique pairwise connectivity values live in the strict
upper triangle (k=1).  For n=48 ROIs this yields:

    n(n-1)/2 = 48*47/2 = 1,128 features

Extracting only the upper triangle:
  1. Eliminates perfect feature redundancy (lower-triangle is a mirror).
  2. Removes the uninformative diagonal.
  3. Reduces dimensionality by ~50 %, improving the signal-to-noise ratio
     in the subsequent SVM fit.
"""

import glob
import logging
from pathlib import Path
from typing import Tuple, List, Dict

import numpy as np

# ---------------------------------------------------------------------------
# Module-level configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

# Expected matrix dimensionality and feature count
EXPECTED_N_ROIS: int = 48
EXPECTED_N_FEATURES: int = EXPECTED_N_ROIS * (EXPECTED_N_ROIS - 1) // 2  # 1 128


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_matrix(matrix: np.ndarray, filepath: str) -> None:
    """
    Raise ValueError if the loaded matrix does not conform to the
    expected shape (EXPECTED_N_ROIS × EXPECTED_N_ROIS).

    Parameters
    ----------
    matrix : np.ndarray
        Loaded NumPy array.
    filepath : str
        Path used only for error messages.

    Raises
    ------
    ValueError
        If shape is wrong.
    """
    if matrix.ndim != 2:
        raise ValueError(
            f"Expected a 2-D matrix, got {matrix.ndim}-D array "
            f"from '{filepath}'."
        )
    if matrix.shape != (EXPECTED_N_ROIS, EXPECTED_N_ROIS):
        raise ValueError(
            f"Expected shape ({EXPECTED_N_ROIS}, {EXPECTED_N_ROIS}), "
            f"got {matrix.shape} from '{filepath}'."
        )


def _extract_upper_triangle(matrix: np.ndarray) -> np.ndarray:
    """
    Return the strict upper-triangle elements of a square matrix as a
    1-D feature vector (k=1 excludes the diagonal).

    For a 48×48 matrix this produces exactly 1,128 values.

    Parameters
    ----------
    matrix : np.ndarray
        Square symmetric FC matrix of shape (n, n).

    Returns
    -------
    np.ndarray
        1-D array of shape (n*(n-1)//2,).
    """
    row_idx, col_idx = np.triu_indices(n=matrix.shape[0], k=1)
    return matrix[row_idx, col_idx]


# ---------------------------------------------------------------------------
# Per-group loaders
# ---------------------------------------------------------------------------

def load_cn_subjects(cn_fc_dir: str) -> Tuple[List[np.ndarray], List[str]]:
    """
    Load all CN functional-connectivity matrices from the given directory.

    Expected file naming convention: ``sub01_fc_matrix.npy`` …
    ``sub20_fc_matrix.npy`` (zero-padded two-digit index).

    Parameters
    ----------
    cn_fc_dir : str
        Absolute or relative path to the directory that contains CN
        FC matrices, e.g. ``/data/CN/results/fc/``.

    Returns
    -------
    features : list of np.ndarray
        Each element is a 1-D feature vector of length 1,128.
    subject_ids : list of str
        Corresponding subject identifiers (filename stem).

    Raises
    ------
    FileNotFoundError
        If ``cn_fc_dir`` does not exist.
    RuntimeError
        If no valid ``.npy`` files are found.
    """
    cn_path = Path(cn_fc_dir)
    if not cn_path.is_dir():
        raise FileNotFoundError(
            f"CN FC directory not found: '{cn_fc_dir}'. "
            "Please verify the path."
        )

    # Glob for the expected naming pattern; fall back to all .npy files.
    pattern = str(cn_path / "sub*_fc_matrix.npy")
    files = sorted(glob.glob(pattern))

    if not files:
        # Fallback: accept any .npy in the directory (user may have
        # slightly different naming).
        files = sorted(cn_path.glob("*.npy"))
        if not files:
            raise RuntimeError(
                f"No .npy files found in CN directory '{cn_fc_dir}'. "
                "Expected pattern: sub01_fc_matrix.npy … sub20_fc_matrix.npy"
            )
        logger.warning(
            "No files matched 'sub*_fc_matrix.npy'. "
            "Falling back to all *.npy in '%s'.",
            cn_fc_dir,
        )

    features: List[np.ndarray] = []
    subject_ids: List[str] = []
    skipped: List[str] = []

    for fp in files:
        try:
            matrix = np.load(fp)
            _validate_matrix(matrix, fp)
            features.append(_extract_upper_triangle(matrix))
            subject_ids.append(Path(fp).stem)
        except (ValueError, Exception) as exc:
            logger.warning("Skipping '%s': %s", fp, exc)
            skipped.append(fp)

    if skipped:
        logger.warning(
            "%d CN file(s) were skipped due to errors.", len(skipped)
        )
    if not features:
        raise RuntimeError(
            "All CN files failed validation. Check the directory contents."
        )

    logger.info("Loaded %d CN subjects from '%s'.", len(features), cn_fc_dir)
    return features, subject_ids


def load_mci_subjects(mci_fc_dir: str) -> Tuple[List[np.ndarray], List[str]]:
    """
    Load all MCI functional-connectivity matrices from the given directory.

    Expected file naming convention: ADNI IDs such as
    ``006_S_10504_FC.npy``.

    Parameters
    ----------
    mci_fc_dir : str
        Absolute or relative path to the directory containing MCI FC
        matrices, e.g. ``/data/MCI/fc_matrices/MCI/``.

    Returns
    -------
    features : list of np.ndarray
        Each element is a 1-D feature vector of length 1,128.
    subject_ids : list of str
        Corresponding subject identifiers (filename stem).

    Raises
    ------
    FileNotFoundError
        If ``mci_fc_dir`` does not exist.
    RuntimeError
        If no valid ``.npy`` files are found.
    """
    mci_path = Path(mci_fc_dir)
    if not mci_path.is_dir():
        raise FileNotFoundError(
            f"MCI FC directory not found: '{mci_fc_dir}'. "
            "Please verify the path."
        )

    # ADNI naming: e.g. 006_S_10504_FC.npy
    pattern = str(mci_path / "*_FC.npy")
    files = sorted(glob.glob(pattern))

    if not files:
        files = sorted(mci_path.glob("*.npy"))
        if not files:
            raise RuntimeError(
                f"No .npy files found in MCI directory '{mci_fc_dir}'. "
                "Expected ADNI pattern: <SITE>_S_<ID>_FC.npy"
            )
        logger.warning(
            "No files matched '*_FC.npy'. "
            "Falling back to all *.npy in '%s'.",
            mci_fc_dir,
        )

    features: List[np.ndarray] = []
    subject_ids: List[str] = []
    skipped: List[str] = []

    for fp in files:
        try:
            matrix = np.load(fp)
            _validate_matrix(matrix, fp)
            features.append(_extract_upper_triangle(matrix))
            subject_ids.append(Path(fp).stem)
        except (ValueError, Exception) as exc:
            logger.warning("Skipping '%s': %s", fp, exc)
            skipped.append(fp)

    if skipped:
        logger.warning(
            "%d MCI file(s) were skipped due to errors.", len(skipped)
        )
    if not features:
        raise RuntimeError(
            "All MCI files failed validation. Check the directory contents."
        )

    logger.info("Loaded %d MCI subjects from '%s'.", len(features), mci_fc_dir)
    return features, subject_ids


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_dataset(
    cn_fc_dir: str,
    mci_fc_dir: str,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load and assemble the full CN + MCI dataset.

    This is the main entry-point for downstream scripts.

    Parameters
    ----------
    cn_fc_dir : str
        Path to CN FC matrices directory.
        Example: ``/home/user/CN_data/results/fc``
    mci_fc_dir : str
        Path to MCI FC matrices directory.
        Example: ``/home/user/MCI_data/fc_matrices/MCI``
    verbose : bool, optional
        Print a summary table to stdout. Default True.

    Returns
    -------
    X : np.ndarray, shape (N_subjects, 1128)
        Feature matrix.  CN subjects occupy the first rows, MCI the rest.
    y : np.ndarray, shape (N_subjects,)
        Binary class labels: 0 = CN, 1 = MCI.
    subject_ids : list of str
        Subject identifiers aligned with rows of X and y.

    Raises
    ------
    FileNotFoundError
        If either directory does not exist.
    RuntimeError
        If loading produces zero valid samples for either group.
    ValueError
        If the assembled feature matrix does not have the expected shape.
    """
    # --- Load per-group -------------------------------------------------- #
    cn_features, cn_ids = load_cn_subjects(cn_fc_dir)
    mci_features, mci_ids = load_mci_subjects(mci_fc_dir)

    # --- Assemble --------------------------------------------------------- #
    X_cn = np.vstack(cn_features)    # shape (n_cn, 1128)
    X_mci = np.vstack(mci_features)  # shape (n_mci, 1128)

    X = np.vstack([X_cn, X_mci])     # shape (N, 1128)
    y = np.concatenate([
        np.zeros(len(cn_features), dtype=int),   # CN  → 0
        np.ones(len(mci_features), dtype=int),   # MCI → 1
    ])
    subject_ids = cn_ids + mci_ids

    # --- Sanity checks ---------------------------------------------------- #
    assert X.shape[0] == y.shape[0] == len(subject_ids), (
        "Mismatch between number of feature rows and label count."
    )
    if X.shape[1] != EXPECTED_N_FEATURES:
        raise ValueError(
            f"Feature count mismatch: expected {EXPECTED_N_FEATURES}, "
            f"got {X.shape[1]}. Verify that all matrices are "
            f"{EXPECTED_N_ROIS}×{EXPECTED_N_ROIS}."
        )

    # --- Verbose summary -------------------------------------------------- #
    if verbose:
        print("=" * 60)
        print("  Dataset Summary")
        print("=" * 60)
        print(f"  CN  subjects : {X_cn.shape[0]:>4d}  (label = 0)")
        print(f"  MCI subjects : {X_mci.shape[0]:>4d}  (label = 1)")
        print(f"  Total        : {X.shape[0]:>4d}")
        print(f"  Features/sub : {X.shape[1]:>4d}  "
              f"[48×48 upper-triangle, k=1]")
        print(f"  X shape      : {X.shape}")
        print(f"  y shape      : {y.shape}")
        print("=" * 60)

    return X, y, subject_ids


# ---------------------------------------------------------------------------
# Convenience: feature-index ↔ ROI-pair mapping
# ---------------------------------------------------------------------------

def get_feature_to_roi_map(n_rois: int = EXPECTED_N_ROIS) -> Dict[int, Tuple[int, int]]:
    """
    Build a lookup dictionary that maps each flat feature index to the
    corresponding (row, col) pair in the original square FC matrix.

    Useful for explainability: given feature index i, recover which
    pair of brain regions it represents.

    Parameters
    ----------
    n_rois : int
        Number of ROIs (default 48).

    Returns
    -------
    dict mapping int → (int, int)
        ``{0: (0, 1), 1: (0, 2), ..., 1127: (46, 47)}``
    """
    rows, cols = np.triu_indices(n=n_rois, k=1)
    return {idx: (int(rows[idx]), int(cols[idx])) for idx in range(len(rows))}


# ---------------------------------------------------------------------------
# Script entry-point (quick smoke-test)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Load FC matrices and extract upper-triangle features."
    )
    parser.add_argument(
        "--cn_dir",
        required=True,
        help="Path to CN fc/ directory, e.g. /data/CN/results/fc",
    )
    parser.add_argument(
        "--mci_dir",
        required=True,
        help="Path to MCI fc_matrices/MCI/ directory",
    )
    args = parser.parse_args()

    X, y, ids = load_dataset(cn_fc_dir=args.cn_dir, mci_fc_dir=args.mci_dir)
    print(f"\nX dtype : {X.dtype}")
    print(f"y unique values: {np.unique(y, return_counts=True)}")
    print(f"First subject ID : {ids[0]}")
    print(f"Last  subject ID : {ids[-1]}")
