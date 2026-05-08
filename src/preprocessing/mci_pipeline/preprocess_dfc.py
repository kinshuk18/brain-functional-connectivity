import os
import numpy as np
import pandas as pd
from nilearn import image, masking, signal
from nilearn.maskers import NiftiLabelsMasker
from nilearn.datasets import fetch_atlas_harvard_oxford
import nibabel as nib
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ─── PATHS ───────────────────────────────────────────────────────────────────
FUNC_DIR  = os.path.expanduser("~/brain_fc_project/nifti/MCI/functional")
ANAT_DIR  = os.path.expanduser("~/brain_fc_project/nifti/MCI/anatomical")
DFC_DIR   = os.path.expanduser("~/brain_fc_project/dfc_matrices/MCI")
FC_DIR    = os.path.expanduser("~/brain_fc_project/fc_matrices/MCI")
PREP_DIR  = os.path.expanduser("~/brain_fc_project/preprocessed/MCI")
os.makedirs(DFC_DIR,  exist_ok=True)
os.makedirs(FC_DIR,   exist_ok=True)
os.makedirs(PREP_DIR, exist_ok=True)

# ─── PARAMETERS ──────────────────────────────────────────────────────────────
TR            = 3.0       # seconds (ADNI MB rsFMRI typical TR)
SMOOTHING_FWHM = 6        # mm
HIGH_PASS     = 0.01      # Hz
LOW_PASS      = 0.08      # Hz
WINDOW_SIZE   = 30        # TRs per sliding window (~90 sec)
STEP_SIZE     = 1         # TR step

# ─── LOAD ATLAS ──────────────────────────────────────────────────────────────
print("Loading Harvard-Oxford atlas (48 ROIs)...")
atlas = fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
atlas_img  = atlas.maps
atlas_labels = atlas.labels
print(f"Atlas loaded: {len(atlas_labels)} ROIs")

# ─── GET ALL SUBJECTS ────────────────────────────────────────────────────────
subjects = sorted(os.listdir(FUNC_DIR))
print(f"\nFound {len(subjects)} subjects: {subjects}\n")

# ─── MAIN LOOP ───────────────────────────────────────────────────────────────
success_list = []
failed_list  = []

for subj in tqdm(subjects, desc="Processing subjects"):

    print(f"\n{'='*60}")
    print(f"Subject: {subj}")
    print(f"{'='*60}")

    try:
        # ── Find functional file ──────────────────────────────────────
        func_subj_dir = os.path.join(FUNC_DIR, subj)
        func_files = [f for f in os.listdir(func_subj_dir) if f.endswith('.nii.gz')]
        if not func_files:
            raise FileNotFoundError(f"No functional file found for {subj}")
        func_path = os.path.join(func_subj_dir, func_files[0])
        print(f"  Functional: {func_files[0]}")

        # ── Find anatomical file ──────────────────────────────────────
        anat_subj_dir = os.path.join(ANAT_DIR, subj)
        anat_files = [f for f in os.listdir(anat_subj_dir) if f.endswith('.nii.gz')]
        if not anat_files:
            raise FileNotFoundError(f"No anatomical file found for {subj}")
        anat_path = os.path.join(anat_subj_dir, anat_files[0])
        print(f"  Anatomical: {anat_files[0]}")

        # ── STEP 1: Smoothing (6mm FWHM) ─────────────────────────────
        print("  [1/6] Spatial smoothing (6mm FWHM)...")
        func_img     = image.load_img(func_path)
        smoothed_img = image.smooth_img(func_img, fwhm=SMOOTHING_FWHM)

        # ── STEP 2: Brain mask ────────────────────────────────────────
        print("  [2/6] Computing brain mask...")
        brain_mask = masking.compute_epi_mask(smoothed_img)

        # ── STEP 3: Extract timeseries with masker ────────────────────
        print("  [3/6] Atlas parcellation + signal extraction...")
        masker = NiftiLabelsMasker(
            labels_img   = atlas_img,
            standardize  = True,
            detrend      = True,
            high_pass    = HIGH_PASS,
            low_pass     = LOW_PASS,
            t_r          = TR,
            smoothing_fwhm = None,   # already smoothed
            memory       = 'nilearn_cache',
            verbose      = 0
        )
        # This does: parcellation + nuisance regression + bandpass in one step
        timeseries = masker.fit_transform(smoothed_img)
        # timeseries shape: (n_timepoints, 48)
        n_tp, n_rois = timeseries.shape
        print(f"  Timeseries shape: {timeseries.shape} (timepoints x ROIs)")

        # ── STEP 4: Save preprocessed timeseries ─────────────────────
        print("  [4/6] Saving timeseries...")
        ts_path = os.path.join(PREP_DIR, f"{subj}_timeseries.npy")
        np.save(ts_path, timeseries)

        # ── STEP 5: Static FC matrix (48x48) ─────────────────────────
        print("  [5/6] Computing static FC matrix (48x48)...")
        fc_matrix = np.corrcoef(timeseries.T)   # shape: (48, 48)
        fc_path = os.path.join(FC_DIR, f"{subj}_FC.npy")
        np.save(fc_path, fc_matrix)
        print(f"  Static FC matrix saved: {fc_matrix.shape}")

        # ── STEP 6: Dynamic FC matrices (sliding window) ──────────────
        print(f"  [6/6] Computing dFC matrices (window={WINDOW_SIZE}TR, step={STEP_SIZE}TR)...")
        n_windows = (n_tp - WINDOW_SIZE) // STEP_SIZE + 1
        dfc_matrices = []

        for w in range(n_windows):
            start = w * STEP_SIZE
            end   = start + WINDOW_SIZE
            window_ts  = timeseries[start:end, :]     # (30, 48)
            window_fc  = np.corrcoef(window_ts.T)     # (48, 48)
            dfc_matrices.append(window_fc)

        dfc_array = np.array(dfc_matrices)  # shape: (n_windows, 48, 48)
        dfc_path  = os.path.join(DFC_DIR, f"{subj}_dFC.npy")
        np.save(dfc_path, dfc_array)
        print(f"  dFC saved: {dfc_array.shape} (windows x ROIs x ROIs)")
        print(f"  Upper triangle features per window: {48*47//2} = 1128 features")

        success_list.append(subj)
        print(f"  ✓ {subj} DONE")

    except Exception as e:
        print(f"  ✗ FAILED: {subj} — {e}")
        failed_list.append((subj, str(e)))

# ─── SUMMARY ─────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"PREPROCESSING COMPLETE")
print(f"{'='*60}")
print(f"✓ Success : {len(success_list)} subjects")
print(f"✗ Failed  : {len(failed_list)} subjects")
if failed_list:
    for s, e in failed_list:
        print(f"   - {s}: {e}")

print(f"\nOutput files:")
print(f"  Timeseries : {PREP_DIR}")
print(f"  FC matrices: {FC_DIR}")
print(f"  dFC matrices: {DFC_DIR}")

# ─── SAVE SUBJECT LIST ────────────────────────────────────────────────────────
df = pd.DataFrame({
    'subject_id': success_list,
    'label': 'MCI'
})
df.to_csv(os.path.expanduser("~/brain_fc_project/results/subject_list.csv"), index=False)
print(f"\n  Subject list saved to results/subject_list.csv")
print("Done!")
