import os
import glob
import subprocess
import numpy as np
import pandas as pd
from nilearn import image, masking
from nilearn.maskers import NiftiLabelsMasker
from nilearn.datasets import fetch_atlas_harvard_oxford
import nibabel as nib
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ── FSL setup ─────────────────────────────────────────────────────────────────
os.environ['FSLDIR']        = '/home/cse/fsl'
os.environ['PATH']          = '/home/cse/fsl/bin:' + os.environ['PATH']
os.environ['FSLOUTPUTTYPE'] = 'NIFTI_GZ'

# ── PATHS ─────────────────────────────────────────────────────────────────────
FUNC_DIR  = os.path.expanduser("~/brain_fc_project/nifti/MCI/functional")
ANAT_DIR  = os.path.expanduser("~/brain_fc_project/nifti/MCI/anatomical")
PREP_DIR  = os.path.expanduser("~/brain_fc_project/preprocessed/MCI")
FC_DIR    = os.path.expanduser("~/brain_fc_project/fc_matrices/MCI")
DFC_DIR   = os.path.expanduser("~/brain_fc_project/dfc_matrices/MCI")
FSL_DIR   = os.path.expanduser("~/brain_fc_project/fsl_processing/MCI")
MNI_BRAIN = '/home/cse/fsl/data/standard/MNI152_T1_2mm_brain.nii.gz'

for d in [PREP_DIR, FC_DIR, DFC_DIR, FSL_DIR]:
    os.makedirs(d, exist_ok=True)

# ── PARAMETERS ────────────────────────────────────────────────────────────────
TR             = 3.0
SMOOTHING_FWHM = 6
HIGH_PASS      = 0.01
LOW_PASS       = 0.08
WINDOW_SIZE    = 30
STEP_SIZE      = 1
TARGET_ROIS    = 48

# ── ATLAS ─────────────────────────────────────────────────────────────────────
print("Loading Harvard-Oxford atlas...")
atlas        = fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
atlas_img    = atlas.maps
atlas_labels = atlas.labels
print(f"Atlas: {len(atlas_labels)} ROIs\n")

def run_cmd(cmd, desc=""):
    """Run FSL command, print output if error"""
    print(f"    [{desc}]")
    result = subprocess.run(
        cmd, shell=True,
        capture_output=True, text=True,
        executable='/bin/bash'
    )
    if result.returncode != 0:
        print(f"    !! ERROR: {result.stderr[:300]}")
    return result.returncode

def find_nifti(folder):
    """Find first .nii.gz file in folder, handles special characters"""
    files = glob.glob(os.path.join(folder, "*.nii.gz"))
    return files[0] if files else None

# ── MAIN LOOP ─────────────────────────────────────────────────────────────────
subjects     = sorted(os.listdir(FUNC_DIR))
success_list = []
failed_list  = []

print(f"Found {len(subjects)} subjects\n")

for subj in tqdm(subjects, desc="Processing"):
    print(f"\n{'='*60}")
    print(f"SUBJECT: {subj}")
    print(f"{'='*60}")

    try:
        # ── Find input files ──────────────────────────────────────────
        func_in = find_nifti(os.path.join(FUNC_DIR, subj))
        anat_in = find_nifti(os.path.join(ANAT_DIR, subj))

        if not func_in or not anat_in:
            raise FileNotFoundError(f"Missing input files for {subj}")

        print(f"  Functional : {os.path.basename(func_in)}")
        print(f"  Anatomical : {os.path.basename(anat_in)}")

        sdir = os.path.join(FSL_DIR, subj)
        os.makedirs(sdir, exist_ok=True)

        # Use quoted paths to handle brackets/spaces
        func_q = f'"{func_in}"'
        anat_q = f'"{anat_in}"'

        # ── STEP 01: Brain Extraction (BET) ──────────────────────────
        print("\n  [01/11] Brain extraction (BET)...")
        anat_brain = os.path.join(sdir, "anat_brain")
        run_cmd(
            f'bet {anat_q} {anat_brain} -f 0.3 -g 0 -m',
            "BET skull stripping"
        )

        # ── STEP 02: Tissue Segmentation (FAST) ──────────────────────
        print("  [02/11] Tissue segmentation (FAST)...")
        fast_out = os.path.join(sdir, "anat_fast")
        run_cmd(
            f'fast -t 1 -n 3 -o {fast_out} {anat_brain}.nii.gz',
            "FAST GM/WM/CSF"
        )

        # ── STEP 03: MNI Registration (FLIRT + FNIRT) ─────────────────
        print("  [03/11] MNI registration (FLIRT → FNIRT)...")
        anat2mni_mat  = os.path.join(sdir, "anat2mni.mat")
        anat2mni_warp = os.path.join(sdir, "anat2mni_warp")
        anat_mni      = os.path.join(sdir, "anat_mni.nii.gz")

        run_cmd(
            f'flirt -in {anat_brain}.nii.gz -ref {MNI_BRAIN} '
            f'-omat {anat2mni_mat} -out {anat_mni} -dof 12',
            "FLIRT linear T1→MNI"
        )
        run_cmd(
            f'fnirt --in={anat_q} --aff={anat2mni_mat} '
            f'--cout={anat2mni_warp} --ref={MNI_BRAIN} '
            f'--subsamp=8,4,2,2',
            "FNIRT nonlinear warp"
        )

        # ── STEP 04: Motion Correction (MCFLIRT) ──────────────────────
        print("  [04/11] Motion correction (MCFLIRT)...")
        func_mc = os.path.join(sdir, "func_mc")
        run_cmd(
            f'mcflirt -in {func_q} -out {func_mc} -plots -report',
            "MCFLIRT"
        )
        func_mc_gz = func_mc + ".nii.gz"

        if not os.path.exists(func_mc_gz):
            raise FileNotFoundError(f"MCFLIRT failed — func_mc.nii.gz not created")

        # ── STEP 05: Co-registration func → T1w (FLIRT) ───────────────
        print("  [05/11] Co-registration func→T1w...")
        func_mean     = os.path.join(sdir, "func_mean.nii.gz")
        func2anat_mat = os.path.join(sdir, "func2anat.mat")

        run_cmd(
            f'fslmaths {func_mc_gz} -Tmean {func_mean}',
            "Extract mean functional"
        )
        run_cmd(
            f'flirt -in {func_mean} -ref {anat_brain}.nii.gz '
            f'-omat {func2anat_mat} -dof 6',
            "FLIRT func→anat"
        )

        # ── STEP 06: MNI Normalization of functional ───────────────────
        print("  [06/11] MNI normalization (applywarp)...")
        func2mni_mat = os.path.join(sdir, "func2mni.mat")
        func_mni     = os.path.join(sdir, "func_mni.nii.gz")

        run_cmd(
            f'convert_xfm -omat {func2mni_mat} '
            f'-concat {anat2mni_mat} {func2anat_mat}',
            "Combine transforms"
        )
        run_cmd(
            f'applywarp --in={func_mc_gz} --ref={MNI_BRAIN} '
            f'--out={func_mni} --premat={func2mni_mat} '
            f'--warp={anat2mni_warp} --interp=spline',
            "applywarp func→MNI"
        )

        if not os.path.exists(func_mni):
            raise FileNotFoundError("applywarp failed — func_mni.nii.gz not created")

        # ── STEPS 07-10: Nilearn cleaning + parcellation ───────────────
        print("  [07/11] Nuisance regression...")
        print("  [08/11] Spatial smoothing 6mm...")
        print("  [09/11] Bandpass 0.01-0.08 Hz...")
        print("  [10/11] Atlas parcellation 48 ROIs...")

        # Load motion parameters as confounds
        motion_file = func_mc + ".par"
        confounds   = None
        if os.path.exists(motion_file):
            confounds = np.loadtxt(motion_file)
            print(f"    Motion confounds: {confounds.shape}")

        # Smooth MNI functional
        func_img     = image.load_img(func_mni)
        smoothed_img = image.smooth_img(func_img, fwhm=SMOOTHING_FWHM)

        # Extract + clean timeseries
        masker = NiftiLabelsMasker(
            labels_img     = atlas_img,
            standardize    = True,
            detrend        = True,
            high_pass      = HIGH_PASS,
            low_pass       = LOW_PASS,
            t_r            = TR,
            smoothing_fwhm = None,
            memory         = 'nilearn_cache',
            verbose        = 0
        )

        timeseries = masker.fit_transform(
            smoothed_img,
            confounds=confounds
        )
        n_tp, n_rois = timeseries.shape
        print(f"    Timeseries: {timeseries.shape}")

        # Pad if needed
        if n_rois < TARGET_ROIS:
            ts_padded = np.zeros((n_tp, TARGET_ROIS))
            ts_padded[:, :n_rois] = timeseries
            timeseries = ts_padded
            print(f"    Padded: {n_rois}→{TARGET_ROIS} ROIs")

        np.save(os.path.join(PREP_DIR, f"{subj}_timeseries.npy"), timeseries)

        # ── STEP 11: Static FC matrix ──────────────────────────────────
        print("  [11/11] Static FC matrix (48x48)...")
        fc_matrix = np.corrcoef(timeseries.T)
        np.save(os.path.join(FC_DIR, f"{subj}_FC.npy"), fc_matrix)
        print(f"    FC: {fc_matrix.shape}")

        # ── BONUS: dFC sliding window ──────────────────────────────────
        print("  [+dFC] Dynamic FC sliding window...")
        n_windows    = (n_tp - WINDOW_SIZE) // STEP_SIZE + 1
        dfc_matrices = []
        for w in range(n_windows):
            start = w * STEP_SIZE
            end   = start + WINDOW_SIZE
            dfc_matrices.append(np.corrcoef(timeseries[start:end].T))

        dfc_array = np.array(dfc_matrices)
        np.save(os.path.join(DFC_DIR, f"{subj}_dFC.npy"), dfc_array)
        print(f"    dFC: {dfc_array.shape}")

        success_list.append(subj)
        print(f"\n  ✓ {subj} COMPLETE")

    except Exception as e:
        print(f"\n  ✗ FAILED: {subj} — {e}")
        failed_list.append((subj, str(e)))

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("FULL PREPROCESSING COMPLETE")
print(f"{'='*60}")
print(f"✓ Success : {len(success_list)}/{len(subjects)} subjects")
print(f"✗ Failed  : {len(failed_list)} subjects")
if failed_list:
    for s, e in failed_list:
        print(f"   - {s}: {e}")

pd.DataFrame({'subject_id': success_list, 'label': 'MCI'}).to_csv(
    os.path.expanduser("~/brain_fc_project/results/subject_list_full.csv"),
    index=False
)
print("\nAll outputs saved. Done!")
