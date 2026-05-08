import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import nibabel as nib
from nilearn import plotting, image
import warnings
warnings.filterwarnings('ignore')

# ── PATHS ─────────────────────────────────────────────────────────────────────
PROOF_SUBJ   = "006_S_10504"
FSL_DIR      = os.path.expanduser(f"~/brain_fc_project/fsl_processing/MCI/{PROOF_SUBJ}")
FC_DIR       = os.path.expanduser("~/brain_fc_project/fc_matrices/MCI")
DFC_DIR      = os.path.expanduser("~/brain_fc_project/dfc_matrices/MCI")
PREP_DIR     = os.path.expanduser("~/brain_fc_project/preprocessed/MCI")
PROOF_DIR    = os.path.expanduser("~/brain_fc_project/results/proofs")
FUNC_DIR     = os.path.expanduser(f"~/brain_fc_project/nifti/MCI/functional/{PROOF_SUBJ}")
ANAT_DIR     = os.path.expanduser(f"~/brain_fc_project/nifti/MCI/anatomical/{PROOF_SUBJ}")
MNI_BRAIN    = '/home/cse/fsl/data/standard/MNI152_T1_2mm_brain.nii.gz'

import glob
func_orig = glob.glob(os.path.join(FUNC_DIR, "*.nii.gz"))[0]
anat_orig = glob.glob(os.path.join(ANAT_DIR, "*.nii.gz"))[0]

print(f"Generating proofs for subject: {PROOF_SUBJ}")
print("="*60)

# ══════════════════════════════════════════════════════════════
# PROOF 1 — Brain Extraction (BET)
# Before (original T1) vs After (brain only) vs Mask
# ══════════════════════════════════════════════════════════════
print("\n[1/7] Brain extraction proof...")
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.patch.set_facecolor('#0d1117')
fig.suptitle(f'Step 01 — Brain Extraction (BET)\nSubject: {PROOF_SUBJ}',
             color='white', fontsize=14, fontweight='bold', y=1.01)

anat_img  = nib.load(anat_orig)
brain_img = nib.load(os.path.join(FSL_DIR, "anat_brain.nii.gz"))
mask_img  = nib.load(os.path.join(FSL_DIR, "anat_brain_mask.nii.gz"))

anat_data  = anat_img.get_fdata()
brain_data = brain_img.get_fdata()
mask_data  = mask_img.get_fdata()

# Mid slices
sx, sy, sz = [d//2 for d in anat_data.shape]

titles = ['Original T1 (Axial)', 'Brain Extracted (Axial)', 'Brain Mask (Axial)',
          'Original T1 (Sagittal)', 'Brain Extracted (Sagittal)', 'Brain Mask (Sagittal)']
slices = [
    anat_data[:,:,sz],  brain_data[:,:,sz],  mask_data[:,:,sz],
    anat_data[sx,:,:],  brain_data[sx,:,:],  mask_data[sx,:,:]
]
cmaps = ['gray','gray','hot','gray','gray','hot']

for ax, title, sl, cmap in zip(axes.flat, titles, slices, cmaps):
    ax.imshow(np.rot90(sl), cmap=cmap, aspect='auto')
    ax.set_title(title, color='white', fontsize=9)
    ax.axis('off')
    ax.set_facecolor('#0d1117')

plt.tight_layout()
out = os.path.join(PROOF_DIR, "brain_extraction", "01_brain_extraction.png")
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"  ✓ Saved: {out}")

# ══════════════════════════════════════════════════════════════
# PROOF 2 — Tissue Segmentation (FAST)
# GM / WM / CSF probability maps
# ══════════════════════════════════════════════════════════════
print("[2/7] Tissue segmentation proof...")
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.patch.set_facecolor('#0d1117')
fig.suptitle(f'Step 02 — Tissue Segmentation (FAST)\nSubject: {PROOF_SUBJ}',
             color='white', fontsize=14, fontweight='bold')

csf_data = nib.load(os.path.join(FSL_DIR, "anat_fast_pve_0.nii.gz")).get_fdata()
gm_data  = nib.load(os.path.join(FSL_DIR, "anat_fast_pve_1.nii.gz")).get_fdata()
wm_data  = nib.load(os.path.join(FSL_DIR, "anat_fast_pve_2.nii.gz")).get_fdata()

tissues  = [csf_data, gm_data, wm_data, csf_data, gm_data, wm_data]
t_titles = ['CSF (Axial)','Gray Matter (Axial)','White Matter (Axial)',
            'CSF (Sagittal)','Gray Matter (Sagittal)','White Matter (Sagittal)']
t_cmaps  = ['Blues','Reds','Greens','Blues','Reds','Greens']
t_slices = [d[:,:,sz] for d in [csf_data,gm_data,wm_data]] + \
           [d[sx,:,:] for d in [csf_data,gm_data,wm_data]]

for ax, title, sl, cmap in zip(axes.flat, t_titles, t_slices, t_cmaps):
    ax.imshow(np.rot90(sl), cmap=cmap, aspect='auto')
    ax.set_title(title, color='white', fontsize=9)
    ax.axis('off')
    ax.set_facecolor('#0d1117')

plt.tight_layout()
out = os.path.join(PROOF_DIR, "tissue_segmentation", "02_tissue_segmentation.png")
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"  ✓ Saved: {out}")

# ══════════════════════════════════════════════════════════════
# PROOF 3 — MNI Registration
# T1 brain vs MNI template vs registered T1
# ══════════════════════════════════════════════════════════════
print("[3/7] MNI registration proof...")
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.patch.set_facecolor('#0d1117')
fig.suptitle(f'Step 03 — MNI Registration (FLIRT+FNIRT)\nSubject: {PROOF_SUBJ}',
             color='white', fontsize=14, fontweight='bold')

mni_data  = nib.load(MNI_BRAIN).get_fdata()
anat_mni  = nib.load(os.path.join(FSL_DIR, "anat_mni.nii.gz")).get_fdata()
mx = mni_data.shape[0]//2
mz = mni_data.shape[2]//2

reg_titles = ['T1 Brain (Axial)','MNI Template (Axial)','T1→MNI Registered (Axial)',
              'T1 Brain (Sagittal)','MNI Template (Sagittal)','T1→MNI Registered (Sagittal)']
reg_slices = [
    brain_data[:,:,sz], mni_data[:,:,mz], anat_mni[:,:,mz],
    brain_data[sx,:,:], mni_data[mx,:,:], anat_mni[mx,:,:]
]

for ax, title, sl in zip(axes.flat, reg_titles, reg_slices):
    ax.imshow(np.rot90(sl), cmap='gray', aspect='auto')
    ax.set_title(title, color='white', fontsize=9)
    ax.axis('off')
    ax.set_facecolor('#0d1117')

plt.tight_layout()
out = os.path.join(PROOF_DIR, "mni_registration", "03_mni_registration.png")
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"  ✓ Saved: {out}")

# ══════════════════════════════════════════════════════════════
# PROOF 4 — Motion Correction (MCFLIRT)
# 6 motion parameters over time
# ══════════════════════════════════════════════════════════════
print("[4/7] Motion correction proof...")
motion = np.loadtxt(os.path.join(FSL_DIR, "func_mc.par"))
fig, axes = plt.subplots(2, 1, figsize=(14, 8))
fig.patch.set_facecolor('#0d1117')
fig.suptitle(f'Step 04 — Motion Correction (MCFLIRT)\nSubject: {PROOF_SUBJ}',
             color='white', fontsize=14, fontweight='bold')

trs = np.arange(motion.shape[0])
colors_r = ['#ff6b6b','#ffd93d','#6bcb77']
colors_t = ['#4d96ff','#ff6bd6','#00d2ff']
labels_r = ['Rot X (rad)','Rot Y (rad)','Rot Z (rad)']
labels_t = ['Trans X (mm)','Trans Y (mm)','Trans Z (mm)']

ax = axes[0]
ax.set_facecolor('#161b22')
for i, (c, l) in enumerate(zip(colors_r, labels_r)):
    ax.plot(trs, motion[:,i], color=c, linewidth=1.2, label=l)
ax.set_title('Rotations', color='white', fontsize=11)
ax.set_ylabel('Radians', color='white')
ax.tick_params(colors='white')
ax.legend(facecolor='#161b22', labelcolor='white', fontsize=8)
ax.spines[['top','right']].set_visible(False)
for sp in ax.spines.values(): sp.set_color('#444')
ax.axhline(0, color='#444', linewidth=0.5)

ax = axes[1]
ax.set_facecolor('#161b22')
for i, (c, l) in enumerate(zip(colors_t, labels_t)):
    ax.plot(trs, motion[:,3+i], color=c, linewidth=1.2, label=l)
ax.set_title('Translations', color='white', fontsize=11)
ax.set_xlabel('Timepoints (TRs)', color='white')
ax.set_ylabel('Millimeters', color='white')
ax.tick_params(colors='white')
ax.legend(facecolor='#161b22', labelcolor='white', fontsize=8)
ax.spines[['top','right']].set_visible(False)
for sp in ax.spines.values(): sp.set_color('#444')
ax.axhline(0, color='#444', linewidth=0.5)

plt.tight_layout()
out = os.path.join(PROOF_DIR, "motion_correction", "04_motion_correction.png")
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"  ✓ Saved: {out}")

# ══════════════════════════════════════════════════════════════
# PROOF 5 — Timeseries (after full cleaning)
# ROI timeseries after bandpass + nuisance regression
# ══════════════════════════════════════════════════════════════
print("[5/7] Timeseries proof...")
ts = np.load(os.path.join(PREP_DIR, f"{PROOF_SUBJ}_timeseries.npy"))

fig, axes = plt.subplots(3, 1, figsize=(14, 10))
fig.patch.set_facecolor('#0d1117')
fig.suptitle(f'Steps 07-10 — Cleaned Timeseries (Bandpass + Nuisance Regression)\nSubject: {PROOF_SUBJ}',
             color='white', fontsize=13, fontweight='bold')

trs = np.arange(ts.shape[0])
roi_groups = {
    'Frontal ROIs (0-15)':   (range(0,16),  '#4d96ff'),
    'Parietal ROIs (16-31)': (range(16,32), '#6bcb77'),
    'Temporal ROIs (32-47)': (range(32,48), '#ff6b6b'),
}

for ax, (title, (rois, color)) in zip(axes, roi_groups.items()):
    ax.set_facecolor('#161b22')
    for r in rois:
        if r < ts.shape[1]:
            ax.plot(trs, ts[:,r], color=color, linewidth=0.6, alpha=0.6)
    ax.set_title(title, color='white', fontsize=10)
    ax.set_ylabel('Signal (z-score)', color='white')
    ax.tick_params(colors='white')
    ax.spines[['top','right']].set_visible(False)
    for sp in ax.spines.values(): sp.set_color('#444')

axes[-1].set_xlabel('Timepoints (TRs)', color='white')
plt.tight_layout()
out = os.path.join(PROOF_DIR, "timeseries", "05_cleaned_timeseries.png")
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"  ✓ Saved: {out}")

# ══════════════════════════════════════════════════════════════
# PROOF 6 — Static FC Matrix (48x48 heatmap)
# ══════════════════════════════════════════════════════════════
print("[6/7] FC matrix proof...")
fc = np.load(os.path.join(FC_DIR, f"{PROOF_SUBJ}_FC.npy"))

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.patch.set_facecolor('#0d1117')
fig.suptitle(f'Step 11 — Static FC Matrix (48×48)\nSubject: {PROOF_SUBJ}',
             color='white', fontsize=14, fontweight='bold')

# Heatmap
ax = axes[0]
ax.set_facecolor('#0d1117')
im = ax.imshow(fc, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
ax.set_title('FC Matrix (Pearson Correlation)', color='white', fontsize=11)
ax.set_xlabel('ROI Index', color='white')
ax.set_ylabel('ROI Index', color='white')
ax.tick_params(colors='white')
cbar = plt.colorbar(im, ax=ax)
cbar.ax.yaxis.set_tick_params(color='white')
cbar.set_label('Correlation', color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')

# Distribution of FC values
ax = axes[1]
ax.set_facecolor('#161b22')
triu_vals = fc[np.triu_indices(48, k=1)]
ax.hist(triu_vals, bins=50, color='#4d96ff', edgecolor='#0d1117', alpha=0.85)
ax.axvline(triu_vals.mean(), color='#ff6b6b', linewidth=2,
           label=f'Mean: {triu_vals.mean():.3f}')
ax.axvline(0, color='white', linewidth=1, linestyle='--', alpha=0.5)
ax.set_title('FC Values Distribution (1128 connections)', color='white', fontsize=11)
ax.set_xlabel('Pearson Correlation', color='white')
ax.set_ylabel('Count', color='white')
ax.tick_params(colors='white')
ax.legend(facecolor='#161b22', labelcolor='white')
ax.spines[['top','right']].set_visible(False)
for sp in ax.spines.values(): sp.set_color('#444')

plt.tight_layout()
out = os.path.join(PROOF_DIR, "fc_matrix", "06_fc_matrix.png")
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"  ✓ Saved: {out}")

# ══════════════════════════════════════════════════════════════
# PROOF 7 — Dynamic FC (dFC) visualization
# 4 sample windows + variability map
# ══════════════════════════════════════════════════════════════
print("[7/7] dFC proof...")
dfc = np.load(os.path.join(DFC_DIR, f"{PROOF_SUBJ}_dFC.npy"))
n_windows = dfc.shape[0]

fig = plt.figure(figsize=(18, 10))
fig.patch.set_facecolor('#0d1117')
fig.suptitle(f'dFC — Dynamic Functional Connectivity (Sliding Window)\nSubject: {PROOF_SUBJ}  |  {n_windows} windows × 48×48',
             color='white', fontsize=13, fontweight='bold')

gs = gridspec.GridSpec(2, 5, figure=fig, hspace=0.4, wspace=0.3)

# 4 sample windows
sample_wins = [0, n_windows//4, n_windows//2, 3*n_windows//4]
win_labels  = ['Window 1\n(Start)', f'Window {n_windows//4}\n(25%)',
               f'Window {n_windows//2}\n(50%)', f'Window {3*n_windows//4}\n(75%)']

for i, (w, label) in enumerate(zip(sample_wins, win_labels)):
    ax = fig.add_subplot(gs[0, i])
    ax.set_facecolor('#0d1117')
    im = ax.imshow(dfc[w], cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax.set_title(label, color='white', fontsize=9)
    ax.axis('off')

# dFC variability (std across windows)
ax = fig.add_subplot(gs[0, 4])
ax.set_facecolor('#0d1117')
dfc_std = dfc.std(axis=0)
im2 = ax.imshow(dfc_std, cmap='hot', aspect='auto')
ax.set_title('dFC Variability\n(std across windows)', color='white', fontsize=9)
ax.axis('off')
cbar2 = plt.colorbar(im2, ax=ax, fraction=0.046)
cbar2.set_label('Std', color='white', fontsize=8)
plt.setp(cbar2.ax.yaxis.get_ticklabels(), color='white')

# Mean FC per window (line plot)
ax2 = fig.add_subplot(gs[1, :3])
ax2.set_facecolor('#161b22')
triu_idx = np.triu_indices(48, k=1)
mean_fc_per_window = [dfc[w][triu_idx].mean() for w in range(n_windows)]
std_fc_per_window  = [dfc[w][triu_idx].std()  for w in range(n_windows)]
wins = np.arange(n_windows)

ax2.plot(wins, mean_fc_per_window, color='#4d96ff', linewidth=1.2, label='Mean FC')
ax2.fill_between(wins,
    np.array(mean_fc_per_window)-np.array(std_fc_per_window),
    np.array(mean_fc_per_window)+np.array(std_fc_per_window),
    color='#4d96ff', alpha=0.2, label='±1 std')
ax2.set_title('Mean FC Strength Across Windows', color='white', fontsize=11)
ax2.set_xlabel('Window Index', color='white')
ax2.set_ylabel('Mean Pearson r', color='white')
ax2.tick_params(colors='white')
ax2.legend(facecolor='#161b22', labelcolor='white', fontsize=9)
ax2.spines[['top','right']].set_visible(False)
for sp in ax2.spines.values(): sp.set_color('#444')

# Distribution of dFC variability values
ax3 = fig.add_subplot(gs[1, 3:])
ax3.set_facecolor('#161b22')
ax3.hist(dfc_std[triu_idx], bins=40, color='#ff6b6b', edgecolor='#0d1117', alpha=0.85)
ax3.set_title('dFC Variability Distribution', color='white', fontsize=11)
ax3.set_xlabel('Std of FC across windows', color='white')
ax3.set_ylabel('Count', color='white')
ax3.tick_params(colors='white')
ax3.spines[['top','right']].set_visible(False)
for sp in ax3.spines.values(): sp.set_color('#444')

out = os.path.join(PROOF_DIR, "dfc_matrix", "07_dfc_visualization.png")
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"  ✓ Saved: {out}")

# ══════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("ALL PROOF VISUALIZATIONS GENERATED")
print("="*60)
print(f"Subject: {PROOF_SUBJ}")
print(f"\nSaved to: ~/brain_fc_project/results/proofs/")
print("  brain_extraction/     → 01_brain_extraction.png")
print("  tissue_segmentation/  → 02_tissue_segmentation.png")
print("  mni_registration/     → 03_mni_registration.png")
print("  motion_correction/    → 04_motion_correction.png")
print("  timeseries/           → 05_cleaned_timeseries.png")
print("  fc_matrix/            → 06_fc_matrix.png")
print("  dfc_matrix/           → 07_dfc_visualization.png")
