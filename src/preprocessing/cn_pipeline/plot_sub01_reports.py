import numpy as np
import matplotlib.pyplot as plt
import subprocess
import os

os.makedirs('reports/sub01', exist_ok=True)
BASE = os.path.expanduser('~/dsai_brain_project')
os.chdir(BASE)

# ============================================================
# STEP 1 - Brain Extraction: use slicer (FSL tool)
# ============================================================
print("Generating Step 1 - Brain Extraction PNG...")
subprocess.run([
    'slicer',
    'nifti/anatomical/Accelerated_Sagittal_MPRAGE_(MSV21)_201.nii.gz',
    'preprocessed/anatomical/brain_extraction/sub01_brain.nii.gz',
    '-a', 'reports/sub01/step1_brain_extraction.png'
])
print("  ✓ Saved: reports/sub01/step1_brain_extraction.png")

# ============================================================
# STEP 2 - Tissue Segmentation: GM and WM slices
# ============================================================
print("Generating Step 2 - Tissue Segmentation PNGs...")
subprocess.run([
    'slicer',
    'preprocessed/anatomical/tissue_segmentation/sub01_pve_1.nii.gz',
    '-a', 'reports/sub01/step2_grey_matter.png'
])
subprocess.run([
    'slicer',
    'preprocessed/anatomical/tissue_segmentation/sub01_pve_2.nii.gz',
    '-a', 'reports/sub01/step2_white_matter.png'
])

# Tissue volume bar chart
labels = ['CSF', 'Grey Matter', 'White Matter']
voxels = [572358, 857578, 704456]
colors = ['#4fc3f7', '#81c784', '#ffb74d']

plt.figure(figsize=(7, 5))
bars = plt.bar(labels, voxels, color=colors, edgecolor='black')
for bar, v in zip(bars, voxels):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 10000,
             f'{v:,}', ha='center', fontsize=11)
plt.title('Sub01 - Tissue Volumes', fontsize=14)
plt.ylabel('Voxel Count')
plt.tight_layout()
plt.savefig('reports/sub01/step2_tissue_volumes.png', dpi=150)
plt.close()
print("  ✓ Saved: step2_grey_matter.png, step2_white_matter.png, step2_tissue_volumes.png")

# ============================================================
# STEP 3 - MNI Registration: overlay on template
# ============================================================
print("Generating Step 3 - MNI Registration PNG...")
subprocess.run([
    'slicer',
    f'{os.environ["FSLDIR"]}/data/standard/MNI152_T1_1mm_brain.nii.gz',
    'preprocessed/anatomical/mni_registration/sub01_brain_MNI.nii.gz',
    '-a', 'reports/sub01/step3_mni_registration.png'
])
print("  ✓ Saved: reports/sub01/step3_mni_registration.png")

# ============================================================
# STEP 5 - Motion Correction: rotation + translation plot
# ============================================================
print("Generating Step 5 - Motion Parameters Plot...")
par = np.loadtxt('preprocessed/functional/motion_correction/sub01_func_mc.nii.gz.par')

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))
fig.suptitle('Sub01 - Motion Parameters', fontsize=14)

ax1.plot(np.degrees(par[:, 0]), label='Rotation X')
ax1.plot(np.degrees(par[:, 1]), label='Rotation Y')
ax1.plot(np.degrees(par[:, 2]), label='Rotation Z')
ax1.set_ylabel('Degrees')
ax1.set_title('Rotations')
ax1.legend()
ax1.grid(True)
ax1.axhline(y=1,  color='r', linestyle='--', alpha=0.5)
ax1.axhline(y=-1, color='r', linestyle='--', alpha=0.5)

ax2.plot(par[:, 3], label='Translation X')
ax2.plot(par[:, 4], label='Translation Y')
ax2.plot(par[:, 5], label='Translation Z')
ax2.set_ylabel('mm')
ax2.set_xlabel('Volume (TR)')
ax2.set_title('Translations')
ax2.legend()
ax2.grid(True)
ax2.axhline(y=1,  color='r', linestyle='--', alpha=0.5)
ax2.axhline(y=-1, color='r', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('reports/sub01/step5_motion_correction.png', dpi=150)
plt.close()
print("  ✓ Saved: reports/sub01/step5_motion_correction.png")

# ============================================================
# SUMMARY
# ============================================================
print("\n=== ALL REPORTS SAVED ===")
for f in sorted(os.listdir('reports/sub01')):
    size = os.path.getsize(f'reports/sub01/{f}')
    print(f"  {f}  ({size//1024} KB)")
