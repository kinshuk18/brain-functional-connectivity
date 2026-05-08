import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import subprocess
import os

os.chdir(os.path.expanduser('~/dsai_brain_project'))
os.makedirs('reports/sub01', exist_ok=True)

print("Generating all visuals for sub01...")
print("")

# ============================================================
# STEP 1 - Brain Extraction PNG
# ============================================================
print("[1/8] Brain extraction...")
subprocess.run([
    'slicer',
    'nifti/anatomical/Accelerated_Sagittal_MPRAGE_(MSV21)_201.nii.gz',
    'preprocessed/anatomical/brain_extraction/sub01_brain.nii.gz',
    '-a', 'reports/sub01/step1_brain_extraction.png'
])
print("  ✓ step1_brain_extraction.png")

# ============================================================
# STEP 2 - Tissue Segmentation Bar Chart
# ============================================================
print("[2/8] Tissue segmentation...")
labels  = ['CSF', 'Grey Matter', 'White Matter']
voxels  = [572358, 857578, 704456]
colors  = ['#4fc3f7', '#81c784', '#ffb74d']

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(labels, voxels, color=colors, edgecolor='black', width=0.5)
for bar, v in zip(bars, voxels):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 8000,
            f'{v:,}', ha='center', fontsize=11, fontweight='bold')
ax.set_title('Sub01 — Tissue Volumes (FAST)', fontsize=14)
ax.set_ylabel('Voxel Count')
ax.set_ylim(0, max(voxels) * 1.15)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('reports/sub01/step2_tissue_segmentation.png', dpi=150)
plt.close()
print("  ✓ step2_tissue_segmentation.png")

# ============================================================
# STEP 3 - MNI Registration Overlay PNG
# ============================================================
print("[3/8] MNI registration...")
subprocess.run([
    'slicer',
    os.environ['FSLDIR'] + '/data/standard/MNI152_T1_1mm_brain.nii.gz',
    'preprocessed/anatomical/mni_registration/sub01_brain_MNI.nii.gz',
    '-a', 'reports/sub01/step3_mni_registration.png'
])
print("  ✓ step3_mni_registration.png")

# ============================================================
# STEP 5 - Motion Correction Graph
# ============================================================
print("[4/8] Motion correction...")
par = np.loadtxt('preprocessed/functional/motion_correction/sub01_func_mc.nii.gz.par')

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))
fig.suptitle('Sub01 — Motion Parameters (MCFLIRT)', fontsize=14)

ax1.plot(np.degrees(par[:, 0]), label='Rotation X', linewidth=1)
ax1.plot(np.degrees(par[:, 1]), label='Rotation Y', linewidth=1)
ax1.plot(np.degrees(par[:, 2]), label='Rotation Z', linewidth=1)
ax1.axhline(y=1,  color='r', linestyle='--', alpha=0.5, label='1° threshold')
ax1.axhline(y=-1, color='r', linestyle='--', alpha=0.5)
ax1.set_ylabel('Degrees')
ax1.set_title(f'Rotations  |  Max={np.degrees(np.abs(par[:,:3])).max():.3f}°')
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)

ax2.plot(par[:, 3], label='Translation X', linewidth=1)
ax2.plot(par[:, 4], label='Translation Y', linewidth=1)
ax2.plot(par[:, 5], label='Translation Z', linewidth=1)
ax2.axhline(y=1,  color='r', linestyle='--', alpha=0.5, label='1mm threshold')
ax2.axhline(y=-1, color='r', linestyle='--', alpha=0.5)
ax2.set_ylabel('mm')
ax2.set_xlabel('Volume (TR)')
ax2.set_title(f'Translations  |  Max={np.abs(par[:,3:]).max():.3f}mm')
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('reports/sub01/step5_motion_correction.png', dpi=150)
plt.close()
print("  ✓ step5_motion_correction.png")

# ============================================================
# STEP 8 - Nuisance Regression (signal before vs after)
# ============================================================
print("[5/8] Nuisance regression...")
wm_signal  = np.loadtxt('preprocessed/functional/nuisance_regression/sub01_wm_signal.txt')
csf_signal = np.loadtxt('preprocessed/functional/nuisance_regression/sub01_csf_signal.txt')

fig, axes = plt.subplots(2, 1, figsize=(12, 6))
fig.suptitle('Sub01 — Nuisance Signals Removed', fontsize=14)

axes[0].plot(wm_signal, color='orange', linewidth=1)
axes[0].set_title('White Matter Signal (noise regressor)')
axes[0].set_ylabel('Signal')
axes[0].grid(True, alpha=0.3)

axes[1].plot(csf_signal, color='steelblue', linewidth=1)
axes[1].set_title('CSF Signal (noise regressor)')
axes[1].set_ylabel('Signal')
axes[1].set_xlabel('Volume (TR)')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('reports/sub01/step8_nuisance_signals.png', dpi=150)
plt.close()
print("  ✓ step8_nuisance_signals.png")

# ============================================================
# STEP 10 - Bandpass Filtering (frequency spectrum)
# ============================================================
print("[6/8] Bandpass filtering...")
data_pre  = np.load('results/fc/sub01_fc_matrix.npy')
parc_data = np.loadtxt('preprocessed/functional/parcellation/sub01_parcellation.txt')

TR     = 2.0
signal = parc_data[:, 0]  # first region
freqs  = np.fft.rfftfreq(len(signal), d=TR)
power  = np.abs(np.fft.rfft(signal))**2

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(freqs, power, color='purple', linewidth=1)
ax.axvspan(0.01, 0.08, alpha=0.15, color='green', label='Kept: 0.01–0.08 Hz')
ax.axvspan(0,    0.01, alpha=0.15, color='red',   label='Removed: <0.01 Hz')
ax.axvspan(0.08, freqs.max(), alpha=0.15, color='red', label='Removed: >0.08 Hz')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Power')
ax.set_title('Sub01 — Frequency Spectrum (Region 1: Frontal Pole)')
ax.legend(fontsize=9)
ax.set_xlim(0, 0.25)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('reports/sub01/step10_bandpass_spectrum.png', dpi=150)
plt.close()
print("  ✓ step10_bandpass_spectrum.png")

# ============================================================
# STEP 11 - Parcellation timeseries + heatmap
# ============================================================
print("[7/8] Parcellation...")
data = np.loadtxt('preprocessed/functional/parcellation/sub01_parcellation.txt')

region_names = ['Frontal Pole', 'Insular Cortex', 'Sup Frontal Gyrus',
                'Mid Frontal Gyrus', 'Inf Frontal Gyrus ant', 'Inf Frontal Gyrus tri']

fig, axes = plt.subplots(6, 1, figsize=(14, 10))
fig.suptitle('Sub01 — Brain Region Timeseries (First 6 Regions)', fontsize=14)
for idx, ax in enumerate(axes):
    ax.plot(data[:, idx], linewidth=0.8, color=f'C{idx}')
    ax.set_ylabel(region_names[idx], fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 197)
axes[-1].set_xlabel('Timepoints (TR)')
plt.tight_layout()
plt.savefig('reports/sub01/step11_parcellation_timeseries.png', dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(14, 5))
im = ax.imshow(data.T, aspect='auto', cmap='coolwarm',
               vmin=np.percentile(data, 2), vmax=np.percentile(data, 98))
ax.set_xlabel('Timepoints (TR)')
ax.set_ylabel('Brain Regions (48)')
ax.set_title('Sub01 — All 48 Regions Timeseries Heatmap')
plt.colorbar(im, ax=ax, label='Signal')
plt.tight_layout()
plt.savefig('reports/sub01/step11_parcellation_heatmap.png', dpi=150)
plt.close()
print("  ✓ step11_parcellation_timeseries.png + heatmap.png")

# ============================================================
# STEP 12 - FC matrix + DFC plots
# ============================================================
print("[8/8] FC + DFC...")
fc  = np.load('results/fc/sub01_fc_matrix.npy')
dfc = np.load('results/dfc/sub01_dfc.npy')

# FC matrix + distribution
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Sub01 — Static Functional Connectivity', fontsize=14)

im = ax1.imshow(fc, cmap='coolwarm', vmin=-1, vmax=1)
ax1.set_title('Pearson Correlation Matrix (48×48)')
ax1.set_xlabel('Brain Regions')
ax1.set_ylabel('Brain Regions')
plt.colorbar(im, ax=ax1, label='Pearson r')

mask     = np.triu(np.ones((48,48), dtype=bool), k=1)
fc_vals  = fc[mask]
ax2.hist(fc_vals[~np.isnan(fc_vals)], bins=50,
         color='steelblue', edgecolor='white', alpha=0.85)
ax2.axvline(np.nanmean(fc_vals), color='red', linestyle='--',
            label=f'Mean={np.nanmean(fc_vals):.3f}')
ax2.set_title('FC Values Distribution')
ax2.set_xlabel('Pearson r')
ax2.set_ylabel('Count')
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('reports/sub01/step12_fc_matrix.png', dpi=150)
plt.close()

# DFC 4-panel plot
fig = plt.figure(figsize=(16, 12))
fig.suptitle('Sub01 — Dynamic Functional Connectivity', fontsize=15)
gs  = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.35)

ax1 = fig.add_subplot(gs[0, 0])
mean_fc = np.nanmean(dfc, axis=0)
im1 = ax1.imshow(mean_fc, cmap='coolwarm', vmin=-1, vmax=1)
ax1.set_title('Mean FC Across Windows')
ax1.set_xlabel('Regions')
ax1.set_ylabel('Regions')
plt.colorbar(im1, ax=ax1)

ax2 = fig.add_subplot(gs[0, 1])
std_fc = np.nanstd(dfc, axis=0)
im2 = ax2.imshow(std_fc, cmap='hot', vmin=0)
ax2.set_title('FC Variability (Std across windows)')
ax2.set_xlabel('Regions')
ax2.set_ylabel('Regions')
plt.colorbar(im2, ax=ax2)

ax3 = fig.add_subplot(gs[1, 0])
mean_strength = np.array([np.nanmean(dfc[w][mask]) for w in range(168)])
ax3.plot(mean_strength, color='darkorange', linewidth=1)
ax3.axhline(mean_strength.mean(), color='red', linestyle='--',
            label=f'Mean={mean_strength.mean():.3f}')
ax3.set_title('Mean FC Strength Across Windows')
ax3.set_xlabel('Window Index')
ax3.set_ylabel('Mean Pearson r')
ax3.legend()
ax3.grid(True, alpha=0.3)

ax4 = fig.add_subplot(gs[1, 1])
std_vals = std_fc[mask]
ax4.hist(std_vals[~np.isnan(std_vals)], bins=40,
         color='mediumpurple', edgecolor='white', alpha=0.85)
ax4.axvline(np.nanmean(std_vals), color='red', linestyle='--',
            label=f'Mean std={np.nanmean(std_vals):.3f}')
ax4.set_title('DFC Variability Distribution')
ax4.set_xlabel('Std of Pearson r')
ax4.set_ylabel('Count')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.savefig('reports/sub01/step12_dfc_analysis.png', dpi=150)
plt.close()
print("  ✓ step12_fc_matrix.png + step12_dfc_analysis.png")

# ============================================================
# SUMMARY
# ============================================================
print("")
print("=== ALL VISUALS SAVED ===")
for f in sorted(os.listdir('reports/sub01')):
    size = os.path.getsize(f'reports/sub01/{f}') // 1024
    print(f"  {f}  ({size} KB)")
