import os
import numpy as np

DFC_DIR = os.path.expanduser("~/brain_fc_project/dfc_matrices/MCI")
FC_DIR  = os.path.expanduser("~/brain_fc_project/fc_matrices/MCI")
TARGET_ROIS = 48

print("Fixing ROI mismatch — padding all matrices to 48x48...\n")

for fname in sorted(os.listdir(FC_DIR)):
    if not fname.endswith("_FC.npy"):
        continue
    subj = fname.replace("_FC.npy", "")
    
    # Fix static FC
    fc = np.load(os.path.join(FC_DIR, fname))
    if fc.shape != (TARGET_ROIS, TARGET_ROIS):
        fc_fixed = np.zeros((TARGET_ROIS, TARGET_ROIS))
        r = fc.shape[0]
        fc_fixed[:r, :r] = fc
        np.save(os.path.join(FC_DIR, fname), fc_fixed)
        print(f"  FC  fixed: {subj} {fc.shape} → (48,48)")
    
    # Fix dFC
    dfc_path = os.path.join(DFC_DIR, f"{subj}_dFC.npy")
    dfc = np.load(dfc_path)
    if dfc.shape[1] != TARGET_ROIS:
        n_wins = dfc.shape[0]
        r = dfc.shape[1]
        dfc_fixed = np.zeros((n_wins, TARGET_ROIS, TARGET_ROIS))
        dfc_fixed[:, :r, :r] = dfc
        np.save(dfc_path, dfc_fixed)
        print(f"  dFC fixed: {subj} {dfc.shape} → ({n_wins},48,48)")

print("\n✓ All matrices now 48x48")

# Verify
print("\nVerification:")
for fname in sorted(os.listdir(FC_DIR)):
    if fname.endswith("_FC.npy"):
        fc = np.load(os.path.join(FC_DIR, fname))
        dfc = np.load(os.path.join(DFC_DIR, fname.replace("_FC","_dFC")))
        print(f"  {fname.replace('_FC.npy',''):20s} FC:{fc.shape}  dFC:{dfc.shape}")
