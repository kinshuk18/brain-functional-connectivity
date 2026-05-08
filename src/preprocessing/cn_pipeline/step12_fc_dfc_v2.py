import numpy as np
import os

os.chdir(os.path.expanduser('~/dsai_brain_project'))
os.makedirs('results/fc', exist_ok=True)
os.makedirs('results/dfc', exist_ok=True)

PARC_DIR = 'preprocessed/functional/parcellation'
WINDOW   = 30
STEP     = 1

print("Computing FC and DFC for all 20 CN subjects...")
print(f"Window={WINDOW} | Step={STEP} | Expected windows=168")
print("")

for i in range(1, 21):
    subid = f"sub{i:02d}"
    data  = np.loadtxt(f"{PARC_DIR}/{subid}_parcellation.txt")  # (197, 48)

    # ── Static FC ──────────────────────────────────────────
    std  = data.std(axis=0)
    good = std > 0
    fc   = np.full((48, 48), np.nan)
    idx  = np.where(good)[0]
    fc_sub = np.corrcoef(data[:, good].T)
    for ii, r in enumerate(idx):
        for jj, c in enumerate(idx):
            fc[r, c] = fc_sub[ii, jj]
    np.save(f"results/fc/{subid}_fc_matrix.npy", fc)

    # ── Dynamic FC ─────────────────────────────────────────
    n_time = data.shape[0]
    n_wins = n_time - WINDOW + 1
    dfc    = np.zeros((n_wins, 48, 48))
    dfc[:] = np.nan

    for w, start in enumerate(range(0, n_time - WINDOW + 1, STEP)):
        seg    = data[start:start+WINDOW, :]
        seg_std = seg.std(axis=0)
        g      = seg_std > 0
        g_idx  = np.where(g)[0]
        fc_w   = np.corrcoef(seg[:, g].T)
        for ii, r in enumerate(g_idx):
            for jj, c in enumerate(g_idx):
                dfc[w, r, c] = fc_w[ii, jj]

    np.save(f"results/dfc/{subid}_dfc.npy", dfc)

    # Stats
    mask    = np.triu(np.ones((48,48), dtype=bool), k=1)
    fc_mean = np.nanmean(fc[mask])
    dfc_var = np.nanmean(dfc.std(axis=0)[mask])
    print(f"  ✓ {subid} | FC mean={fc_mean:.4f} | DFC var={dfc_var:.4f} | windows={n_wins}")

print("\n=== ALL DONE ===")
print(f"FC  files: {len(os.listdir('results/fc'))}")
print(f"DFC files: {len(os.listdir('results/dfc'))}")
