import numpy as np
import os

os.chdir(os.path.expanduser('~/dsai_brain_project'))
os.makedirs('results/fc', exist_ok=True)
os.makedirs('results/dfc', exist_ok=True)

PARC_DIR = 'preprocessed/functional/parcellation'
WINDOW   = 30
STEP     = 1

print("Computing FC and DFC for all 20 CN subjects...")
print(f"Window={WINDOW} TRs | Step={STEP} | Expected windows=168")
print("")

for i in range(1, 21):
    subid = f"sub{i:02d}"
    parc_file = f"{PARC_DIR}/{subid}_parcellation.txt"

    if not os.path.exists(parc_file):
        print(f"  ⚠ Missing: {parc_file}")
        continue

    data = np.loadtxt(parc_file)  # (197, 48)

    # Static FC
    fc = np.corrcoef(data.T)      # (48, 48)
    np.save(f"results/fc/{subid}_fc_matrix.npy", fc)

    # Dynamic FC
    n_time = data.shape[0]
    starts = range(0, n_time - WINDOW + 1, STEP)
    n_wins = len(list(starts))
    dfc    = np.zeros((n_wins, 48, 48))

    for w, start in enumerate(range(0, n_time - WINDOW + 1, STEP)):
        seg    = data[start:start+WINDOW, :]
        dfc[w] = np.corrcoef(seg.T)

    np.save(f"results/dfc/{subid}_dfc.npy", dfc)

    # Quick stats
    mask         = np.triu(np.ones((48, 48), dtype=bool), k=1)
    fc_mean      = fc[mask].mean()
    dfc_var_mean = dfc.std(axis=0)[mask].mean()

    print(f"  ✓ {subid} | FC mean={fc_mean:.4f} | DFC var={dfc_var_mean:.4f} | windows={n_wins}")

print("")
print("=== ALL SUBJECTS COMPLETE ===")
print("FC  files:", len(os.listdir('results/fc')))
print("DFC files:", len(os.listdir('results/dfc')))
