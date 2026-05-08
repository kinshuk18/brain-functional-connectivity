import numpy as np
import glob
import os
import random

def generate_synthetic_brains(class_files, num_samples, output_dir, prefix):
    os.makedirs(output_dir, exist_ok=True)
    
    # Load all existing matrices for this class
    matrices = [np.load(f) for f in class_files]
    
    print(f"Generating {num_samples} synthetic {prefix} brains...")
    
    for i in range(num_samples):
        # 1. Select two random patients from the SAME class
        mat_A = random.choice(matrices)
        mat_B = random.choice(matrices)
        
        # 2. Matrix Mixup (Linear Interpolation)
        # We use a random weight between 0.3 and 0.7 to ensure a true mix
        lam = np.random.uniform(0.3, 0.7) 
        mixed_mat = lam * mat_A + (1 - lam) * mat_B
        
        # 3. Gaussian Noise Injection (Simulating Scanner Variance)
        # Mean = 0, Standard Deviation = 0.02 (small, realistic noise)
        noise = np.random.normal(0, 0.02, mixed_mat.shape)
        
        # Symmetrize the noise to keep the brain mathematically valid
        noise_sym = (noise + noise.T) / 2.0
        noisy_mixed_mat = mixed_mat + noise_sym
        
        # 4. Biological Constraints
        np.fill_diagonal(noisy_mixed_mat, 1.0) # Self-connection is always 1.0
        final_mat = np.clip(noisy_mixed_mat, -1.0, 1.0) # Enforce Pearson bounds
        
        # 5. Save the synthetic matrix
        save_path = os.path.join(output_dir, f"{prefix}_synthetic_{i:03d}.npy")
        np.save(save_path, final_mat)

def main():
    print("============================================================")
    print(" ADVANCED BIOLOGICAL DATA AUGMENTATION (Mixup + Noise)")
    print("============================================================")
    
    cn_files = glob.glob('../augmented_data/CN/*.npy')
    mci_files = glob.glob('../augmented_data/MCI/*.npy')
    
    if not cn_files or not mci_files:
        print("[ERROR] Could not find the base augmented dataset. Check paths.")
        return
        
    print(f"Found {len(cn_files)} CN baseline slices and {len(mci_files)} MCI baseline slices.")
    print("Initializing synthetic generation pipeline...\n")
    
    # Generate 80 brand new synthetic samples per class to double the dataset
    generate_synthetic_brains(cn_files, 80, '../advanced_augmented_data/CN', 'CN')
    generate_synthetic_brains(mci_files, 80, '../advanced_augmented_data/MCI', 'MCI')
    
    # Copy original files over so the new folder has BOTH original + synthetic
    print("\nCopying original baseline files into the new dataset directory...")
    for f in cn_files:
        os.system(f"cp {f} ../advanced_augmented_data/CN/")
    for f in mci_files:
        os.system(f"cp {f} ../advanced_augmented_data/MCI/")
        
    print("\n[SUCCESS] Advanced dataset created in '../advanced_augmented_data'")
    print("Total CN  samples: 160 (80 real + 80 synthetic)")
    print("Total MCI samples: 160 (80 real + 80 synthetic)")
    print("============================================================")

if __name__ == "__main__":
    main()
