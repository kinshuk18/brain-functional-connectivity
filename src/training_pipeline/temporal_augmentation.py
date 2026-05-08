import os
import glob
import numpy as np

def ensure_directory_exists(directory_path):
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)

def process_and_augment(input_dir, output_dir, num_chunks=4):
    ensure_directory_exists(output_dir)
    file_paths = glob.glob(os.path.join(input_dir, '*.npy'))
    
    processed_count = 0
    
    for file_path in file_paths:
        file_name = os.path.basename(file_path).replace('.npy', '')
        dfc_data = np.load(file_path)
        
        # Ensure array shape is (Time, ROI, ROI)
        if dfc_data.shape[0] == 48 and dfc_data.shape[1] == 48:
            dfc_data = np.moveaxis(dfc_data, 2, 0)
            
        time_windows = dfc_data.shape[0]
        chunk_size = time_windows // num_chunks
        
        for i in range(num_chunks):
            start_idx = i * chunk_size
            end_idx = (i + 1) * chunk_size if i < (num_chunks - 1) else time_windows
            
            time_chunk = dfc_data[start_idx:end_idx, :, :]
            
            # Extract temporal variance for this specific chunk
            chunk_variance = np.var(time_chunk, axis=0)
            
            output_filename = f"{file_name}_chunk{i+1}.npy"
            output_path = os.path.join(output_dir, output_filename)
            
            np.save(output_path, chunk_variance)
            processed_count += 1
            
    return processed_count

if __name__ == "__main__":
    print("Starting temporal data augmentation...")
    
    cn_input_dir = '../dfc_matrices/CN'
    mci_input_dir = '../dfc_matrices/MCI'
    
    cn_output_dir = '../augmented_data/CN'
    mci_output_dir = '../augmented_data/MCI'
    
    cn_generated = process_and_augment(cn_input_dir, cn_output_dir, num_chunks=4)
    print(f"Generated {cn_generated} augmented CN samples.")
    
    mci_generated = process_and_augment(mci_input_dir, mci_output_dir, num_chunks=4)
    print(f"Generated {mci_generated} augmented MCI samples.")
    
    print(f"Total dataset size increased to {cn_generated + mci_generated} samples.")
    print("Augmented data saved in '../augmented_data/' directory.")
