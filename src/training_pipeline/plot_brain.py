import numpy as np
from nilearn import datasets, plotting
import matplotlib.pyplot as plt

# 1. Load the SVM weight matrix you just generated
weight_matrix = np.load('svm_weight_matrix.npy')

# 2. Fetch the Harvard-Oxford Atlas and its coordinates
print("Fetching atlas...")
atlas = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
# Get coordinates for the center of each of the 48 regions
coordinates = plotting.find_parcellation_cut_coords(labels_img=atlas.maps)

# 3. Plot the connectome on a glass brain
print("Generating glass brain plot...")
plotting.plot_connectome(
    adjacency_matrix=weight_matrix,
    node_coords=coordinates,
    edge_threshold='95%', # Only show the top 5% strongest connections (your biomarkers!)
    node_size=20,
    edge_cmap='RdBu_r', # Red for positive (MCI), Blue for negative (CN)
    title="Top SVM Biomarkers for MCI",
    display_mode='lzry', # Show Left, Zoom, Right, and Y (top) views
    output_file='mci_biomarkers_glass_brain.png' # Save to an image file
)

print("Plot saved as mci_biomarkers_glass_brain.png!")
