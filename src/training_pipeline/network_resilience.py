import glob
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import os

def load_fmri_matrices(filepath):
    # Try to load real data, otherwise generate synthetic data for testing
    if os.path.exists(filepath):
        return np.load(filepath)
    else:
        print(f"Warning: {filepath} not found. Generating synthetic data for demonstration.")
        return generate_synthetic_data()

def generate_synthetic_data(num_subjects=20, num_rois=48):
    # CN: More structured, distinct hubs (resilient)
    cn_data = np.random.rand(num_subjects, num_rois, num_rois)
    for i in range(num_subjects):
        cn_data[i] = (cn_data[i] + cn_data[i].T) / 2
        # Artificially strengthen hubs for CN
        cn_data[i, 0:5, :] += 0.3 
        cn_data[i, :, 0:5] += 0.3
        np.fill_diagonal(cn_data[i], 1)

    # MCI: Diffuse network, weaker hubs (fragile)
    mci_data = np.random.rand(num_subjects, num_rois, num_rois) * 0.8
    for i in range(num_subjects):
        mci_data[i] = (mci_data[i] + mci_data[i].T) / 2
        np.fill_diagonal(mci_data[i], 1)

    return cn_data, mci_data

def matrix_to_graph(matrix, sparsity_threshold=0.2):
    # Binarize the matrix to keep only the strongest connections
    np.fill_diagonal(matrix, 0)
    threshold_val = np.percentile(matrix.flatten(), 100 - (sparsity_threshold * 100))
    bin_matrix = (matrix > threshold_val).astype(int)
    return nx.from_numpy_array(bin_matrix)

def simulate_targeted_attack(G):
    efficiency_scores = []
    G_current = G.copy()
    
    # Base efficiency before attack
    eff = nx.global_efficiency(G_current)
    efficiency_scores.append(eff)
    
    num_nodes = len(G_current.nodes())
    
    for _ in range(num_nodes - 1):
        if len(G_current.edges()) == 0:
            efficiency_scores.append(0.0)
            continue
            
        # Identify the primary hub (node with highest degree)
        degrees = dict(G_current.degree())
        if not degrees:
            break
        hub_node = max(degrees, key=degrees.get)
        
        # Simulate disease progression/attack by removing the hub
        G_current.remove_node(hub_node)
        
        # Recalculate network integration
        eff = nx.global_efficiency(G_current)
        efficiency_scores.append(eff)
        
    return efficiency_scores

def run_simulation_and_plot(cn_matrices, mci_matrices):
    cn_trajectories = []
    mci_trajectories = []
    
    # Run attack on all CN subjects
    for matrix in cn_matrices:
        G = matrix_to_graph(matrix, sparsity_threshold=0.25)
        scores = simulate_targeted_attack(G)
        cn_trajectories.append(scores)
        
    # Run attack on all MCI subjects
    for matrix in mci_matrices:
        G = matrix_to_graph(matrix, sparsity_threshold=0.25)
        scores = simulate_targeted_attack(G)
        mci_trajectories.append(scores)
        
    # Average the trajectories across subjects
    cn_mean = np.mean(cn_trajectories, axis=0)
    cn_std = np.std(cn_trajectories, axis=0)
    
    mci_mean = np.mean(mci_trajectories, axis=0)
    mci_std = np.std(mci_trajectories, axis=0)
    
    x_axis = np.arange(len(cn_mean))
    
    # Plotting
    plt.figure(figsize=(10, 6))
    
    plt.plot(x_axis, cn_mean, label='Cognitively Normal (CN)', color='blue', linewidth=2)
    plt.fill_between(x_axis, cn_mean - cn_std, cn_mean + cn_std, color='blue', alpha=0.2)
    
    plt.plot(x_axis, mci_mean, label='Mild Cognitive Impairment (MCI)', color='red', linewidth=2, linestyle='--')
    plt.fill_between(x_axis, mci_mean - mci_std, mci_mean + mci_std, color='red', alpha=0.2)
    
    plt.title("Targeted Hub Attack: Network Resilience (CN vs MCI)", fontsize=14)
    plt.xlabel("Number of Hub Nodes Removed (Simulated Degeneration)", fontsize=12)
    plt.ylabel("Global Network Efficiency", fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('network_resilience_plot_augmented.png', dpi=300)
    plt.show()


if __name__ == "__main__":
    print("Loading real patient data...")
    
    # Grab all individual .npy files from your directories
    cn_file_paths = glob.glob('../data/CN_fc/*.npy')
    mci_file_paths = glob.glob('../data/MCI_fc/*.npy')
    
    # Load and stack them into (20, 48, 48) arrays
    cn_data = np.array([np.load(f) for f in cn_file_paths])
    mci_data = np.array([np.load(f) for f in mci_file_paths])
    
    print(f"Successfully loaded {len(cn_data)} CN matrices and {len(mci_data)} MCI matrices.")
    print("Running targeted attack simulation...")
    
    # Run the simulation on the REAL data!
    run_simulation_and_plot(cn_data, mci_data)
