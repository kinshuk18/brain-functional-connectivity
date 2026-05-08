import os
import glob
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

def get_sample_data():
    cn_files = glob.glob('../dfc_matrices/CN/*.npy')
    mci_files = glob.glob('../dfc_matrices/MCI/*.npy')
    
    if not cn_files or not mci_files:
        raise FileNotFoundError("Could not find .npy files in the dfc_matrices directories.")
        
    cn_data = np.load(cn_files[0])
    mci_data = np.load(mci_files[0])
    
    # Ensure shape is (Time, ROI, ROI)
    if cn_data.shape[0] == 48 and cn_data.shape[1] == 48:
        cn_data = np.moveaxis(cn_data, 2, 0)
    if mci_data.shape[0] == 48 and mci_data.shape[1] == 48:
        mci_data = np.moveaxis(mci_data, 2, 0)
        
    return cn_data, mci_data

def create_graph(matrix, threshold):
    G = nx.Graph()
    G.add_nodes_from(range(48))
    
    for i in range(48):
        for j in range(i + 1, 48):
            if matrix[i, j] > threshold:
                G.add_edge(i, j, weight=matrix[i, j])
    return G

def generate_animation():
    print("Loading dFC arrays...")
    cn_dfc, mci_dfc = get_sample_data()
    
    num_windows = min(cn_dfc.shape[0], mci_dfc.shape[0])
    
    # Set a global threshold based on the top 15% of healthy connections
    global_thresh = np.percentile(cn_dfc, 85)
    
    print(f"Generating animation across {num_windows} time windows. This may take a minute...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    fig.patch.set_facecolor('black')
    
    # Use a circular layout for the 48 ROIs
    pos = nx.circular_layout(nx.complete_graph(48))
    
    def update(frame):
        ax1.clear()
        ax2.clear()
        
        ax1.set_title(f"Cognitively Normal (CN)\nTime Window: {frame}", color='white', fontsize=12)
        ax2.set_title(f"Mild Cognitive Impairment (MCI)\nTime Window: {frame}", color='white', fontsize=12)
        
        # Process CN Graph
        g_cn = create_graph(cn_dfc[frame], global_thresh)
        nx.draw_networkx_nodes(g_cn, pos, ax=ax1, node_color='cyan', node_size=30, alpha=0.9)
        nx.draw_networkx_edges(g_cn, pos, ax=ax1, edge_color='cyan', alpha=0.3)
        
        # Process MCI Graph
        g_mci = create_graph(mci_dfc[frame], global_thresh)
        nx.draw_networkx_nodes(g_mci, pos, ax=ax2, node_color='red', node_size=30, alpha=0.9)
        nx.draw_networkx_edges(g_mci, pos, ax=ax2, edge_color='red', alpha=0.3)
        
        ax1.set_facecolor('black')
        ax2.set_facecolor('black')
        ax1.axis('off')
        ax2.axis('off')
        
    anim = FuncAnimation(fig, update, frames=num_windows, interval=150, repeat=True)
    
    output_path = 'dynamic_connectome.gif'
    anim.save(output_path, writer=PillowWriter(fps=6))
    
    plt.close()
    print(f"Success! Animation saved locally as {output_path}")

if __name__ == "__main__":
    generate_animation()
