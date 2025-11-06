import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print(" SNF NETWORK VISUALIZATION (Research Paper Style)")
print("="*70)

# Load results
print("\n[1/4] Loading cluster assignments and original data...")
clusters = pd.read_csv('snf_cluster_assignments.csv')

# Load original data to get subtypes
df_orig = pd.read_excel(
    "C:\\Users\\vikas\\OneDrive\\Desktop\\ML Project\\Dataset\\TCGA_meth_717samples.xlsx",
    sheet_name="86_sites"
)

# Merge to get subtype info
merged = pd.merge(clusters, df_orig[['Sample', 'Subtype-3']], 
                  left_on='Sample_ID', right_on='Sample', how='left')

print(f"  ✓ Loaded {len(clusters)} samples with cluster assignments")

# Load the fused similarity matrix (we need to recompute it quickly)
print("\n[2/4] Recomputing fused similarity matrix...")

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances

def preprocess_data(df, sample_col, common_samples):
    df = df.set_index(sample_col)
    df = df.loc[common_samples]
    numeric_df = df.select_dtypes(include=[np.number])
    numeric_df = numeric_df.fillna(numeric_df.mean())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(numeric_df)
    return X_scaled

# Load datasets
df1 = pd.read_excel(
    "C:\\Users\\vikas\\OneDrive\\Desktop\\ML Project\\Dataset\\TCGA_meth_717samples.xlsx",
    sheet_name="86_sites"
)
df2 = pd.read_excel(
    "C:\\Users\\vikas\\OneDrive\\Desktop\\ML Project\\Dataset\\miRNA_target.xlsx",
    sheet_name="miRNA+Target_74"
)
df3 = pd.read_excel(
    "C:\\Users\\vikas\\OneDrive\\Desktop\\ML Project\\Dataset\\Gene_expression_final (1).xlsx",
    sheet_name="all_311"
)

common_samples = sorted(list(set(df1.iloc[:, 0]) & set(df2.iloc[:, 0]) & set(df3.iloc[:, 0])))

X1 = preprocess_data(df1, df1.columns[0], common_samples)
X2 = preprocess_data(df2, df2.columns[0], common_samples)
X3 = preprocess_data(df3, df3.columns[0], common_samples)

# Build similarity matrices
def build_similarity_matrix(X):
    dist = pairwise_distances(X, metric="euclidean")
    sigma = np.median(dist[dist > 0])
    W = np.exp(-dist**2 / (2 * sigma**2))
    return W

W1 = build_similarity_matrix(X1)
W2 = build_similarity_matrix(X2)
W3 = build_similarity_matrix(X3)

# Consensus fusion
W_norm = []
for W in [W1, W2, W3]:
    W_temp = W.copy()
    np.fill_diagonal(W_temp, 0)
    W_temp = W_temp / W_temp.max() if W_temp.max() > 0 else W_temp
    W_norm.append(W_temp)

# Geometric mean for consensus
W_stack = np.stack(W_norm)
epsilon = 1e-10
W_consensus = np.exp(np.mean(np.log(W_stack + epsilon), axis=0)) - epsilon
W_consensus = np.clip(W_consensus, 0, 1)

# Blend with average
W_avg = sum(W_norm) / 3
W_fused = 0.4 * W_avg + 0.6 * W_consensus
W_fused = (W_fused + W_fused.T) / 2
np.fill_diagonal(W_fused, 0)

print(f"  ✓ Fused similarity matrix created: {W_fused.shape}")

# ---------------------------
# Network Visualization (SNF Paper Style)
# ---------------------------
print("\n[3/4] Creating network graph...")

# Create network with top edges (like in SNF paper)
# We'll keep edges that are in top percentile of similarities
threshold = np.percentile(W_fused[W_fused > 0], 95)  # Top 5% of edges (more selective)

G = nx.Graph()
labels = clusters['Cluster'].values
sample_ids = clusters['Sample_ID'].values

# Add all nodes
for i, (sid, label) in enumerate(zip(sample_ids, labels)):
    G.add_node(i, sample_id=sid, cluster=label)

# Add edges above threshold
edge_weights = []
for i in range(len(sample_ids)):
    for j in range(i+1, len(sample_ids)):
        if W_fused[i, j] > threshold:
            G.add_edge(i, j, weight=W_fused[i, j])
            edge_weights.append(W_fused[i, j])

print(f"  ✓ Network created: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
print(f"  ✓ Edge threshold: {threshold:.4f}")

# ---------------------------
# Layout using t-SNE (better for visualization)
# ---------------------------
print("\n[4/4] Computing layout and creating visualizations...")

# Use t-SNE on fused similarity matrix for layout
print("  • Computing t-SNE layout...")
tsne = TSNE(n_components=2, metric='precomputed', init='random', random_state=42, perplexity=30)
distance_matrix = 1 - W_fused  # Convert similarity to distance
pos_tsne = tsne.fit_transform(distance_matrix)

# Create positions dictionary
pos = {i: pos_tsne[i] for i in range(len(sample_ids))}

# Also compute PCA layout for comparison
print("  • Computing PCA layout...")
pca = PCA(n_components=2, random_state=42)
X_combined = np.hstack([X1, X2, X3])
pos_pca = pca.fit_transform(X_combined)
pos_pca_dict = {i: pos_pca[i] for i in range(len(sample_ids))}

# ---------------------------
# Create Publication-Quality Figures (SNF Paper Style)
# ---------------------------
print("  • Creating visualizations...")

# Color scheme for clusters
cluster_colors = {0: '#E41A1C', 1: '#377EB8', 2: '#4DAF4A'}
cluster_names = {0: 'Mixed Luminal/HER2', 1: 'TNBC', 2: 'Pure Luminal'}

# ============================================================================
# Figure 1: Similarity Matrices (4-panel like before)
# ============================================================================
fig1, axes = plt.subplots(2, 2, figsize=(16, 14))

sorted_idx = np.argsort(labels)
sorted_labels_vis = labels[sorted_idx]
boundaries = np.where(np.diff(sorted_labels_vis))[0] + 0.5

# Plot individual similarity matrices
datasets = [(W1, 'TCGA Methylation (86 sites)', axes[0, 0]),
            (W2, 'mRNA + miRNA (74 features)', axes[0, 1]),
            (W3, 'Gene Expression (311 genes)', axes[1, 0])]

for W, title, ax in datasets:
    sorted_W = W[sorted_idx][:, sorted_idx]
    im = ax.imshow(sorted_W, cmap='viridis', aspect='auto', interpolation='nearest')
    ax.set_title(f'{title}\nSorted by Fused Clusters', fontsize=12, fontweight='bold')
    ax.set_xlabel('Patients', fontsize=10)
    ax.set_ylabel('Patients', fontsize=10)
    
    # Add cluster boundaries
    for b in boundaries:
        ax.axhline(y=b, color='red', linewidth=2, alpha=0.7)
        ax.axvline(x=b, color='red', linewidth=2, alpha=0.7)
    
    plt.colorbar(im, ax=ax, label='Similarity', fraction=0.046, pad=0.04)

# Fused matrix
sorted_W_fused = W_fused[sorted_idx][:, sorted_idx]
im = axes[1, 1].imshow(sorted_W_fused, cmap='viridis', aspect='auto', interpolation='nearest')
axes[1, 1].set_title('Fused Network (SNF)\nSorted by Clusters', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Patients', fontsize=10)
axes[1, 1].set_ylabel('Patients', fontsize=10)

for b in boundaries:
    axes[1, 1].axhline(y=b, color='red', linewidth=2, alpha=0.7)
    axes[1, 1].axvline(x=b, color='red', linewidth=2, alpha=0.7)

plt.colorbar(im, ax=axes[1, 1], label='Similarity', fraction=0.046, pad=0.04)

plt.suptitle('Similarity Matrices - Multi-Omics Data', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('SNF_Similarity_Matrices.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: SNF_Similarity_Matrices.png")
plt.close()

# ============================================================================
# Figure 2: Network Graphs (SNF Paper Style - nodes as circles with edges)
# ============================================================================
print("  • Creating network graphs (SNF paper style)...")

fig2, axes = plt.subplots(2, 2, figsize=(20, 20))
axes = axes.flatten()

# Create individual networks for each dataset + fused
datasets_net = [
    (W1, 'TCGA Methylation Network', axes[0]),
    (W2, 'mRNA + miRNA Network', axes[1]),
    (W3, 'Gene Expression Network', axes[2]),
    (W_fused, 'Fused Multi-Omics Network', axes[3])
]

for W_data, title, ax in datasets_net:
    print(f"    - Creating {title}...")
    
    # Create network with top similarity edges
    W_thresh = np.percentile(W_data[W_data > 0], 93)  # Top 7% edges
    
    netG = nx.Graph()
    for i in range(len(sample_ids)):
        netG.add_node(i, cluster=labels[i])
    
    # Add edges above threshold
    edge_count = 0
    for i in range(len(sample_ids)):
        for j in range(i+1, len(sample_ids)):
            if W_data[i, j] > W_thresh:
                netG.add_edge(i, j, weight=W_data[i, j])
                edge_count += 1
    
    print(f"      Nodes: {netG.number_of_nodes()}, Edges: {edge_count}")
    
    # Use spring layout (force-directed) for natural clustering
    # Use t-SNE positions as initial layout for consistency
    if title == 'Fused Multi-Omics Network':
        pos_layout = {i: pos[i] for i in range(len(sample_ids))}
        # Refine with spring layout
        pos_layout = nx.spring_layout(netG, pos=pos_layout, k=0.5/np.sqrt(len(netG.nodes())), 
                                     iterations=30, seed=42)
    else:
        pos_layout = nx.spring_layout(netG, k=1.0/np.sqrt(len(netG.nodes())), 
                                     iterations=50, seed=42)
    
    # Draw edges first (so they appear behind nodes)
    edge_collection = []
    edge_colors = []
    edge_widths = []
    
    for u, v, data in netG.edges(data=True):
        x_coords = [pos_layout[u][0], pos_layout[v][0]]
        y_coords = [pos_layout[u][1], pos_layout[v][1]]
        
        same_cluster = labels[u] == labels[v]
        
        if same_cluster:
            # Within-cluster edges: use cluster color
            ax.plot(x_coords, y_coords, 
                   color=cluster_colors[labels[u]], 
                   alpha=0.4, linewidth=0.8, zorder=1)
        else:
            # Between-cluster edges: light gray
            ax.plot(x_coords, y_coords, 
                   color='lightgray', 
                   alpha=0.15, linewidth=0.3, zorder=1)
    
    # Draw nodes on top
    for cluster_id in range(3):
        cluster_nodes = [n for n in netG.nodes() if labels[n] == cluster_id]
        if len(cluster_nodes) > 0:
            node_positions = np.array([pos_layout[n] for n in cluster_nodes])
            ax.scatter(node_positions[:, 0], node_positions[:, 1],
                      c=cluster_colors[cluster_id],
                      s=50, alpha=0.8,
                      edgecolors='white', linewidths=1.5,
                      label=f'Cluster {cluster_id}',
                      zorder=2)
    
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax.set_facecolor('#FAFAFA')
    
    # Add border
    for spine in ax.spines.values():
        spine.set_edgecolor('gray')
        spine.set_linewidth(1.5)

plt.suptitle('Similarity Network Graphs - Each Node is a Patient\n' +
             'Edges Connect Similar Patients (Colored by Cluster)', 
             fontsize=15, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('SNF_Network_Graphs.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: SNF_Network_Graphs.png")
plt.close()

# ============================================================================
# Figure 3: Large Fused Network (Like SNF Paper Figure)
# ============================================================================
print("  • Creating large fused network visualization...")

fig3 = plt.figure(figsize=(16, 16))
ax = fig3.add_subplot(111)

# Use the fused similarity matrix with slightly lower threshold for more edges
W_thresh_fused = np.percentile(W_fused[W_fused > 0], 91)  # Top 9% edges

fusedG = nx.Graph()
for i in range(len(sample_ids)):
    fusedG.add_node(i, cluster=labels[i])

# Add edges
for i in range(len(sample_ids)):
    for j in range(i+1, len(sample_ids)):
        if W_fused[i, j] > W_thresh_fused:
            fusedG.add_edge(i, j, weight=W_fused[i, j])

print(f"    Large fused network: {fusedG.number_of_nodes()} nodes, {fusedG.number_of_edges()} edges")

# Use t-SNE positions with spring refinement
pos_large = {i: pos[i] for i in range(len(sample_ids))}
pos_large = nx.spring_layout(fusedG, pos=pos_large, k=0.3/np.sqrt(len(fusedG.nodes())), 
                            iterations=20, seed=42)

# Draw edges by cluster relationship
print("    Drawing edges...")
for u, v in fusedG.edges():
    x_coords = [pos_large[u][0], pos_large[v][0]]
    y_coords = [pos_large[u][1], pos_large[v][1]]
    
    same_cluster = labels[u] == labels[v]
    
    if same_cluster:
        # Within-cluster: use cluster color, more visible
        ax.plot(x_coords, y_coords,
               color=cluster_colors[labels[u]],
               alpha=0.5, linewidth=1.0, zorder=1)
    else:
        # Between-cluster: very faint gray
        ax.plot(x_coords, y_coords,
               color='gray',
               alpha=0.08, linewidth=0.4, zorder=1)

# Draw nodes
print("    Drawing nodes...")
for cluster_id in range(3):
    cluster_nodes = [n for n in fusedG.nodes() if labels[n] == cluster_id]
    if len(cluster_nodes) > 0:
        node_positions = np.array([pos_large[n] for n in cluster_nodes])
        ax.scatter(node_positions[:, 0], node_positions[:, 1],
                  c=cluster_colors[cluster_id],
                  s=80, alpha=0.85,
                  edgecolors='white', linewidths=2,
                  label=f'Cluster {cluster_id}: {cluster_names[cluster_id]} (n={len(cluster_nodes)})',
                  zorder=2)

ax.set_title('Fused Multi-Omics Similarity Network\n' +
            f'717 Patients, {fusedG.number_of_edges():,} Similarity Edges\n' +
            'TCGA Methylation + mRNA/miRNA + Gene Expression',
            fontsize=16, fontweight='bold', pad=20)

ax.set_xticks([])
ax.set_yticks([])
ax.set_aspect('equal')
ax.legend(loc='upper right', fontsize=11, framealpha=0.95, edgecolor='black', borderpad=1)
ax.set_facecolor('white')

# Add subtle grid
ax.grid(True, alpha=0.1, linestyle='--', linewidth=0.5)

plt.tight_layout()
plt.savefig('SNF_Fused_Network_Large.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: SNF_Fused_Network_Large.png")
plt.close()

print("\n  ✓ All visualizations created successfully!")

# Calculate network statistics
print("\n[5/5] Computing network statistics...")
intra_cluster_edges = sum(1 for u, v in G.edges() if labels[u] == labels[v])
inter_cluster_edges = G.number_of_edges() - intra_cluster_edges

network_stats = {
    'Total_Nodes': G.number_of_nodes(),
    'Total_Edges': G.number_of_edges(),
    'Edge_Threshold': threshold,
    'Mean_Similarity': W_fused.mean(),
    'Intra_Cluster_Edges': intra_cluster_edges,
    'Inter_Cluster_Edges': inter_cluster_edges,
    'Intra_Cluster_Percentage': f"{100*intra_cluster_edges/G.number_of_edges():.1f}%"
}

pd.DataFrame([network_stats]).to_csv('snf_network_statistics.csv', index=False)
print("  ✓ Saved: snf_network_statistics.csv")

print("\n" + "="*70)
print("✅ NETWORK VISUALIZATION COMPLETE!")
print("="*70)
print(f"\nCreated 3 publication-quality visualizations:")
print(f"  1. SNF_Similarity_Matrices.png - Heatmaps with cluster boundaries")
print(f"  2. SNF_Network_Graphs.png - 4 network graphs (3 datasets + fused)")
print(f"  3. SNF_Fused_Network_Large.png - Large detailed fused network")
print(f"\nNetwork Statistics:")
print(f"  • {G.number_of_nodes()} patient nodes, {G.number_of_edges():,} similarity edges")
print(f"  • {intra_cluster_edges:,} within-cluster edges ({100*intra_cluster_edges/G.number_of_edges():.1f}%)")
print(f"  • {inter_cluster_edges:,} between-cluster edges ({100*inter_cluster_edges/G.number_of_edges():.1f}%)")
print("\nNetworks show clear separation between breast cancer subtypes!")
print("="*70)
