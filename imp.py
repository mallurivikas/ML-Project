import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.cluster import SpectralClustering
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from scipy.spatial.distance import pdist, squareform
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------
# Step 1: Load and preprocess
# ---------------------------
df = pd.read_excel("C:\\Users\\vikas\\OneDrive\\Desktop\\ML Project\\Dataset\\meth_6_56_beforeBC.xlsx", sheet_name="TCGA")
features = df.drop(columns=["Sample_ID", "Dataset", "Subtype"], errors="ignore")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

print(f"Data loaded: {X_scaled.shape[0]} samples, {X_scaled.shape[1]} features")

# ---------------------------
# Step 2: Build similarity matrix using RBF kernel
# ---------------------------
distance_matrix = pairwise_distances(X_scaled, metric="euclidean")
sigma = np.median(distance_matrix[distance_matrix > 0])  # median heuristic
similarity_matrix = np.exp(-distance_matrix**2 / (2 * sigma**2))

print(f"Similarity matrix computed with sigma={sigma:.3f}")

# ---------------------------
# Step 3: K-NN graph construction (SNF-style)
# ---------------------------
def knn_affinity(similarity_matrix, K=10):
    """Create K-nearest neighbor affinity matrix (SNF-style)"""
    n = similarity_matrix.shape[0]
    knn_matrix = np.zeros_like(similarity_matrix)
    
    for i in range(n):
        # Get K nearest neighbors (excluding self)
        similarities = similarity_matrix[i].copy()
        similarities[i] = 0
        top_k_indices = np.argsort(similarities)[-K:]
        
        # Normalize by sum of K neighbors
        sum_k = similarities[top_k_indices].sum()
        if sum_k > 0:
            knn_matrix[i, top_k_indices] = similarities[top_k_indices] / sum_k
    
    # Symmetrize
    knn_matrix = (knn_matrix + knn_matrix.T) / 2
    return knn_matrix

K = 20  # neighbors per node
affinity_matrix = knn_affinity(similarity_matrix, K=K)
print(f"K-NN affinity matrix created (K={K})")

# ---------------------------
# Step 4: Initial clustering to sort matrix
# ---------------------------
n_clusters_init = 3  # adjust based on your data

spectral_init = SpectralClustering(
    n_clusters=n_clusters_init,
    affinity='precomputed',
    assign_labels='kmeans',
    random_state=42,
    n_init=20
)
initial_labels = spectral_init.fit_predict(affinity_matrix)

# Sort samples by cluster for block-diagonal visualization
sorted_indices = np.argsort(initial_labels)
sorted_similarity = similarity_matrix[sorted_indices][:, sorted_indices]
sorted_affinity = affinity_matrix[sorted_indices][:, sorted_indices]
sorted_labels = initial_labels[sorted_indices]

# ---------------------------
# Step 5: Plot similarity matrix (SNF-style)
# ---------------------------
fig, axes = plt.subplots(1, 1, figsize=(10, 8))

# Raw similarity matrix (sorted by clusters)
im1 = axes.imshow(sorted_similarity, cmap='viridis', aspect='auto', interpolation='nearest')
axes.set_title('Similarity Matrix (DNA Methylation)\nSorted by Subtypes', fontsize=12, fontweight='bold')
axes.set_xlabel('Patients', fontsize=10)
axes.set_ylabel('Patients', fontsize=10)

# Add cluster boundaries
boundaries = np.where(np.diff(sorted_labels))[0] + 0.5
for b in boundaries:
    axes.axhline(y=b, color='red', linewidth=2, alpha=0.7)
    axes.axvline(x=b, color='red', linewidth=2, alpha=0.7)

plt.colorbar(im1, ax=axes, label='Similarity')
plt.tight_layout()
plt.savefig('similarity_matrices_sorted.png', dpi=300, bbox_inches='tight')
plt.show()

# ---------------------------
# Step 6: Optimal cluster count (eigengap)
# ---------------------------
degree = np.array(affinity_matrix.sum(axis=1)).flatten()
degree[degree == 0] = 1
D_inv_sqrt = np.diag(1.0 / np.sqrt(degree))
L_norm = np.eye(affinity_matrix.shape[0]) - D_inv_sqrt @ affinity_matrix @ D_inv_sqrt

eigenvalues, _ = np.linalg.eigh(L_norm)
eigenvalues = np.sort(eigenvalues)[:20]
diffs = np.diff(eigenvalues)
optimal_clusters = np.argmax(diffs) + 2

print(f"Optimal number of clusters (eigengap): {optimal_clusters}")
n_clusters = optimal_clusters

# ---------------------------
# Step 7: Final spectral clustering
# ---------------------------
spectral = SpectralClustering(
    n_clusters=n_clusters,
    affinity='precomputed',
    assign_labels='kmeans',
    random_state=42,
    n_init=20
)
labels = spectral.fit_predict(affinity_matrix)
df["Cluster"] = labels

print(f"Final clusters: {n_clusters}")
print(f"Cluster distribution: {np.bincount(labels)}")

# Silhouette score
if len(np.unique(labels)) > 1:
    score = silhouette_score(X_scaled, labels)
    print(f"Silhouette Score: {score:.3f}")

# ---------------------------
# Step 8: Network visualization (SNF-style)
# ---------------------------
# Create graph with strong edges only
threshold = np.percentile(affinity_matrix[affinity_matrix > 0], 75)
G = nx.Graph()
sample_ids = df["Sample_ID"].values

# Add edges above threshold
for i in range(len(sample_ids)):
    for j in range(i+1, len(sample_ids)):
        if affinity_matrix[i, j] > threshold:
            G.add_edge(sample_ids[i], sample_ids[j], weight=affinity_matrix[i, j])

print(f"Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# Layout
pos = nx.spring_layout(G, k=2/np.sqrt(G.number_of_nodes()), iterations=50, seed=42)

# Color palette
colors_hex = ['#E41A1C', '#377EB8', '#4DAF4A', '#984EA3', '#FF7F00', '#FFFF33', '#A65628', '#F781BF']
cluster_names = [f"Subtype {i+1}" for i in range(n_clusters)]

# Create Plotly figure
fig = go.Figure()

# Add edges
edge_trace_by_type = {'within': {'x': [], 'y': []}, 'between': {'x': [], 'y': []}}

for u, v, d in G.edges(data=True):
    x0, y0 = pos[u]
    x1, y1 = pos[v]
    u_cluster = df.loc[df["Sample_ID"] == u, "Cluster"].values[0]
    v_cluster = df.loc[df["Sample_ID"] == v, "Cluster"].values[0]
    
    edge_type = 'within' if u_cluster == v_cluster else 'between'
    edge_trace_by_type[edge_type]['x'].extend([x0, x1, None])
    edge_trace_by_type[edge_type]['y'].extend([y0, y1, None])

# Draw within-cluster edges (thicker, colored)
fig.add_trace(go.Scatter(
    x=edge_trace_by_type['within']['x'],
    y=edge_trace_by_type['within']['y'],
    mode='lines',
    line=dict(width=1, color='rgba(100, 100, 100, 0.4)'),
    hoverinfo='none',
    showlegend=True,
    name='Within-cluster edges'
))

# Draw between-cluster edges (thinner, gray)
fig.add_trace(go.Scatter(
    x=edge_trace_by_type['between']['x'],
    y=edge_trace_by_type['between']['y'],
    mode='lines',
    line=dict(width=0.5, color='rgba(150, 150, 150, 0.2)'),
    hoverinfo='none',
    showlegend=True,
    name='Between-cluster edges'
))

# Add nodes by cluster
for cluster_id in range(n_clusters):
    cluster_samples = df[df["Cluster"] == cluster_id]["Sample_ID"].tolist()
    nodes_in_graph = [n for n in cluster_samples if n in G.nodes()]
    
    if nodes_in_graph:
        node_x = [pos[node][0] for node in nodes_in_graph]
        node_y = [pos[node][1] for node in nodes_in_graph]
        
        fig.add_trace(go.Scatter(
            x=node_x,
            y=node_y,
            mode='markers',
            marker=dict(
                size=12,
                color=colors_hex[cluster_id],
                line=dict(width=2, color='white'),
                symbol='circle'
            ),
            text=[f"Sample: {node}<br>Cluster: {cluster_names[cluster_id]}" for node in nodes_in_graph],
            hoverinfo='text',
            name=f'{cluster_names[cluster_id]} (n={len(cluster_samples)})',
            showlegend=True
        ))

# Update layout
fig.update_layout(
    title=dict(
        text=f"Patient Similarity Network<br><sub>DNA Methylation | K={K} | {n_clusters} Subtypes</sub>",
        x=0.5,
        xanchor='center',
        font=dict(size=20, color='#333333')
    ),
    showlegend=True,
    legend=dict(
        x=0.02,
        y=0.98,
        bgcolor='rgba(255, 255, 255, 0.9)',
        bordercolor='#CCCCCC',
        borderwidth=1
    ),
    hovermode='closest',
    margin=dict(b=20, l=5, r=5, t=80),
    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    plot_bgcolor='white',
    width=1200,
    height=900
)

# Save interactive HTML
fig.write_html('similarity_network_interactive.html')
print("Interactive network saved as 'similarity_network_interactive.html'")

# Also save static image
fig.write_image('similarity_network_plotly.png', width=1200, height=900, scale=2)
print("Static network saved as 'similarity_network_plotly.png'")

fig.show()

# ---------------------------
# Step 9: Save results
# ---------------------------
df[["Sample_ID", "Cluster"]].to_csv("cluster_assignments.csv", index=False)
print("\n✅ Results saved!")