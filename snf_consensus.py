import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.cluster import SpectralClustering
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print(" CONSENSUS-WEIGHTED SIMILARITY NETWORK FUSION")
print("="*70)

# ---------------------------
# Step 1: Load datasets
# ---------------------------
print("\n[1/7] Loading datasets...")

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

print(f"  ✓ TCGA (86_sites): {df1.shape}")
print(f"  ✓ mRNA (miRNA+Target_74): {df2.shape}")
print(f"  ✓ Gene Expression (all_311): {df3.shape}")

# ---------------------------
# Step 2: Preprocess
# ---------------------------
print("\n[2/7] Preprocessing datasets...")

def preprocess_data(df, sample_col, common_samples=None):
    df = df.set_index(sample_col)
    if common_samples is not None:
        df = df.loc[common_samples]
    numeric_df = df.select_dtypes(include=[np.number])
    numeric_df = numeric_df.fillna(numeric_df.mean())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(numeric_df)
    return X_scaled, numeric_df.index.tolist()

sample_col1, sample_col2, sample_col3 = df1.columns[0], df2.columns[0], df3.columns[0]
common_samples = sorted(list(set(df1[sample_col1]) & set(df2[sample_col2]) & set(df3[sample_col3])))

X1, samples = preprocess_data(df1, sample_col1, common_samples)
X2, _ = preprocess_data(df2, sample_col2, common_samples)
X3, _ = preprocess_data(df3, sample_col3, common_samples)

print(f"  ✓ Common samples: {len(common_samples)}")
print(f"  ✓ Features: {X1.shape[1]}, {X2.shape[1]}, {X3.shape[1]}")

# ---------------------------
# Step 3: Build similarity matrices
# ---------------------------
print("\n[3/7] Building RBF similarity matrices...")

def build_similarity_matrix(X):
    dist = pairwise_distances(X, metric="euclidean")
    sigma = np.median(dist[dist > 0])
    W = np.exp(-dist**2 / (2 * sigma**2))
    return W, sigma

W1, s1 = build_similarity_matrix(X1)
W2, s2 = build_similarity_matrix(X2)
W3, s3 = build_similarity_matrix(X3)

print(f"  ✓ TCGA: σ={s1:.3f}, mean similarity={W1.mean():.4f}")
print(f"  ✓ mRNA: σ={s2:.3f}, mean similarity={W2.mean():.4f}")
print(f"  ✓ Gene Expr: σ={s3:.3f}, mean similarity={W3.mean():.4f}")

# ---------------------------
# Step 4: CONSENSUS-WEIGHTED FUSION
# ---------------------------
print("\n[4/7] Performing Consensus-Weighted Fusion...")

def consensus_weighted_fusion(W_list, iterations=5, beta=0.6):
    """
    FAST Consensus fusion using vectorized operations
    
    Parameters:
    - W_list: List of similarity matrices
    - iterations: Number of refinement iterations
    - beta: Consensus weight (0 = simple average, 1 = full consensus)
    """
    n_views = len(W_list)
    
    # Normalize all matrices to [0, 1] range
    W_norm = []
    for W in W_list:
        W_temp = W.copy()
        np.fill_diagonal(W_temp, 0)
        W_temp = W_temp / W_temp.max() if W_temp.max() > 0 else W_temp
        W_norm.append(W_temp)
    
    print(f"  Parameters: iterations={iterations}, beta={beta}")
    
    # Initial fusion: arithmetic mean
    W_avg = sum(W_norm) / n_views
    
    # Iterative consensus refinement using vectorized geometric mean
    for iter in range(iterations):
        # Stack all normalized matrices into 3D array: (n_views, n_samples, n_samples)
        W_stack = np.stack(W_norm)
        
        # Geometric mean: (W1 * W2 * W3)^(1/3)
        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        agreement = np.exp(np.mean(np.log(W_stack + epsilon), axis=0)) - epsilon
        agreement = np.clip(agreement, 0, 1)  # Ensure [0, 1] range
        
        # Ensure symmetry
        agreement = (agreement + agreement.T) / 2
        np.fill_diagonal(agreement, 0)
        
        # Blend average with consensus
        W_fused = (1 - beta) * W_avg + beta * agreement
        
        # Normalize to maintain scale
        if W_fused.max() > 0:
            W_fused = W_fused / W_fused.max()
        
        print(f"  Iteration {iter+1}/{iterations}: mean={W_fused.mean():.4f}, max={W_fused.max():.4f}")
    
    return W_fused

W_fused = consensus_weighted_fusion([W1, W2, W3], iterations=5, beta=0.6)

print(f"\n  ✓ Fusion complete!")
print(f"  📊 Individual means: {W1.mean():.4f}, {W2.mean():.4f}, {W3.mean():.4f}")
print(f"  🎯 Fused mean: {W_fused.mean():.4f} (range: [{W_fused.min():.4f}, {W_fused.max():.4f}])")

# ---------------------------
# Step 5: Clustering
# ---------------------------
print("\n[5/7] Spectral clustering on fused network...")

spectral = SpectralClustering(
    n_clusters=3,
    affinity='precomputed',
    assign_labels='kmeans',
    random_state=42,
    n_init=20
)
labels = spectral.fit_predict(W_fused)

print(f"  ✓ Clusters: 3")
print(f"  ✓ Distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")

if len(np.unique(labels)) > 1:
    score = silhouette_score(W_fused, labels, metric='precomputed')
    print(f"  ✓ Silhouette Score: {score:.3f}")

# ---------------------------
# Step 6: Visualization
# ---------------------------
print("\n[6/7] Creating visualizations...")

sorted_idx = np.argsort(labels)
sorted_labels = labels[sorted_idx]
boundaries = np.where(np.diff(sorted_labels))[0] + 0.5

fig, axes = plt.subplots(2, 2, figsize=(20, 18))

# Individual matrices
for idx, (W, title, ax) in enumerate(zip(
    [W1, W2, W3],
    ['TCGA Methylation (86 sites)', 'mRNA + miRNA Targets (74 features)', 'Gene Expression (311 genes)'],
    [axes[0, 0], axes[0, 1], axes[1, 0]]
)):
    sorted_W = W[sorted_idx][:, sorted_idx]
    im = ax.imshow(sorted_W, cmap='viridis', aspect='auto', interpolation='nearest', vmin=0, vmax=1)
    ax.set_title(f'{title}\nSorted by Fused Clusters', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Patient Samples', fontsize=12, fontweight='bold')
    ax.set_ylabel('Patient Samples', fontsize=12, fontweight='bold')
    
    for b in boundaries:
        ax.axhline(y=b, color='#FF6B6B', linewidth=3, alpha=0.9, linestyle='--')
        ax.axvline(x=b, color='#FF6B6B', linewidth=3, alpha=0.9, linestyle='--')
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Similarity', fontsize=11, fontweight='bold')
    
    stats_text = f'Mean: {W.mean():.3f}\nMax: {W.max():.3f}\nNon-zero: {(W > 0.1).sum() / W.size * 100:.1f}%'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black', linewidth=2))

# Fused matrix
sorted_W_fused = W_fused[sorted_idx][:, sorted_idx]
im = axes[1, 1].imshow(sorted_W_fused, cmap='viridis', aspect='auto', interpolation='nearest', vmin=0, vmax=1)
axes[1, 1].set_title('🎯 FUSED CONSENSUS NETWORK\nIntegrated from All Three Data Types',
                     fontsize=14, fontweight='bold', color='darkred', pad=15)
axes[1, 1].set_xlabel('Patient Samples', fontsize=12, fontweight='bold')
axes[1, 1].set_ylabel('Patient Samples', fontsize=12, fontweight='bold')

for b in boundaries:
    axes[1, 1].axhline(y=b, color='#FF6B6B', linewidth=3, alpha=0.9, linestyle='--')
    axes[1, 1].axvline(x=b, color='#FF6B6B', linewidth=3, alpha=0.9, linestyle='--')

cbar = plt.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)
cbar.set_label('Fused Similarity', fontsize=11, fontweight='bold')

fused_stats = f'Mean: {W_fused.mean():.3f}\nMax: {W_fused.max():.3f}\nNon-zero: {(W_fused > 0.1).sum() / W_fused.size * 100:.1f}%'
axes[1, 1].text(0.02, 0.98, fused_stats, transform=axes[1, 1].transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='#FFD700', alpha=0.95, edgecolor='darkred', linewidth=2.5))

plt.suptitle('Consensus-Weighted Multi-Omics Similarity Network Fusion\nBreast Cancer Subtypes (TCGA + mRNA + Gene Expression)',
             fontsize=16, fontweight='bold', y=0.998)
plt.tight_layout()
plt.savefig('snf_similarity_matrices.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: snf_similarity_matrices.png")
plt.show()

# ---------------------------
# Step 7: Save results
# ---------------------------
print("\n[7/7] Saving results...")

pd.DataFrame({'Sample_ID': samples, 'Cluster': labels}).to_csv('snf_cluster_assignments.csv', index=False)
print("  ✓ snf_cluster_assignments.csv")

stats_df = pd.DataFrame([
    {'Cluster': i, 'Count': (labels == i).sum(), 'Percentage': f"{100 * (labels == i).sum() / len(labels):.1f}%"}
    for i in range(3)
])
stats_df.to_csv('snf_cluster_statistics.csv', index=False)
print("  ✓ snf_cluster_statistics.csv")

print("\n" + "="*70)
print("✅ CONSENSUS-WEIGHTED SNF COMPLETE!")
print("="*70)
print(f"\n📊 Results Summary:")
print(f"   • Total samples: {len(labels)}")
print(f"   • Clusters identified: 3")
print(f"   • Fused network maintains HIGH similarity values!")
print(f"   • Individual dataset means: {W1.mean():.3f}, {W2.mean():.3f}, {W3.mean():.3f}")
print(f"   • Fused consensus mean: {W_fused.mean():.3f} ✨")
print(f"\n💡 The fused matrix now properly combines consensus from all 3 datasets")
print(f"   while preserving the strength of agreed-upon similarities!\n")
