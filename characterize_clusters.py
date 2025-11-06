import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the cluster assignments
clusters = pd.read_csv('snf_cluster_assignments.csv')

# Load original data to get subtypes
df1 = pd.read_excel(
    "C:\\Users\\vikas\\OneDrive\\Desktop\\ML Project\\Dataset\\TCGA_meth_717samples.xlsx",
    sheet_name="86_sites"
)

# Merge to compare SNF clusters with original subtypes
merged = pd.merge(clusters, df1[['Sample', 'Subtype-3', 'Binary', 'ER', 'PR', 'HER2']], 
                  left_on='Sample_ID', right_on='Sample', how='left')

print("="*60)
print("SNF Cluster Comparison with Original Subtypes")
print("="*60)

# Create cross-tabulation
if 'Subtype-3' in merged.columns:
    crosstab = pd.crosstab(merged['Cluster'], merged['Subtype-3'], margins=True)
    print("\nSNF Clusters vs Original Subtypes:")
    print(crosstab)
    
    # Calculate percentage within each SNF cluster
    crosstab_pct = pd.crosstab(merged['Cluster'], merged['Subtype-3'], normalize='index') * 100
    print("\nPercentage within each SNF cluster:")
    print(crosstab_pct.round(1))

# Check ER, PR, HER2 status for each cluster
print("\n" + "="*60)
print("Receptor Status by SNF Cluster")
print("="*60)

for receptor in ['ER', 'PR', 'HER2']:
    if receptor in merged.columns:
        print(f"\n{receptor} Status:")
        crosstab = pd.crosstab(merged['Cluster'], merged[receptor], margins=True)
        print(crosstab)

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: SNF Cluster sizes
cluster_counts = merged['Cluster'].value_counts().sort_index()
axes[0, 0].bar(cluster_counts.index, cluster_counts.values, 
               color=['#E41A1C', '#377EB8', '#4DAF4A'])
axes[0, 0].set_xlabel('SNF Cluster', fontsize=12)
axes[0, 0].set_ylabel('Number of Samples', fontsize=12)
axes[0, 0].set_title('SNF Cluster Distribution', fontsize=14, fontweight='bold')
for i, v in enumerate(cluster_counts.values):
    axes[0, 0].text(i, v + 10, str(v), ha='center', fontweight='bold')

# Plot 2: Original Subtype distribution
if 'Subtype-3' in merged.columns:
    subtype_counts = merged['Subtype-3'].value_counts()
    axes[0, 1].bar(range(len(subtype_counts)), subtype_counts.values,
                   color=sns.color_palette("Set2", len(subtype_counts)))
    axes[0, 1].set_xticks(range(len(subtype_counts)))
    axes[0, 1].set_xticklabels(subtype_counts.index, rotation=45, ha='right')
    axes[0, 1].set_xlabel('Original Subtype', fontsize=12)
    axes[0, 1].set_ylabel('Number of Samples', fontsize=12)
    axes[0, 1].set_title('Original Subtype Distribution', fontsize=14, fontweight='bold')

# Plot 3: Heatmap of SNF vs Original Subtypes
if 'Subtype-3' in merged.columns:
    crosstab_matrix = pd.crosstab(merged['Cluster'], merged['Subtype-3'])
    sns.heatmap(crosstab_matrix, annot=True, fmt='d', cmap='YlOrRd', 
                ax=axes[1, 0], cbar_kws={'label': 'Count'})
    axes[1, 0].set_xlabel('Original Subtype', fontsize=12)
    axes[1, 0].set_ylabel('SNF Cluster', fontsize=12)
    axes[1, 0].set_title('SNF Clusters vs Original Subtypes', fontsize=14, fontweight='bold')

# Plot 4: Receptor status heatmap
if all(col in merged.columns for col in ['ER', 'PR', 'HER2']):
    receptor_data = []
    for cluster in sorted(merged['Cluster'].unique()):
        cluster_data = merged[merged['Cluster'] == cluster]
        receptor_data.append([
            (cluster_data['ER'] == 'Positive').sum() / len(cluster_data) * 100,
            (cluster_data['PR'] == 'Positive').sum() / len(cluster_data) * 100,
            (cluster_data['HER2'] == 'Positive').sum() / len(cluster_data) * 100
        ])
    
    receptor_df = pd.DataFrame(receptor_data, 
                               columns=['ER+', 'PR+', 'HER2+'],
                               index=[f'Cluster {i}' for i in sorted(merged['Cluster'].unique())])
    
    sns.heatmap(receptor_df, annot=True, fmt='.1f', cmap='RdYlGn', 
                ax=axes[1, 1], cbar_kws={'label': '% Positive'}, vmin=0, vmax=100)
    axes[1, 1].set_xlabel('Receptor Status', fontsize=12)
    axes[1, 1].set_ylabel('SNF Cluster', fontsize=12)
    axes[1, 1].set_title('Receptor Positivity by SNF Cluster (%)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('snf_cluster_characterization.png', dpi=300, bbox_inches='tight')
print("\nSaved: snf_cluster_characterization.png")
plt.show()

# Save detailed comparison
comparison_summary = merged.groupby('Cluster').agg({
    'Sample_ID': 'count',
    'ER': lambda x: (x == 'Positive').sum() if 'ER' in merged.columns else 0,
    'PR': lambda x: (x == 'Positive').sum() if 'PR' in merged.columns else 0,
    'HER2': lambda x: (x == 'Positive').sum() if 'HER2' in merged.columns else 0
}).rename(columns={'Sample_ID': 'Total_Samples', 'ER': 'ER_Positive', 
                   'PR': 'PR_Positive', 'HER2': 'HER2_Positive'})

comparison_summary.to_csv('snf_cluster_characterization.csv')
print("Saved: snf_cluster_characterization.csv")

print("\n✅ Cluster characterization complete!")
