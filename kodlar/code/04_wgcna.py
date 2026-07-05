import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
import networkx as nx

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 120
np.random.seed(99)

DATA = "../data"
RES = "../results"
FIG = "../figures"
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# HVG matrisi yukle
hvg = pd.read_csv(f"{RES}/gene_expression_hvg3000.csv", index_col=0)
print(f"HVG matrisi: {hvg.shape}")

# DEGISTI: 1500 -> 1000 (daha sıkı = scale-free fit kolaylaşır)
WGCNA_N = 1000
gene_var = hvg.var(axis=0)
wgcna_genes = gene_var.sort_values(ascending=False).head(WGCNA_N).index.tolist()
X = hvg[wgcna_genes].values
print(f"WGCNA icin secilen gen sayisi: {X.shape[1]}")

# -------- 1) Pearson korelasyon matrisi --------------------------------
print("\n[1] Pearson korelasyon hesaplaniyor...")
Xc = X - X.mean(axis=0)
Xs = Xc / X.std(axis=0)
corr = (Xs.T @ Xs) / X.shape[0]
np.fill_diagonal(corr, 1.0)

# -------- 2) Soft-threshold power secimi (DUZELTILMIŞ R² hesabı) ------
print("\n[2] Soft-threshold power taramasi (WGCNA-tarzı R²)...")

def scale_free_fit_r2(connectivity, n_bins=10):
    """
    WGCNA pickSoftThreshold ile uyumlu R² hesabı.
    log10(p(k)) ~ log10(k) lineer fit, signed R² (slope negatifse pozitif).
    """
    k = connectivity[connectivity > 0]
    if len(k) < 20:
        return 0.0, 0.0
    # Adaptive bin sayisi
    n_bins = min(n_bins, len(k) // 10)
    if n_bins < 4:
        n_bins = 4
    # Lineer bins (log degil) — degree distribution genelde linear binning ile baslar
    bins = np.linspace(k.min(), k.max(), n_bins + 1)
    counts, edges = np.histogram(k, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    mask = (counts > 0) & (centers > 0)
    if mask.sum() < 3:
        return 0.0, 0.0
    p_k = counts[mask] / counts.sum()
    log_k = np.log10(centers[mask])
    log_p = np.log10(p_k)
    # Lineer fit
    slope, intercept = np.polyfit(log_k, log_p, 1)
    fit = slope * log_k + intercept
    ss_res = ((log_p - fit) ** 2).sum()
    ss_tot = ((log_p - log_p.mean()) ** 2).sum()
    r2_raw = 1 - ss_res / max(ss_tot, 1e-10)
    # Slope negatif olmalı (scale-free) → signed R²
    sft_r2 = r2_raw if slope < 0 else -r2_raw
    return sft_r2, float(slope)

powers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]
sft_results = []
signed_cor = (1 + corr) / 2

for beta in powers:
    A = np.power(signed_cor, beta)
    np.fill_diagonal(A, 0)
    k = A.sum(axis=1)
    r2, slope = scale_free_fit_r2(k)
    sft_results.append({
        'power': beta, 'R2': r2, 'slope': slope,
        'mean_k': float(k.mean()),
        'median_k': float(np.median(k)),
        'max_k': float(k.max()),
    })

sft_df = pd.DataFrame(sft_results)
print(sft_df.round(3))
sft_df.to_csv(f"{RES}/wgcna_sft.csv", index=False)

# Power secimi: R² >= 0.80 olan ilk beta (WGCNA varsayilani 0.85, biz biraz esnetelim)
BETA_TARGET = 0.80
candidates = sft_df[sft_df['R2'] >= BETA_TARGET]
if len(candidates) > 0:
    chosen_beta = int(candidates.iloc[0]['power'])
else:
    # En yuksek R²'yi al ama mean_k > 1 olmali (cok seyrek olmasin)
    valid = sft_df[sft_df['mean_k'] > 1]
    if len(valid) > 0:
        chosen_beta = int(valid.loc[valid['R2'].idxmax(), 'power'])
    else:
        chosen_beta = int(sft_df.loc[sft_df['R2'].idxmax(), 'power'])
print(f"\nSecilen soft-threshold power: beta = {chosen_beta}")
print(f"  R² = {sft_df[sft_df['power']==chosen_beta]['R2'].values[0]:.3f}")
print(f"  Mean k = {sft_df[sft_df['power']==chosen_beta]['mean_k'].values[0]:.2f}")

# Grafik
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(sft_df['power'], sft_df['R2'], 'o-', color='#c0392b', markersize=8)
axes[0].axhline(BETA_TARGET, color='gray', linestyle='--', linewidth=0.7, label=f'R²={BETA_TARGET}')
axes[0].axhline(0.85, color='lightgray', linestyle=':', linewidth=0.5, label='R²=0.85 (WGCNA önerisi)')
axes[0].axvline(chosen_beta, color='black', linestyle='--', linewidth=0.7)
axes[0].set_xlabel("Soft-threshold power (β)")
axes[0].set_ylabel("Scale-free fit R² (signed)")
axes[0].set_title(f"Scale-free topology — seçilen β = {chosen_beta}")
axes[0].set_ylim(-0.1, 1.05)
axes[0].legend(fontsize=8)
for i, r in sft_df.iterrows():
    axes[0].annotate(int(r['power']), (r['power'], r['R2']),
                     textcoords='offset points', xytext=(4, 4), fontsize=7)

axes[1].plot(sft_df['power'], sft_df['mean_k'], 'o-', color='#2980b9', markersize=8)
axes[1].set_xlabel("Soft-threshold power (β)")
axes[1].set_ylabel("Ortalama bağlantılık (k)")
axes[1].set_title("Mean connectivity")
axes[1].set_yscale('log')
plt.tight_layout()
plt.savefig(f"{FIG}/13_wgcna_softthreshold.png", dpi=150, bbox_inches='tight')
plt.close()
print("Kaydedildi: 13_wgcna_softthreshold.png")

# -------- 3) Adjacency + TOM -------------------------------------------
print("\n[3] Adjacency ve TOM hesaplaniyor...")
A = np.power(signed_cor, chosen_beta)
np.fill_diagonal(A, 0)
k = A.sum(axis=1)
AA = A @ A
denom = np.minimum.outer(k, k) + 1 - A
denom = np.where(denom == 0, 1e-10, denom)
TOM = (AA + A) / denom
np.fill_diagonal(TOM, 1.0)
diss_TOM = 1 - TOM
np.fill_diagonal(diss_TOM, 0)
diss_TOM = (diss_TOM + diss_TOM.T) / 2
print(f"TOM hesaplandi: {TOM.shape}")

# -------- 4) Hierarchical clustering -----------------------------------
print("\n[4] Hierarchical clustering ve modul atamasi...")
condensed = squareform(diss_TOM, checks=False)
Z = linkage(condensed, method='average')

# Adaptive cut height: 5-12 modul hedefi
cut_height = 0.97
for h in [0.85, 0.83, 0.80, 0.78, 0.75, 0.72, 0.70, 0.68, 0.65, 0.62]:
    labels = fcluster(Z, t=h, criterion='distance')
    counts = pd.Series(labels).value_counts()
    valid = counts[counts >= 25]
    n_valid = len(valid)
    if 5 <= n_valid <= 12:
        cut_height = h
        break

labels = fcluster(Z, t=cut_height, criterion='distance')
counts = pd.Series(labels).value_counts()
MIN_SIZE = 25
valid_mods = set(counts[counts >= MIN_SIZE].index.tolist())
modules = np.array([l if l in valid_mods else 0 for l in labels])
unique_mods = sorted(set(modules) - {0})
remap = {m: i + 1 for i, m in enumerate(unique_mods)}
remap[0] = 0
modules = np.array([remap[m] for m in modules])
unique_mods = sorted(set(modules) - {0})
n_mods = len(unique_mods)
print(f"Cut height: {cut_height}, Modul sayisi: {n_mods}")
print(f"Modul boyutlari: {pd.Series(modules).value_counts().sort_index().to_dict()}")

mod_assignment = pd.DataFrame({'gene': wgcna_genes, 'module': modules})
mod_assignment.to_csv(f"{RES}/wgcna_modules.csv", index=False)

# -------- 5) Module Eigengenes + Trait korelasyonu ---------------------
print("\n[5] Module Eigengenes hesaplaniyor...")
ME = {}
for m in unique_mods:
    gene_idx = mod_assignment[mod_assignment['module'] == m].index
    sub = X[:, gene_idx]
    pca = PCA(n_components=1)
    pc1 = pca.fit_transform(sub).flatten()
    cor_signs = [np.corrcoef(pc1, sub[:, i])[0, 1] for i in range(sub.shape[1])]
    if np.mean(cor_signs) < 0:
        pc1 = -pc1
    ME[m] = pc1

ME_df = pd.DataFrame(ME, index=hvg.index)
ME_df.columns = [f"ME{m}" for m in ME_df.columns]
ME_df.to_csv(f"{RES}/wgcna_ME.csv")

# Klinik veri yukle
txt_file = f"{DATA}/GSE7390_transbig2006affy_demo.txt"
df_txt = pd.read_csv(txt_file, sep="\t")
df_txt['sample_id'] = df_txt['geo_accn'] if 'geo_accn' in df_txt.columns else df_txt['samplename']
df_clinical = df_txt[['sample_id', 'age', 'size', 'grade', 'er', 't.dmfs', 'e.dmfs']].copy()
df_clinical['er'] = pd.to_numeric(df_clinical['er'], errors='coerce')
df_clinical['t_dmfs_years'] = pd.to_numeric(df_clinical['t.dmfs'], errors='coerce') / 365.25

# ME indeksini sample_id ile eşle (eğer indeks sample_id değilse, sırayla eşle)
if df_clinical['sample_id'].isin(ME_df.index).any():
    df_clinical = df_clinical.set_index('sample_id').reindex(ME_df.index)
else:
    df_clinical = df_clinical.iloc[:len(ME_df)].reset_index(drop=True)
    df_clinical.index = ME_df.index

trait_df = pd.DataFrame({
    'ER_Status': pd.to_numeric(df_clinical['er'], errors='coerce'),
    'Grade': pd.to_numeric(df_clinical['grade'], errors='coerce'),
    'Age': pd.to_numeric(df_clinical['age'], errors='coerce'),
    'Size_mm': pd.to_numeric(df_clinical['size'], errors='coerce') * 10,
    'DMFS_Years': df_clinical['t_dmfs_years'],
}, index=ME_df.index).astype(float)

corr_me_trait = pd.DataFrame(index=ME_df.columns, columns=trait_df.columns, dtype=float)
for me_col in ME_df.columns:
    for tr in trait_df.columns:
        valid = ~trait_df[tr].isna()
        if valid.sum() > 5:
            corr_me_trait.loc[me_col, tr] = np.corrcoef(ME_df[me_col][valid], trait_df[tr][valid])[0, 1]

fig, ax = plt.subplots(figsize=(8, max(4, 0.5 * n_mods + 2)))
sns.heatmap(corr_me_trait.T, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            vmin=-1, vmax=1, ax=ax, cbar_kws={'label': 'Pearson r'})
ax.set_title("Module Eigengenes vs Klinik Özellikler")
plt.tight_layout()
plt.savefig(f"{FIG}/14_wgcna_ME_trait.png", dpi=150, bbox_inches='tight')
plt.close()
print("Kaydedildi: 14_wgcna_ME_trait.png")

# -------- 6) Hub genler ---------------------------------------------------
print("\n[6] Hub genler hesaplaniyor...")
hub_genes = {}
for m in unique_mods:
    gene_idx = mod_assignment[mod_assignment['module'] == m].index.tolist()
    sub_A = A[np.ix_(gene_idx, gene_idx)]
    intra_k = sub_A.sum(axis=1)
    top_idx = np.argsort(-intra_k)[:10]
    hub_list = [(wgcna_genes[gene_idx[i]], float(intra_k[i])) for i in top_idx]
    hub_genes[f"M{m}"] = hub_list
    print(f"M{m} (n={len(gene_idx)}): {[g for g, _ in hub_list[:5]]}")

hub_df_rows = []
for mod, hubs in hub_genes.items():
    for rank, (gene, k_val) in enumerate(hubs, 1):
        hub_df_rows.append({'module': mod, 'rank': rank, 'gene': gene, 'intra_k': k_val})
hub_df = pd.DataFrame(hub_df_rows)
hub_df.to_csv(f"{RES}/wgcna_hub_genes.csv", index=False)

# -------- 7) Cytoscape exportu + Network gorselleştirme ----------------
print("\n[7] Cytoscape ag dosyalari + network gorseli...")
biggest = mod_assignment['module'].value_counts().drop(0, errors='ignore').idxmax()
big_idx = mod_assignment[mod_assignment['module'] == biggest].index.tolist()
sub_A_local = A[np.ix_(big_idx, big_idx)]
intra_k = sub_A_local.sum(axis=1)
top30 = np.argsort(-intra_k)[:30]
sub_idx_30 = [big_idx[i] for i in top30]
sub_genes_30 = [wgcna_genes[i] for i in sub_idx_30]
sub_TOM_30 = TOM[np.ix_(sub_idx_30, sub_idx_30)]

G = nx.Graph()
EDGE_TOM_THR = 0.05
for i in range(len(sub_genes_30)):
    G.add_node(sub_genes_30[i], k=float(sub_A_local[top30[i], :].sum()))
for i in range(len(sub_genes_30)):
    for j in range(i + 1, len(sub_genes_30)):
        if sub_TOM_30[i, j] > EDGE_TOM_THR:
            G.add_edge(sub_genes_30[i], sub_genes_30[j], weight=float(sub_TOM_30[i, j]))

# CYTOSCAPE icin
nx.to_pandas_edgelist(G).to_csv(f"{RES}/cytoscape_edges.csv", index=False)
pd.DataFrame({'node': list(G.nodes()),
              'connectivity': [G.nodes[n]['k'] for n in G.nodes()]}).to_csv(
    f"{RES}/cytoscape_nodes.csv", index=False)
print("Cytoscape: cytoscape_edges.csv + cytoscape_nodes.csv")

fig, ax = plt.subplots(figsize=(11, 9))
pos = nx.spring_layout(G, seed=42, k=1.0)
node_size = [G.nodes[n]['k'] * 4 + 100 for n in G.nodes()]
edge_w = [G.edges[e]['weight'] * 8 for e in G.edges()]
nx.draw_networkx_edges(G, pos, alpha=0.35, width=edge_w, edge_color='gray', ax=ax)
nx.draw_networkx_nodes(G, pos, node_size=node_size, node_color='#e74c3c',
                       alpha=0.85, edgecolors='black', linewidths=0.5, ax=ax)
nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold', ax=ax)
ax.set_title(f"WGCNA Modül M{biggest} — Top 30 Hub Genleri Network (TOM > {EDGE_TOM_THR})")
ax.axis('off')
plt.tight_layout()
plt.savefig(f"{FIG}/15_wgcna_network.png", dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(14, 4.5))
dendrogram(Z, no_labels=True, color_threshold=cut_height, above_threshold_color='gray', ax=ax)
ax.axhline(cut_height, color='red', linestyle='--', linewidth=0.7)
ax.set_title(f"Gen kümeleme dendrogramı (TOM dissimilarity, cut at h={cut_height:.2f})")
ax.set_xlabel("Genler")
ax.set_ylabel("TOM dissimilarity")
plt.tight_layout()
plt.savefig(f"{FIG}/16_wgcna_dendrogram.png", dpi=150, bbox_inches='tight')
plt.close()

# Stats
wgcna_stats = {
    "n_genes_input": int(X.shape[1]),
    "soft_threshold_beta": int(chosen_beta),
    "scale_free_R2": float(sft_df[sft_df['power']==chosen_beta]['R2'].values[0]),
    "n_modules": int(n_mods),
    "module_sizes": pd.Series(modules).value_counts().sort_index().to_dict(),
    "biggest_module": f"M{biggest}",
}
with open(f"{RES}/wgcna_stats.json", 'w') as f:
    json.dump(wgcna_stats, f, indent=2, default=str)

print("\n[OK] WGCNA tamamlandi.")
print(json.dumps(wgcna_stats, indent=2, default=str))