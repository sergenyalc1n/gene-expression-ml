import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(99)
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 120

DATA = "../data"
RES = "../results"
FIG = "../figures"
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# 1. RMA verisini oku
try:
    df_rma = pd.read_csv(f"{DATA}/rma_normalized_expression.csv", index_col=0)
except FileNotFoundError:
    print("HATA: 'rma_normalized_expression.csv' bulunamadi!")
    sys.exit(1)

# RMA'daki sütun isimlerini temizle (.cel.gz veya .CEL.gz fark etmeksizin GSM bırakır)
df_rma.columns = df_rma.columns.str.upper().str.replace(".CEL.GZ", "", regex=False).str.replace(".CEL", "", regex=False)

# 2. Direkt TXT dosyasını oku 
txt_file = f"{DATA}/GSE7390_transbig2006affy_demo.txt"
if not os.path.exists(txt_file):
    print(f"HATA: {txt_file} bulunamadı!")
    sys.exit(1)

df_txt = pd.read_csv(txt_file, sep="\t")

# geo_accn kullanıyoruz çünkü dosyalar GSM adıyla inmiş
df_clinical = df_txt[['geo_accn', 'er']].copy()
df_clinical.columns = ['sample_id', 'er']

# ER kolonunu sayısala çevir
df_clinical['er'] = df_clinical['er'].replace({'pos': 1, 'neg': 0, 'ER+': 1, 'ER-': 0, '1': 1, '0': 0})
df_clinical['er'] = pd.to_numeric(df_clinical['er'], errors='coerce')

# 3. Ortakları bul
common_samples = [s for s in df_rma.columns if s in df_clinical['sample_id'].values]

if len(common_samples) == 0:
    print("\nCRITICAL HATA: İsimler hala uyuşmadı!")
    sys.exit(1)

df_rma = df_rma[common_samples]
df_clinical = df_clinical.set_index('sample_id').loc[common_samples].reset_index()
y_er = df_clinical['er'].values.astype(int)

probe_ids = df_rma.index.tolist()
print(f"\n[BAŞARILI] İfade matrisi eşleşti: {df_rma.shape[1]} örnek, {df_rma.shape[0]} probe.")
print(f"ER+ sayısı: {(y_er==1).sum()}, ER- sayısı: {(y_er==0).sum()}")

# 4. Anotasyon
try:
    ann = pd.read_csv(f"{DATA}/annot.csv")
    ann = ann[['probe', 'HUGO.gene.symbol', 'EntrezGene.ID']].dropna(subset=['HUGO.gene.symbol'])
    ann.columns = ['probe', 'symbol', 'entrez']
    ann = ann.set_index('probe')
    print(f"Annotasyon yüklendi: {ann.shape} geçerli eşleşme.")
except FileNotFoundError:
    print("HATA: annot.csv bulunamadı!")
    sys.exit(1)

# 2) Probe -> Gen Sembolu (Anotasyon)
print("\n" + "=" * 60)
print("2) Anotasyon: probe -> gen sembolu (maks ifade)")
print("=" * 60)
expr_df = df_rma.join(ann[['symbol']], how='inner')
print(f"Anote edilmiş ortak probe sayısı: {len(expr_df)}")

expr_df['mean_expr'] = expr_df.drop(columns=['symbol']).mean(axis=1)
expr_df = expr_df.sort_values('mean_expr', ascending=False)
expr_df = expr_df.drop_duplicates(subset=['symbol'], keep='first')
expr_df = expr_df.set_index('symbol').drop(columns=['mean_expr'])
print(f"Gen seviyesi (probe collapsing sonrası): {expr_df.shape[0]} benzersiz gen.")

gene_mat = expr_df.T  
sample_ids = gene_mat.index.tolist()
print(f"Final Sample-Gene matrisi boyutu: {gene_mat.shape}")

# 3) Normalizasyon Oncesi/Sonrasi Karsilastirmasi
print("\n" + "=" * 60)
print("3) Normalizasyon öncesi/sonrası gerçek karşılaştırması")
print("=" * 60)

try:
    raw_df = pd.read_csv(f"{DATA}/raw_expression.csv", index_col=0)
    # Ham verinin kolonlarını da büyük/küçük harf dinlemeden GSM formatına getir
    raw_df.columns = raw_df.columns.str.upper().str.replace(".CEL.GZ", "", regex=False).str.replace(".CEL", "", regex=False)
    raw_df = raw_df[sample_ids]
except FileNotFoundError:
    print("HATA: 'raw_expression.csv' bulunamadi!")
    sys.exit(1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
n_samples_to_plot = min(30, gene_mat.shape[0])

data_pre = [raw_df[sample_ids[i]].dropna().values for i in range(n_samples_to_plot)]
bp1 = axes[0].boxplot(data_pre, showfliers=False, patch_artist=True)
for patch in bp1['boxes']:
    patch.set_facecolor('#e07b91')
axes[0].set_title("Normalizasyon Öncesi (Ham Veri)")
axes[0].set_xlabel("Örnekler")
axes[0].set_ylabel("log2 ifade")
axes[0].set_xticks([])

data_post = [gene_mat.values[i, :] for i in range(n_samples_to_plot)]
bp2 = axes[1].boxplot(data_post, showfliers=False, patch_artist=True)
for patch in bp2['boxes']:
    patch.set_facecolor('#7bc4a4')
axes[1].set_title("RMA Normalizasyon Sonrası")
axes[1].set_xlabel("Örnekler")
axes[1].set_ylabel("log2 ifade")
axes[1].set_xticks([])

plt.tight_layout()
plt.savefig(f"{FIG}/01_normalization_boxplot.png", dpi=150, bbox_inches='tight')
plt.close()
print("Kaydedildi: 01_normalization_boxplot.png")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for i in range(min(15, n_samples_to_plot)):
    sorted_pre = np.sort(raw_df[sample_ids[i]].dropna().values)
    axes[0].plot(sorted_pre, np.linspace(0, 1, len(sorted_pre)), color='#e07b91', alpha=0.4, linewidth=0.7)
    
    sorted_post = np.sort(gene_mat.values[i, :])
    axes[1].plot(sorted_post, np.linspace(0, 1, len(sorted_post)), color='#7bc4a4', alpha=0.4, linewidth=0.7)

axes[0].set_title("Normalizasyon Öncesi (CDF)")
axes[0].set_xlabel("log2 ifade"); axes[0].set_ylabel("Kümülatif fraksiyon")

axes[1].set_title("RMA Normalizasyon Sonrası (CDF)")
axes[1].set_xlabel("log2 ifade"); axes[1].set_ylabel("Kümülatif fraksiyon")

plt.tight_layout()
plt.savefig(f"{FIG}/02_normalization_density.png", dpi=150, bbox_inches='tight')
plt.close()
print("Kaydedildi: 02_normalization_density.png")

# 4) Highly Variable Genes (HVG) -- Top-3000 
print("\n" + "=" * 60)
print("4) HVG seçimi (Top-3000)")
print("=" * 60)
gene_var = gene_mat.var(axis=0)
gene_mean = gene_mat.mean(axis=0)
TOP_K = 3000
top_var_genes = gene_var.sort_values(ascending=False).head(TOP_K).index.tolist()
gene_mat_hvg = gene_mat[top_var_genes]
print(f"HVG: {len(top_var_genes)} gen secildi (variance siralamasinda Top-{TOP_K})")

fig, ax = plt.subplots(figsize=(7, 5))
sel = np.isin(gene_var.index, top_var_genes)
ax.scatter(gene_mean[~sel], gene_var[~sel], s=2, c='lightgray', alpha=0.4, label='Diger genler')
ax.scatter(gene_mean[sel], gene_var[sel], s=4, c='#c0392b', alpha=0.7, label=f'Top-{TOP_K} HVG')
ax.set_xlabel("Ortalama log2 ifade")
ax.set_ylabel("Varyans")
ax.set_title("Mean-Variance: HVG secimi")
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIG}/03_mean_variance_hvg.png", dpi=150, bbox_inches='tight')
plt.close()
print("Kaydedildi: 03_mean_variance_hvg.png")

#  5) PCA - ER+/ER- ayrismasi 
print("\n" + "=" * 60)
print("5) PCA gorsellestirmesi")
print("=" * 60)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

Xs = StandardScaler().fit_transform(gene_mat_hvg.values)
pca = PCA(n_components=2)
PC = pca.fit_transform(Xs)
fig, ax = plt.subplots(figsize=(7, 5.5))
colors = {0: '#c0392b', 1: '#2980b9'}
labels = {0: 'ER-', 1: 'ER+'}
for k in [0, 1]:
    m = y_er == k
    ax.scatter(PC[m, 0], PC[m, 1], c=colors[k], label=labels[k], s=30, alpha=0.7, edgecolor='white', linewidth=0.5)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
ax.set_title("PCA (HVG=3000) - ER+ vs ER-")
ax.legend()
plt.tight_layout()
plt.savefig(f"{FIG}/04_pca_er_status.png", dpi=150, bbox_inches='tight')
plt.close()
print("Kaydedildi: 04_pca_er_status.png")
print(f"PC1 varyans: {pca.explained_variance_ratio_[0]*100:.1f}%, PC2: {pca.explained_variance_ratio_[1]*100:.1f}%")

# 6) Ciktilari kaydet 
print("\n" + "=" * 60)
print("6) Ciktilar kaydediliyor")
print("=" * 60)
gene_mat.to_csv(f"{RES}/gene_expression_symbol.csv")
gene_mat_hvg.to_csv(f"{RES}/gene_expression_hvg3000.csv")
pd.DataFrame({'sample_id': sample_ids, 'er': y_er}).to_csv(f"{RES}/sample_er.csv", index=False)

stats_pre = {
    "n_samples": int(gene_mat.shape[0]),
    "n_genes_total": int(gene_mat.shape[1]),
    "n_genes_hvg": int(gene_mat_hvg.shape[1]),
    "n_er_pos": int((y_er == 1).sum()),
    "n_er_neg": int((y_er == 0).sum()),
    "pc1_var_pct": float(pca.explained_variance_ratio_[0] * 100),
    "pc2_var_pct": float(pca.explained_variance_ratio_[1] * 100),
}
with open(f"{RES}/preprocess_stats.json", 'w') as f:
    json.dump(stats_pre, f, indent=2)
print("\n[OK] Gerçek veri seti ön işleme adımı başarıyla tamamlandı.")