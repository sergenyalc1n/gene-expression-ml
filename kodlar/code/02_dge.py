import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 120

DATA = "../data"
RES = "../results"
FIG = "../figures"
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# Veri yukle
expr = pd.read_csv(f"{RES}/gene_expression_symbol.csv", index_col=0)
meta = pd.read_csv(f"{RES}/sample_er.csv")

# Örneklerin birebir eşleştiğinden emin olmak için index hizalaması
expr = expr.loc[meta['sample_id']]
y_er = meta['er'].values  # 1=ER+, 0=ER-

print(f"Ifade matrisi: {expr.shape}")
print(f"ER+: {(y_er==1).sum()}, ER-: {(y_er==0).sum()}")

# -------- Welch's t-test (her gen icin) ----------------------------------
print("\n[INFO] Welch t-test, her gen icin (ER+ vs ER-)...")
mat = expr.values  # sample x gene
genes = expr.columns.tolist()
m_pos = mat[y_er == 1, :]
m_neg = mat[y_er == 0, :]

# Hizli vektorel t-test (Welch)
mean_pos = m_pos.mean(axis=0)
mean_neg = m_neg.mean(axis=0)
var_pos = m_pos.var(axis=0, ddof=1)
var_neg = m_neg.var(axis=0, ddof=1)
n_pos, n_neg = m_pos.shape[0], m_neg.shape[0]

se = np.sqrt(var_pos / n_pos + var_neg / n_neg)
se[se == 0] = 1e-12
t_stat = (mean_pos - mean_neg) / se

# Welch-Satterthwaite df
df_num = (var_pos / n_pos + var_neg / n_neg) ** 2
df_den = (var_pos / n_pos) ** 2 / (n_pos - 1) + (var_neg / n_neg) ** 2 / (n_neg - 1)
df_den[df_den == 0] = 1e-12
df_w = df_num / df_den

p_values = 2 * stats.t.sf(np.abs(t_stat), df_w)

# log2 fold change: ER+ - ER- (Veri zaten log2 RMA formatında olduğu için direkt fark alınır)
logfc = mean_pos - mean_neg

# BH duzeltme
reject, p_adj, _, _ = multipletests(p_values, alpha=0.05, method='fdr_bh')

dge = pd.DataFrame({
    'gene': genes,
    'logfc_ERpos_vs_ERneg': logfc,
    'mean_ERpos': mean_pos,
    'mean_ERneg': mean_neg,
    'p_value': p_values,
    'p_adj_BH': p_adj,
    'significant': reject,
})

dge['abs_logfc'] = dge['logfc_ERpos_vs_ERneg'].abs()
dge = dge.sort_values(by=['abs_logfc', 'p_adj_BH'], ascending=[False, True]).drop(columns=['abs_logfc'])

# Up/Down regulated (ER+ ↑ vs ER-)
LFC_THR = 1.0
PADJ_THR = 0.05
dge['direction'] = np.where(
    (dge['p_adj_BH'] < PADJ_THR) & (dge['logfc_ERpos_vs_ERneg'] > LFC_THR), 'up',
    np.where((dge['p_adj_BH'] < PADJ_THR) & (dge['logfc_ERpos_vs_ERneg'] < -LFC_THR), 'down', 'ns'))

n_up = (dge['direction'] == 'up').sum()
n_down = (dge['direction'] == 'down').sum()
print(f"Up-regulated (ER+ vs ER-, |LFC|>{LFC_THR}, padj<{PADJ_THR}): {n_up}")
print(f"Down-regulated: {n_down}")

dge.to_csv(f"{RES}/dge_results.csv", index=False)
print(f"DGE tablosu kaydedildi: dge_results.csv")

# -------- Top-5 up / down ------------------------------------------------
top_up = dge[dge['direction'] == 'up'].sort_values('logfc_ERpos_vs_ERneg', ascending=False).head(5)
top_down = dge[dge['direction'] == 'down'].sort_values('logfc_ERpos_vs_ERneg', ascending=True).head(5)

print("\n[Top-5 Up]")
print(top_up[['gene', 'logfc_ERpos_vs_ERneg', 'p_adj_BH']].to_string(index=False))
print("\n[Top-5 Down]")
print(top_down[['gene', 'logfc_ERpos_vs_ERneg', 'p_adj_BH']].to_string(index=False))

# -------- Volcano plot ---------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 6))
colors = []
for d in dge['direction']:
    if d == 'up': colors.append('#c0392b')
    elif d == 'down': colors.append('#2980b9')
    else: colors.append('#cccccc')

ax.scatter(dge['logfc_ERpos_vs_ERneg'], -np.log10(dge['p_adj_BH'] + 1e-300),
           c=colors, s=4, alpha=0.6)
ax.axhline(-np.log10(PADJ_THR), color='black', linestyle='--', linewidth=0.7)
ax.axvline(LFC_THR, color='black', linestyle='--', linewidth=0.7)
ax.axvline(-LFC_THR, color='black', linestyle='--', linewidth=0.7)

# Top genleri etiketle
for _, r in pd.concat([top_up, top_down]).iterrows():
    ax.annotate(r['gene'], (r['logfc_ERpos_vs_ERneg'], -np.log10(r['p_adj_BH'] + 1e-300)),
                fontsize=8, ha='center', xytext=(0, 5), textcoords='offset points')

ax.set_xlabel("log2 FoldChange (ER+ vs ER-)")
ax.set_ylabel("-log10(p_adj BH)")
ax.set_title(f"Volcano Plot | Up: {n_up} | Down: {n_down}")
plt.tight_layout()
plt.savefig(f"{FIG}/05_volcano.png", dpi=150, bbox_inches='tight')
plt.close()
print("Kaydedildi: 05_volcano.png")

# -------- Top-5 Up/Down icin Boxplot + violin ---------------------------
def boxplot_top(genes_list, title, fname):
    if not genes_list: return
    n = len(genes_list)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 4.2))
    if n == 1: axes = [axes]
    
    for i, g in enumerate(genes_list):
        expr_g = expr[g].values
        df_g = pd.DataFrame({
            'expr': expr_g,
            'group': ['ER+' if y == 1 else 'ER-' for y in y_er]
        })
        sns.boxplot(data=df_g, x='group', y='expr', ax=axes[i],
                    palette={'ER+': '#2980b9', 'ER-': '#c0392b'},
                    showfliers=False, width=0.55)
        sns.stripplot(data=df_g, x='group', y='expr', ax=axes[i], color='black',
                      size=2, alpha=0.4, jitter=True)
        
        # Mann-Whitney U test istatistikleri
        u_stat, u_p = stats.mannwhitneyu(expr_g[y_er == 1], expr_g[y_er == 0], alternative='two-sided')
        
        y_max = df_g['expr'].max()
        y_min = df_g['expr'].min()
        y_rng = y_max - y_min
        axes[i].plot([0, 0, 1, 1], [y_max + 0.05 * y_rng, y_max + 0.10 * y_rng,
                                      y_max + 0.10 * y_rng, y_max + 0.05 * y_rng],
                     color='black', linewidth=1)
        
        p_text = "p < 1e-10" if u_p < 1e-10 else f"p = {u_p:.2e}"
        axes[i].text(0.5, y_max + 0.13 * y_rng, p_text, ha='center', fontsize=8.5)
        axes[i].set_title(g, fontsize=11, weight='bold')
        axes[i].set_xlabel("")
        if i == 0: axes[i].set_ylabel("log2 ifade")
        else: axes[i].set_ylabel("")
        
    plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{FIG}/{fname}", dpi=150, bbox_inches='tight')
    plt.close()

boxplot_top(top_up['gene'].tolist(), "Top-5 Up-Regulated genler (ER+ vs ER-)", "06_boxplot_top5_up.png")
boxplot_top(top_down['gene'].tolist(), "Top-5 Down-Regulated genler (ER+ vs ER-)", "07_boxplot_top5_down.png")
print("Kaydedildi: 06,07_boxplot_top5_{up,down}.png")

# Violin plot
def violin_top(genes_list, title, fname):
    if not genes_list: return
    n = len(genes_list)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 4.2))
    if n == 1: axes = [axes]
    
    for i, g in enumerate(genes_list):
        df_g = pd.DataFrame({
            'expr': expr[g].values,
            'group': ['ER+' if y == 1 else 'ER-' for y in y_er]
        })
        sns.violinplot(data=df_g, x='group', y='expr', ax=axes[i],
                       palette={'ER+': '#2980b9', 'ER-': '#c0392b'},
                       cut=0, inner='quartile')
        axes[i].set_title(g, fontsize=11, weight='bold')
        axes[i].set_xlabel("")
        if i == 0: axes[i].set_ylabel("log2 ifade")
        else: axes[i].set_ylabel("")
        
    plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{FIG}/{fname}", dpi=150, bbox_inches='tight')
    plt.close()

violin_top(top_up['gene'].tolist(), "Top-5 Up-Regulated - Violin", "08_violin_top5_up.png")
violin_top(top_down['gene'].tolist(), "Top-5 Down-Regulated - Violin", "09_violin_top5_down.png")
print("Kaydedildi: 08,09_violin_top5_{up,down}.png")

# Stats kaydet
stats_dge = {
    "logfc_threshold": LFC_THR,
    "padj_threshold": PADJ_THR,
    "n_up_regulated": int(n_up),
    "n_down_regulated": int(n_down),
    "n_total_significant": int(n_up + n_down),
    "top5_up": top_up['gene'].tolist(),
    "top5_down": top_down['gene'].tolist(),
}
with open(f"{RES}/dge_stats.json", 'w') as f:
    json.dump(stats_dge, f, indent=2)
