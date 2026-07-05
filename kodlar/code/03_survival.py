import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 120

DATA = "../data"
RES = "../results"
FIG = "../figures"
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# -------- 1) Veri Yükleme ve Hazırlık ------------------------------------
print("=" * 60)
print("1) İfade Matrisi ve Klinik Survival Verisi Yükleniyor...")
print("=" * 60)

expr = pd.read_csv(f"{RES}/gene_expression_symbol.csv", index_col=0)
dge = pd.read_csv(f"{RES}/dge_results.csv")

# Klinik veriyi orijinal TXT dosyasından çekiyoruz (Survival verileri burada)
txt_file = f"{DATA}/GSE7390_transbig2006affy_demo.txt"
if not os.path.exists(txt_file):
    print(f"HATA: {txt_file} bulunamadı!")
    sys.exit(1)

df_txt = pd.read_csv(txt_file, sep="\t")

# İhtiyacımız olan klinik kolonları seçiyoruz
df_clinical = df_txt[['geo_accn', 'age', 'size', 'grade', 'er', 't.dmfs', 'e.dmfs']].copy()
df_clinical.columns = ['sample_id', 'age', 'size', 'grade', 'er', 't_dmfs_days', 'e_dmfs']

# ER'yi numeric yap
df_clinical['er'] = df_clinical['er'].replace({'pos': 1, 'neg': 0, 'ER+': 1, 'ER-': 0, '1': 1, '0': 0})
# Gün cinsinden olan survival süresini yıla çevir
df_clinical['t_dmfs_years'] = df_clinical['t_dmfs_days'] / 365.25

# Hepsini sayısal formata zorla ve eksik veri olan hastaları düşür
cols_to_num = ['age', 'size', 'grade', 'er', 't_dmfs_years', 'e_dmfs']
for col in cols_to_num:
    df_clinical[col] = pd.to_numeric(df_clinical[col], errors='coerce')
df_clinical = df_clinical.dropna()

# İfade matrisi ile ortak hastaları bul
common_samples = [s for s in expr.index if s in df_clinical['sample_id'].values]
expr = expr.loc[common_samples]
df = df_clinical.set_index('sample_id').loc[common_samples]

print(f"Survival analizi için hazır hasta sayısı: {len(df)}")

# -------- 2) Top-5 Up/Down Genleri Seçme ---------------------------------
top_up = dge[dge['direction'] == 'up'].sort_values('logfc_ERpos_vs_ERneg', ascending=False).head(5)['gene'].tolist()
top_down = dge[dge['direction'] == 'down'].sort_values('logfc_ERpos_vs_ERneg', ascending=True).head(5)['gene'].tolist()
selected_genes = top_up + top_down

print(f"\nSeçilen Top-5 Up Genler: {top_up}")
print(f"Seçilen Top-5 Down Genler: {top_down}")

# -------- 3) Kaplan-Meier Analizleri (Top-5 Genler) ----------------------
print("\n[INFO] Kaplan-Meier Grafikleri Çiziliyor...")
km_results = []
fig, axes = plt.subplots(2, 5, figsize=(22, 9))
axes = axes.flatten()

for i, gene in enumerate(selected_genes):
    if gene not in expr.columns:
        axes[i].set_axis_off()
        continue
        
    # Hastaları o genin median ifadesine göre High ve Low olarak ikiye ayır
    e = expr[gene].values
    med = np.median(e)
    grp = np.where(e >= med, 'High', 'Low')
    
    mh = grp == 'High'
    ml = grp == 'Low'
    
    kmf_h = KaplanMeierFitter()
    kmf_l = KaplanMeierFitter()
    
    kmf_h.fit(df.loc[mh, 't_dmfs_years'], df.loc[mh, 'e_dmfs'], label=f'Yüksek (n={mh.sum()})')
    kmf_l.fit(df.loc[ml, 't_dmfs_years'], df.loc[ml, 'e_dmfs'], label=f'Düşük (n={ml.sum()})')
    
    kmf_h.plot_survival_function(ax=axes[i], ci_show=True, color='#c0392b')
    kmf_l.plot_survival_function(ax=axes[i], ci_show=True, color='#2980b9')
    
    # Log-rank testi
    lr = logrank_test(df.loc[mh, 't_dmfs_years'], df.loc[ml, 't_dmfs_years'],
                      df.loc[mh, 'e_dmfs'], df.loc[ml, 'e_dmfs'])
    
    axes[i].set_title(f"{gene} (log-rank p={lr.p_value:.3g})", fontsize=11, weight='bold')
    axes[i].set_xlabel("Zaman (Yıl)")
    axes[i].set_ylabel("Uzak Metastazsız Sağkalım (DMFS)")
    axes[i].set_ylim(0, 1.02)
    axes[i].legend(loc='lower left', fontsize=9)
    
    km_results.append({'gene': gene, 'logrank_p': lr.p_value, 'group': 'up' if gene in top_up else 'down'})

plt.suptitle("Kaplan-Meier DMFS - Top-5 Up / Top-5 Down Genler", fontsize=16, weight='bold')
plt.tight_layout()
plt.savefig(f"{FIG}/10_km_top_genes.png", dpi=150, bbox_inches='tight')
plt.close()
print("Kaydedildi: 10_km_top_genes.png")

print("\n[INFO] ER Durumu için Kaplan-Meier Çiziliyor...")
fig, ax = plt.subplots(figsize=(7, 5))

for er_val, lbl, c in [(1, 'ER+ (Pozitif)', '#2980b9'), (0, 'ER- (Negatif)', '#c0392b')]:
    sub = df[df['er'] == er_val]
    kmf = KaplanMeierFitter()
    kmf.fit(sub['t_dmfs_years'], sub['e_dmfs'], label=f'{lbl} (n={len(sub)})')
    kmf.plot_survival_function(ax=ax, ci_show=True, color=c)

# ER grupları arası farkın log-rank testi
lr_er = logrank_test(df[df['er']==1]['t_dmfs_years'], df[df['er']==0]['t_dmfs_years'],
                     df[df['er']==1]['e_dmfs'], df[df['er']==0]['e_dmfs'])

ax.set_xlabel("Zaman (Yıl)", fontsize=11)
ax.set_ylabel("DMFS Olasılığı", fontsize=11)
ax.set_title(f"Kaplan-Meier: ER Durumuna Göre Sağkalım (p={lr_er.p_value:.3e})", weight='bold')
ax.set_ylim(0, 1.02)

plt.tight_layout()
plt.savefig(f"{FIG}/11_km_er_status.png", dpi=150, bbox_inches='tight')
plt.close()
print("Kaydedildi: 11_km_er_status.png")

# -------- 4) Cox Regresyon Modeli ----------------------------------------
print("\n[INFO] Çok Değişkenli Cox Regresyon Modeli Kuruluyor...")

cox_df = df[['t_dmfs_years', 'e_dmfs', 'age', 'size', 'grade', 'er']].copy()

# Değişkenleri standardize et (Modelin daha sağlıklı yakınsaması için)
for col in ['age', 'size']:
    cox_df[f'{col}_z'] = (cox_df[col] - cox_df[col].mean()) / cox_df[col].std()

# Referans olarak ER- al (ER=0)
cox_input = cox_df[['t_dmfs_years', 'e_dmfs', 'age_z', 'size_z', 'grade', 'er']].copy()

# Modeli Eğit
cph = CoxPHFitter(penalizer=0.01)
cph.fit(cox_input, duration_col='t_dmfs_years', event_col='e_dmfs')

cox_summary = cph.summary[['coef', 'exp(coef)', 'exp(coef) lower 95%', 'exp(coef) upper 95%', 'p']].copy()
cox_summary.columns = ['coef', 'HR', 'HR_lower', 'HR_upper', 'p']
cox_summary.to_csv(f"{RES}/cox_summary.csv")
print(cox_summary.round(3))
print(f"Model Concordance (C-index): {cph.concordance_index_:.3f}")

# -------- 5) Forest Plot -------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
labels = {'age_z': 'Yaş', 'size_z': 'Tümör Boyutu', 'grade': 'Tümör Grade', 'er': 'ER Pozitif'}
order = ['age_z', 'size_z', 'grade', 'er']
y_pos = np.arange(len(order))[::-1]

for i, var in enumerate(order):
    row = cox_summary.loc[var]
    hr = row['HR']; lo = row['HR_lower']; hi = row['HR_upper']
    pval = row['p']
    
    # HR > 1 ise kırmızı (risk artışı), HR < 1 ise mavi (koruyucu)
    color = '#c0392b' if hr > 1 else '#2980b9'
    
    ax.errorbar(hr, y_pos[i], xerr=[[hr - lo], [hi - hr]], fmt='s',
                color=color, ecolor='gray', capsize=5, markersize=8)
    
    star = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else ""))
    ax.text(max(hi * 1.05, hr + 0.5), y_pos[i], f"HR={hr:.2f} ({lo:.2f}-{hi:.2f}) {star}", va='center', fontsize=10)

ax.axvline(1, color='black', linestyle='--', linewidth=1)
ax.set_yticks(y_pos)
ax.set_yticklabels([labels[v] for v in order], fontsize=11)
ax.set_xlabel("Hazard Ratio (Tehlike Oranı)", fontsize=11)
ax.set_title(f"Cox Modeli - Forest Plot (Concordance: {cph.concordance_index_:.3f})", weight='bold')

plt.tight_layout()
plt.savefig(f"{FIG}/12_cox_forest.png", dpi=150, bbox_inches='tight')
plt.close()
print("Kaydedildi: 12_cox_forest.png")
