import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 120

DATA = "../data"
RES = "../results"
FIG = "../figures"
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# Modul atamasini yukle
mod = pd.read_csv(f"{RES}/wgcna_modules.csv")
modules = sorted(set(mod['module']) - {0})
print(f"Modul sayisi: {len(modules)}")

# gseapy enrichr kullanmaya calis (Enrichr API)
try:
    import gseapy as gp
    print("gseapy bulundu, Enrichr API ile gercek veri tabanina baglaniliyor...")
    use_enrichr = True
except ImportError:
    print("HATA: gseapy bulunamadi! (Lutfen terminale 'pip install gseapy' yazin)")
    print("Yerel (kısıtlı) GO kütüphanesi kullanilacak...")
    use_enrichr = False

# Internet yoksa fallback: kucuk yerel GO gene-set kutuphanesi
LOCAL_GO_BP = {
    "T cell activation (GO:0042110)": ["CD3D", "CD3E", "CD3G", "CD247", "CD2", "CD7", "CD8A", "CD8B", "LCK", "ZAP70", "ITK", "CD4", "TRAT1", "TRBC1", "TRBC2", "CD52"],
    "Lymphocyte mediated immunity (GO:0002449)": ["GZMA", "GZMB", "GZMK", "GZMH", "PRF1", "GNLY", "NKG7", "CD3D", "CD8A", "CD8B", "KLRK1", "FCGR3A"],
    "Interferon-gamma response (GO:0034341)": ["IFNG", "STAT1", "IRF1", "IRF8", "CXCL9", "CXCL10", "CXCL11", "GBP1", "GBP5", "TAP1", "PSMB8", "PSMB9", "HLA-DRA", "HLA-DRB1"],
    "Estrogen receptor signaling (GO:0030520)": ["ESR1", "FOXA1", "GATA3", "MLPH", "TFF1", "TFF3", "AGR2", "SCUBE2", "CA12", "BCL2", "PGR", "AR"],
    "Response to estrogen (GO:0043627)": ["ESR1", "PGR", "TFF1", "TFF3", "GREB1", "BCL2", "AGR2", "FOXA1", "GATA3", "MLPH"],
    "Cell cycle (GO:0007049)": ["MKI67", "AURKA", "AURKB", "BIRC5", "CCNB1", "CDK1", "PLK1", "CDC20", "TOP2A", "PCNA", "CCNE1", "CCND1", "MCM2", "MCM4"],
    "Mitotic spindle (GO:0072686)": ["AURKA", "AURKB", "BIRC5", "PLK1", "CDC20", "BUB1", "MAD2L1", "KIF11", "TPX2", "CENPA"],
    "Extracellular matrix organization (GO:0030198)": ["COL1A1", "COL1A2", "COL3A1", "COL4A1", "MMP1", "MMP2", "MMP9", "FN1", "VCAN", "LUM"],
}

all_genes = set(mod['gene'].tolist())
N_universe = max(15000, len(all_genes))

from scipy.stats import hypergeom

def local_enrich(query_set, term_dict, universe=N_universe):
    rows = []
    query = set(query_set)
    K = len(query)
    for term, term_genes in term_dict.items():
        term_set = set(term_genes)
        M = universe
        n = len(term_set)
        x = len(query & term_set)
        if x == 0: continue
        p = hypergeom.sf(x - 1, M, n, K)
        expected = K * n / M
        fold_enr = x / max(expected, 1e-6)
        rows.append({
            'term': term, 'overlap': x, 'genes_in_term': n, 'query_size': K,
            'fold_enrichment': fold_enr, 'p_value': p, 'overlap_genes': ';'.join(sorted(query & term_set)),
        })
    
    # Eger hicbir eslesme bulunamazsa bos tablo dondur (cökmeyi engeller)
    if not rows:
        return pd.DataFrame()
        
    df_r = pd.DataFrame(rows).sort_values('p_value')
    if len(df_r) > 0:
        from statsmodels.stats.multitest import multipletests
        _, df_r['p_adj'], _, _ = multipletests(df_r['p_value'], method='fdr_bh')
    return df_r

# -------- GO enrichment for modules ------------------------------------
print("\n[INFO] GO Enrichment Bütün Modüllere Uygulanıyor...")
go_results_all = {}
for m in modules:
    mod_genes = mod[mod['module'] == m]['gene'].tolist()
    print(f"\nModul M{m} ({len(mod_genes)} gen) analiz ediliyor...")
    
    enriched_df = None
    if use_enrichr:
        try:
            enr = gp.enrichr(
                gene_list=mod_genes,
                gene_sets=['GO_Biological_Process_2023'],
                organism='human', # BUYUK HARF HATASI BURADA DUZELTİLDİ
                outdir=None,
                no_plot=True,
                cutoff=0.05,
            )
            enriched_df = enr.results.copy()
            
            # Sadece Adjusted P-value degeri 0.05'ten kucuk olanlari (anlamli) alalim
            if 'Adjusted P-value' in enriched_df.columns:
                enriched_df = enriched_df[enriched_df['Adjusted P-value'] < 0.05]
            
            enriched_df = enriched_df.sort_values('Adjusted P-value').head(20)
            print(f"  Enrichr başarılı: {len(enriched_df)} anlamlı biyolojik süreç bulundu.")
        except Exception as e:
            print(f"  Enrichr API hatasi: {e} -> Yerel kütüphaneye geçiliyor...")
            enriched_df = None
    
    if enriched_df is None or len(enriched_df) == 0:
        enriched_df = local_enrich(mod_genes, LOCAL_GO_BP)
        print(f"  Yerel hipergeometrik: {len(enriched_df)} eşleşme bulundu.")
        if len(enriched_df) > 0:
            enriched_df['Term'] = enriched_df['term']
            enriched_df['Adjusted P-value'] = enriched_df.get('p_adj', enriched_df['p_value'])
            enriched_df['P-value'] = enriched_df['p_value']
            enriched_df['Overlap'] = enriched_df.apply(lambda r: f"{r['overlap']}/{r['genes_in_term']}", axis=1)
            enriched_df['Genes'] = enriched_df['overlap_genes']
    
    go_results_all[m] = enriched_df
    if enriched_df is not None and len(enriched_df) > 0:
        enriched_df.to_csv(f"{RES}/go_module_M{m}.csv", index=False)

# -------- Plot for the biggest module -----------------------------------
biggest_mod = max(modules, key=lambda x: (mod['module'] == x).sum())
print(f"\n[INFO] En büyük modül (M{biggest_mod}) için Bar ve Dot Plot çiziliyor...")

df_plot = go_results_all[biggest_mod]
if df_plot is not None and len(df_plot) > 0:
    df_plot = df_plot.head(10).copy()
    df_plot['neg_log_p'] = -np.log10(df_plot['Adjusted P-value'].clip(lower=1e-30))
    df_plot = df_plot.sort_values('neg_log_p')

    # Bar Plot
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(range(len(df_plot)), df_plot['neg_log_p'], color=sns.color_palette("viridis", len(df_plot)))
    ax.set_yticks(range(len(df_plot)))
    ax.set_yticklabels([t.split(' (GO')[0][:50] for t in df_plot['Term']], fontsize=10)
    ax.set_xlabel("-log10(Adjusted p-value)", fontsize=11, weight='bold')
    ax.set_title(f"GO Biological Process Enrichment - Modul M{biggest_mod}", fontsize=12, weight='bold')
    ax.axvline(-np.log10(0.05), color='red', linestyle='--', linewidth=1.5, label='FDR=0.05 Eşiği')
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(f"{FIG}/17_go_barplot_M{biggest_mod}.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Kaydedildi: 17_go_barplot_M{biggest_mod}.png")

    # Dot Plot
    fig, ax = plt.subplots(figsize=(10, 5.5))
    def parse_overlap(s):
        try:
            a, b = str(s).split('/')
            return int(a) / int(b) if int(b) > 0 else 0
        except: return 0
    
    df_plot['gene_ratio'] = df_plot['Overlap'].apply(parse_overlap)
    df_plot['count'] = df_plot['Overlap'].astype(str).apply(lambda s: int(s.split('/')[0]) if '/' in s else 1)
    
    sc = ax.scatter(df_plot['gene_ratio'], range(len(df_plot)),
                    s=df_plot['count'] * 30, c=df_plot['neg_log_p'],
                    cmap='viridis', alpha=0.85, edgecolors='black', linewidth=0.5)
    
    ax.set_yticks(range(len(df_plot)))
    ax.set_yticklabels([t.split(' (GO')[0][:50] for t in df_plot['Term']], fontsize=10)
    ax.set_xlabel("Gene Ratio (Kesişen Gen Oranı)", fontsize=11, weight='bold')
    ax.set_title(f"GO Enrichment Dot Plot - Modul M{biggest_mod}", fontsize=12, weight='bold')
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label("-log10(Adjusted p-value)")
    plt.tight_layout()
    plt.savefig(f"{FIG}/18_go_dotplot_M{biggest_mod}.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Kaydedildi: 18_go_dotplot_M{biggest_mod}.png")
else:
    print(f"Modul M{biggest_mod} için anlamlı zenginleşme bulunamadı, grafik çizilmedi.")
