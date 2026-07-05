import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix)

warnings.filterwarnings('ignore')
np.random.seed(42)
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 120

DATA = "../data"
RES = "../results"
FIG = "../figures"
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# --- Veri yukle -------------------------------------------------------
print("=" * 60)
print("1) Makine Öğrenmesi Veri Setleri Yükleniyor...")
print("=" * 60)

expr = pd.read_csv(f"{RES}/gene_expression_symbol.csv", index_col=0)
y = pd.read_csv(f"{RES}/sample_er.csv")['er'].values
dge = pd.read_csv(f"{RES}/dge_results.csv")
hub = pd.read_csv(f"{RES}/wgcna_hub_genes.csv")

print(f"İfade matrisi: {expr.shape}, Hedef (y): {y.shape}")
print(f"Sınıf Dağılımı -> ER+: {(y==1).sum()}, ER-: {(y==0).sum()}")

# --- Setup tanimlari --------------------------------------------------
print("\n" + "=" * 60)
print("2) Feature Selection (Özellik Seçimi) Setupları Hazırlanıyor...")
print("=" * 60)

# Setup-1: Biyolojik (DGE significant up + down + WGCNA hub genler)
up_genes = dge[dge['direction'] == 'up'].sort_values('logfc_ERpos_vs_ERneg', ascending=False)['gene'].tolist()
down_genes = dge[dge['direction'] == 'down'].sort_values('logfc_ERpos_vs_ERneg')['gene'].tolist()
# Cok fazla olmasin diye Top-30 up + Top-30 down + WGCNA hub'lardan ilk 10
setup1_genes = list(dict.fromkeys(up_genes[:30] + down_genes[:30] + hub['gene'].head(30).tolist()))
setup1_genes = [g for g in setup1_genes if g in expr.columns]
print(f"Setup-1 (Biyolojik): {len(setup1_genes)} gen seçildi.")

# Setup-2: Istatistiksel secim - ANOVA F-test top-100
X_full = expr.values
selector = SelectKBest(score_func=f_classif, k=100)
selector.fit(X_full, y)
setup2_mask = selector.get_support()
setup2_genes = [g for i, g in enumerate(expr.columns) if setup2_mask[i]]
print(f"Setup-2 (ANOVA F-test): Top-100 gen seçildi.")

# Setup-3: Algoritmik secim - L1 Logistic (LASSO)
scaler_l1 = StandardScaler().fit(X_full)
X_full_s = scaler_l1.transform(X_full)
lasso = LogisticRegression(penalty='l1', solver='liblinear', C=0.05, max_iter=2000, random_state=42)
lasso.fit(X_full_s, y)
setup3_mask = np.abs(lasso.coef_[0]) > 1e-6
setup3_genes = [g for i, g in enumerate(expr.columns) if setup3_mask[i]]
print(f"Setup-3 (LASSO): L1 cezalandırması ile {len(setup3_genes)} sıfır olmayan katsayılı gen seçildi.")

setups = {
    'Setup-1 (Biyolojik)': setup1_genes,
    'Setup-2 (ANOVA F-test)': setup2_genes,
    'Setup-3 (LASSO)': setup3_genes,
}

# Setup gen listelerini kaydet
for name, genes in setups.items():
    safe = name.replace(' ', '_').replace('(', '').replace(')', '')
    pd.DataFrame({'gene': genes}).to_csv(f"{RES}/genes_{safe}.csv", index=False)

# --- Modeller ---------------------------------------------------------
def make_models():
    return {
        'LogReg': LogisticRegression(C=1.0, max_iter=2000, random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1),
        'SVM-RBF': SVC(C=1.0, kernel='rbf', probability=True, random_state=42),
    }

# --- 5-Fold CV ile her setup + model deneyelim ----------------------
print("\n" + "=" * 60)
print("3) Modeller 5-Fold Stratified CV ile Eğitiliyor (Bu işlem 1-2 dakika sürebilir)...")
print("=" * 60)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results_rows = []
roc_data = {}  # (setup, model) -> (fpr, tpr, auc)
cm_data = {}   # (setup, model) -> confusion matrix toplam

for setup_name, genes in setups.items():
    X = expr[genes].values
    print(f"\n>>> Eğitim Başladı: {setup_name} ({len(genes)} gen) <<<")
    
    for mname in ['LogReg', 'RandomForest', 'SVM-RBF']:
        accs, precs, recs, f1s, aucs = [], [], [], [], []
        cm_total = np.zeros((2, 2), dtype=int)
        all_y_test, all_y_proba = [], []
        
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            X_tr, X_te = X[tr], X[te]
            y_tr, y_te = y[tr], y[te]
            sc = StandardScaler().fit(X_tr)
            X_tr_s = sc.transform(X_tr)
            X_te_s = sc.transform(X_te)
            
            model = make_models()[mname]
            model.fit(X_tr_s, y_tr)
            y_pred = model.predict(X_te_s)
            try:
                y_proba = model.predict_proba(X_te_s)[:, 1]
            except:
                y_proba = model.decision_function(X_te_s)
            
            accs.append(accuracy_score(y_te, y_pred))
            precs.append(precision_score(y_te, y_pred, zero_division=0))
            recs.append(recall_score(y_te, y_pred, zero_division=0))
            f1s.append(f1_score(y_te, y_pred, zero_division=0))
            aucs.append(roc_auc_score(y_te, y_proba))
            cm_total += confusion_matrix(y_te, y_pred, labels=[0, 1])
            all_y_test.extend(y_te); all_y_proba.extend(y_proba)
        
        # Mean / std
        row = {
            'setup': setup_name, 'model': mname,
            'accuracy_mean': np.mean(accs), 'accuracy_std': np.std(accs),
            'precision_mean': np.mean(precs), 'precision_std': np.std(precs),
            'recall_mean': np.mean(recs), 'recall_std': np.std(recs),
            'f1_mean': np.mean(f1s), 'f1_std': np.std(f1s),
            'auc_mean': np.mean(aucs), 'auc_std': np.std(aucs),
        }
        results_rows.append(row)
        cm_data[(setup_name, mname)] = cm_total
        
        # Toplam test seti uzerinden ROC
        all_y_test = np.array(all_y_test); all_y_proba = np.array(all_y_proba)
        fpr, tpr, _ = roc_curve(all_y_test, all_y_proba)
        roc_data[(setup_name, mname)] = (fpr, tpr, roc_auc_score(all_y_test, all_y_proba))
        
        print(f"  {mname:13} | Acc={np.mean(accs):.3f}  F1={np.mean(f1s):.3f}  AUC={np.mean(aucs):.3f}")

# --- Sonuc tablosu ----------------------------------------------------
results_df = pd.DataFrame(results_rows)
for c in results_df.columns:
    if c not in ['setup', 'model']:
        results_df[c] = results_df[c].round(4)
results_df.to_csv(f"{RES}/ml_results.csv", index=False)

# --- Confusion matrix grafigi (3x3) -----------------------------------
print("\n[INFO] Grafikler oluşturuluyor...")
fig, axes = plt.subplots(3, 3, figsize=(11, 11))
for i, sname in enumerate(setups.keys()):
    for j, mname in enumerate(['LogReg', 'RandomForest', 'SVM-RBF']):
        cm = cm_data[(sname, mname)]
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i, j],
                    cbar=False, xticklabels=['ER-', 'ER+'], yticklabels=['ER-', 'ER+'],
                    annot_kws={'size': 13, 'weight':'bold'})
        axes[i, j].set_xlabel("Tahmin", weight='bold')
        if j == 0: axes[i, j].set_ylabel("Gerçek", weight='bold')
        axes[i, j].set_title(f"{sname.split(' ')[0]} - {mname}", fontsize=11, weight='bold')
plt.suptitle("Confusion Matrices (5-Fold CV Toplam Sonuçları)", fontsize=16, weight='bold')
plt.tight_layout()
plt.savefig(f"{FIG}/19_confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.close()
print("Kaydedildi: 19_confusion_matrices.png")

# --- ROC curves: her setup icin bir panel ----------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, sname in zip(axes, setups.keys()):
    for mname in ['LogReg', 'RandomForest', 'SVM-RBF']:
        fpr, tpr, auc = roc_data[(sname, mname)]
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{mname} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate", weight='bold')
    ax.set_ylabel("True Positive Rate", weight='bold')
    ax.set_title(sname, fontsize=12, weight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
plt.suptitle("ROC Curves (Makine Öğrenmesi Model Karşılaştırması)", fontsize=16, weight='bold')
plt.tight_layout()
plt.savefig(f"{FIG}/20_roc_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print("Kaydedildi: 20_roc_curves.png")

# --- Metric karsilastirma bar plot -----------------------------------
fig, ax = plt.subplots(figsize=(14, 6))
metrics_to_plot = ['accuracy_mean', 'precision_mean', 'recall_mean', 'f1_mean', 'auc_mean']
metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
results_df['label'] = results_df['setup'].apply(lambda s: s.split(' ')[0]) + '\n' + results_df['model']
x = np.arange(len(results_df))
width = 0.16
colors = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6', '#e74c3c']

for k, (m, lbl) in enumerate(zip(metrics_to_plot, metric_labels)):
    ax.bar(x + k * width - 2 * width, results_df[m], width, label=lbl, color=colors[k], edgecolor='black')

ax.set_xticks(x)
ax.set_xticklabels(results_df['label'], fontsize=9, rotation=0, weight='bold')
ax.set_ylabel("Skor Değeri", fontsize=11, weight='bold')
ax.set_ylim(0, 1.15)
ax.set_title("Modellerin Performans Metrikleri Karşılaştırması", fontsize=15, weight='bold')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=10)
ax.axhline(0.9, color='gray', linestyle='--', linewidth=1, alpha=0.7)
plt.tight_layout()
plt.savefig(f"{FIG}/21_metric_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("Kaydedildi: 21_metric_comparison.png")

# --- En iyi konfigurasyon --------------------------------------------
best = results_df.sort_values('f1_mean', ascending=False).iloc[0]
print(f"\n[🏆 EN İYİ KONFİGÜRASYON] {best['setup']} / {best['model']}")
print(f"  Accuracy = {best['accuracy_mean']:.3f}")
print(f"  F1 Score = {best['f1_mean']:.3f}")
print(f"  AUC Score = {best['auc_mean']:.3f}")

ml_stats = {
    'setups': {name: len(genes) for name, genes in setups.items()},
    'best': {
        'setup': best['setup'], 'model': best['model'],
        'accuracy': float(best['accuracy_mean']),
        'f1': float(best['f1_mean']),
        'auc': float(best['auc_mean']),
    },
}
with open(f"{RES}/ml_stats.json", 'w') as f:
    json.dump(ml_stats, f, indent=2)
