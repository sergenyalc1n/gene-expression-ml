# Gen İfadesi Analizi ve Makine Öğrenmesi ile Meme Kanseri Alt Tip Sınıflandırması

Mikroarray gen ifadesi verisi üzerinde uçtan uca bir biyoenformatik + makine öğrenmesi pipeline'ı. Ham Affymetrix CEL dosyalarından başlayıp normalizasyon, diferansiyel gen ifadesi, sağkalım analizi, gen ko-ekspresyon ağları ve fonksiyonel zenginleştirme adımlarından geçerek; **ER (östrojen reseptörü) durumunu** gen ifadesinden tahmin eden bir sınıflandırma modeli kuruyor.

**Veri seti:** [GSE7390 — TRANSBIG 2006](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE7390) · Meme kanseri (lenf nodu negatif, tedavi görmemiş hastalar) · Affymetrix HG-U133A (GPL96) · **198 örnek**, ~22.283 prob seti.

---

## 🎯 Özet Sonuç

ER+ vs ER− sınıflandırması için üç farklı **özellik seçim stratejisi** yarıştırıldı ve 3 model × 5-fold cross validation ile değerlendirildi:

| Özellik Seti | En İyi Model | Accuracy | F1 | AUC |
|---|---|---|---|---|
| Setup-1 — Biyolojik (DGE + WGCNA hub genleri, 81 gen) | SVM-RBF | 0.879 | 0.910 | 0.891 |
| Setup-2 — ANOVA F-test (100 gen) | SVM-RBF | 0.894 | 0.922 | 0.914 |
| **Setup-3 — LASSO (13 gen)** | **SVM-RBF** | **0.924** | **0.944** | **0.945** |

> En dikkat çekici bulgu: **LASSO** ile seçilen sadece **13 gen**, 100 genlik istatistiksel setten ve 81 genlik biyolojik setten daha iyi performans verdi — az ama isabetli özellik seçiminin gücü.

---

## 🧬 Pipeline Adımları

Zincir: **teknik temizlik → biyolojik sinyal → klinik anlam → makine öğrenmesi**

| # | Adım | Betik | Ne yapıyor |
|---|---|---|---|
| 1 | Ön işleme | `01_preprocess.r` / `.py` | RMA normalizasyonu (background correction + quantile + median polish), log2, HVG Top-3000 |
| 2 | Anotasyon | `01_annot.r` | Prob ID → gen sembolü (`1007_s_at` → `DDR1`) |
| 3 | Diferansiyel Gen İfadesi | `02_dge.py` | ER+ vs ER− arası moderated t-test, FDR < 0.05, \|LogFC\| > 1 → volkano, boxplot, violin |
| 4 | Sağkalım Analizi | `03_survival.py` | Kaplan-Meier + log-rank, çok değişkenli Cox regresyonu, forest plot (HR) |
| 5 | WGCNA | `04_wgcna.py` | Gen ko-ekspresyon ağı, modül tespiti, hub genler, Cytoscape ağı |
| 6 | GO Enrichment | `05_go_enrichment.py` | Modüllerin fonksiyonel zenginleştirmesi (hipergeometrik test), bar/dot plot |
| 7 | **ML Sınıflandırma** | `06_ml_classification.py` | 3 özellik seti × 3 model × 5-fold CV, ROC/AUC, confusion matrix |

### Diferansiyel gen ifadesi (öne çıkan genler)
- **Up-regulated (ER+):** `ESR1`, `TFF1`, `SCUBE2`, `CA12`, `NAT1`
- **Down-regulated:** `S100A8`, `FABP7`, `PROM1`, `SOX11`, `TMSB15A`
- Toplam **170 anlamlı gen** (102 up / 68 down)

### Makine öğrenmesi kurulumu
- **Modeller:** Logistic Regression, Random Forest, SVM-RBF
- **Değerlendirme:** Stratified 5-Fold CV · Accuracy, Precision, Recall, F1, ROC-AUC
- **Veri sızıntısını önleme:** özellik ölçekleme her fold içinde `fit` ediliyor (test fold'u bilgisi eğitime sızmıyor).

---

## 📁 Proje Yapısı

```
kodlar/
├── code/                       # Analiz betikleri (Python + R)
│   ├── 01_preprocess.{r,py}    # RMA normalizasyonu, HVG
│   ├── 01_annot.r              # Prob → gen sembolü anotasyonu
│   ├── 02_dge.py               # Diferansiyel gen ifadesi
│   ├── 03_survival.py          # Kaplan-Meier + Cox
│   ├── 04_wgcna.py             # Ko-ekspresyon ağı
│   ├── 05_go_enrichment.py     # GO zenginleştirme
│   └── 06_ml_classification.py # Sınıflandırma pipeline'ı
├── data/                       # Girdi verisi (git'e dahil değil — aşağıya bakın)
├── figures/                    # Üretilen tüm grafikler (volkano, KM, ROC, ...)
└── results/                    # Tablolar ve JSON istatistikler (DGE, WGCNA, ML metrikleri)
```

## 📦 Veri Klasörü Hakkında

`kodlar/data/` klasörü büyük ham dosyalar içerdiği için repoya dahil edilmemiştir (`.gitignore`). Pipeline'ı sıfırdan çalıştırmak için gerekenler:

- `cel_files/` — GSE7390 `.CEL` mikroarray dosyaları ([GEO'dan indirilir](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE7390))
- `GSE7390_transbig2006affy_demo.txt` — klinik metadata

> `annot.csv`, `raw_expression.csv` ve `rma_normalized_expression.csv` gibi ara dosyalar R/Python betikleri tarafından **otomatik** üretilir; elle eklemeniz gerekmez.

## 🚀 Kurulum ve Kullanım

```bash
# Python bağımlılıkları
pip install -r kodlar/requirements.txt

# Pipeline'ı sırayla çalıştır
cd kodlar/code
python 01_preprocess.py      # (anotasyon/normalizasyon için 01_*.r R'de çalıştırılır)
python 02_dge.py
python 03_survival.py
python 04_wgcna.py
python 05_go_enrichment.py
python 06_ml_classification.py
```

**Gereksinimler:** Python 3.10+ ve R (RMA normalizasyonu için `affy`/`limma` Bioconductor paketleri).

## 🛠️ Kullanılan Teknolojiler

`scikit-learn` · `pandas` · `numpy` · `scipy` · `statsmodels` · `lifelines` (sağkalım) · `networkx` (WGCNA ağı) · `matplotlib` · `seaborn` · R / Bioconductor (`affy`, `limma`)
