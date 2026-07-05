# Bioconductor affy paketini çağırıyoruz
library(affy)

# 1. Klasördeki tüm .CEL.gz dosyalarını oku
print("CEL dosyalari okunuyor, bu islem biraz surebilir...")
raw_data <- ReadAffy(celfile.path="data/cel_files")

# 2. Normalizasyon Öncesi Veriyi Python'da grafik çizmek için kaydet
raw_exprs <- log2(pm(raw_data)) # Ham veriyi log2 formatına çeviriyoruz
write.csv(raw_exprs, "data/raw_expression.csv")
print("Normalizasyon oncesi veri kaydedildi.")

# 3. Gerçek RMA Normalizasyonunu yap
eset_rma <- rma(raw_data)
rma_exprs <- exprs(eset_rma)

# 4. Normalize veriyi Python'da kullanmak üzere kaydet
write.csv(rma_exprs, "data/rma_normalized_expression.csv")
print("RMA normalizasyonlu veri kaydedildi. R ile isimiz bitti, Python'a gecebilirsin!")