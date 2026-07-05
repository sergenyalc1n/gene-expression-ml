# Kütüphaneleri yükle
library(AnnotationDbi)
library(hgu133a.db)

print("Anotasyon haritası çıkarılıyor...")

# Çipteki tüm prob (probe) isimlerini al
probes <- keys(hgu133a.db)

# Probları, Gen Sembolleri (SYMBOL) ve Entrez ID'leri ile eşleştir
annot_df <- select(hgu133a.db, 
                   keys = probes, 
                   columns = c("SYMBOL", "ENTREZID"), 
                   keytype = "PROBEID")

# Python kodumuzun (pandas) tam olarak beklediği kolon isimlerini veriyoruz
colnames(annot_df) <- c("probe", "HUGO.gene.symbol", "EntrezGene.ID")

# Dosyayı data klasörünün içine kaydet
write.csv(annot_df, "data/annot.csv", row.names = FALSE)

print("Mükemmel! annot.csv dosyası başarıyla oluşturuldu ve data klasörüne kaydedildi.")