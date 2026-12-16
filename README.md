# SECOM verisinde yarı iletken üretim hatalarının tespiti

**Obada Masri · Makine Öğrenmesi**

Bu çalışma, üretim ölçümlerinden yararlanarak kalite testinden geçemeyecek ürünleri belirlemeyi amaçlar. İki soru ele alınmıştır: Özellik seçimi tahmin başarısını ve eğitim süresini nasıl etkiler? Hatalı ürünleri yakalama ve yanlış alarm verme açısından modeller nasıl farklılaşır?

## Veri ve yöntem

[UCI SECOM — McCann ve Johnston](https://archive.ics.uci.edu/dataset/179/secom) · [DOI: 10.24432/C54305](https://doi.org/10.24432/C54305)

Veri setinde 1.567 üretim kaydı, 590 anonim sayısal ölçüm ve 104 hatalı ürün vardır. Pozitif sınıf kalite testinden geçemeyen ürünlerdir. Tarih ve saat model girdisi olarak kullanılmamıştır. Ham veriler, sabit satır ayrımı ve doğrulama katları **data/** dizinindedir.

- **Eğitim:** 1.096 ürün, 73 hata. **Test:** 471 ürün, 31 hata. Tabakalı ayrım için rastgelelik tohumu 42’dir.
- Her eğitim bölümünde eksik oranı %50’yi aşan ve sabit sütunlar elenmiştir. Kalan eksikler medyanla doldurulmuştur. Lojistik regresyon ve TabNet girdileri standartlaştırılmıştır. Özellik seçiminde ANOVA F puanı kullanılmıştır.
- Dış doğrulama beş, iç doğrulama üç katlıdır. Model seçiminde dış katların ortalama G-mean değeri, eşitlikte ortalama kesinlik (AP) kullanılmıştır. G-mean, duyarlılık ve özgüllüğün geometrik ortalamasıdır. Karar eşikleri eğitim verisinde belirlenmiştir.

## Analiz defterleri

| Defter | İçerik |
|---|---|
| [01 · Veri analizi ve referans model](01_Veri_Analizi_ve_Referans_Model.ipynb) | Sınıf dağılımı, eksik ölçümler, korelasyon ve lojistik regresyon |
| [02 · Model karşılaştırması ve özellik seçimi](02_Model_Karsilastirmasi_ve_Ozellik_Secimi.ipynb) | Başlangıç ve ayarlanmış modeller; tüm özellikler ile 50 ve 100 özelliğin kontrollü karşılaştırması |
| [03 · Hiperparametre araması ve model seçimi](03_Hiperparametre_Aramasi_ve_Model_Secimi.ipynb) | Her model için altı aday, dış kat sonuçları, hata türleri ve katsayılar |
| [04 · Test sonuçları ve hata analizi](04_Test_Sonuclari_ve_Hata_Analizi.ipynb) | Test tahminleri, hata matrisleri ve eşleştirilmiş McNemar testi |

[İlgili çalışmalar ve karşılaştırma tablosu](LITERATUR.md)

## Test sonuçları

| Model | Yakalanan hata | Kaçan hata | Yanlış alarm | Duyarlılık | Kesinlik | G-mean |
|---|---:|---:|---:|---:|---:|---:|
| Lojistik regresyon | 15 | 16 | 113 | %48,4 | %11,7 | 0,600 |
| XGBoost | 22 | 9 | 122 | %71,0 | %15,3 | 0,716 |
| LightGBM | 23 | 8 | 176 | %74,2 | %11,6 | 0,667 |
| CatBoost | 20 | 11 | 123 | %64,5 | %14,0 | 0,682 |
| TabNet | 25 | 6 | 179 | %80,6 | %12,3 | 0,692 |

Eğitimde seçilen XGBoost testte en yüksek G-mean değerini elde etmiştir. TabNet toplamda 3 hata daha yakalamış, ancak 57 ek yanlış alarm vermiştir. Hatalı ürün sayısının azlığı ve yüksek yanlış alarm sayısı, tek bir veri ayrımından elde edilen sonuçların genellenmesini sınırlar.

## Deneylerin tekrarlanması

Python ortamının bağımlılıkları **requirements.txt** dosyasında tanımlıdır. Standart kurulum komutu:

    python -m pip install -r requirements.txt

Defterler proje kök dizininden Jupyter veya VS Code ile çalışır. İlk defter referans modelleri eğitir. Diğerleri kayıtlı tahminlerden ölçümleri yeniden hesaplar ve deney tablolarını denetler. **results/comparison/** özellik seçimi deneyini, **results/validation/** model seçimini, **results/test/** ise sabitlenen ayarları ve test çıktılarını içerir. [Test ölçümleri](results/test/metrics.csv) ve [ürün bazında tahminler](results/test/predictions.csv) ayrı dosyalardadır.

Tüm model ailelerinin sıfırdan eğitimi, doğrulaması ve test değerlendirmesi için proje kök dizinindeki komut:

    python src/reproduce.py

Her çalıştırma **runs/** altında bağımsız bir dizin oluşturur ve paket sürümlerini kaydeder. Arşivlenmiş sonuçlar korunur. Eğitim süreleri donanıma bağlıdır. Özellikle TabNet sonuçları, aynı rastgelelik tohumu kullanılsa bile farklı yazılım ve donanım ortamlarında değişebilir.
