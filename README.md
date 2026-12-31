# iPhone sensörlerinden aktivite tanıma (SVM)

Telefonun ivmeölçeri ve jiroskopu, o an yürüyor mu, merdiven mi çıkıyor, yoksa oturuyor mu olduğunu anlamaya yetiyor mu? Bu projede bunu Destek Vektör Makineleri ile denedim. Amacım, iOS'ta cihazın içinde çalışabilecek kadar hafif bir model bulmaktı.

Eğitimde hiç görülmemiş 9 kişide sonuç: **RBF çekirdek ile %95,62**, **doğrusal çekirdek ile %96,17** doğruluk.

> Depoda iki şey var: 561 öznitelikli asıl çalışma (`svm_har.py`) ve iPhone'da çalışan küçük sürümü (`ios/`).

Ayrıntılı anlatım: [proje raporu ve sunumu (PDF)](rapor.pdf) · [raporu indir](https://github.com/burakaydins/har-svm/raw/main/rapor.pdf)

## Veri

[UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) (CC BY 4.0): 30 gönüllü, belde taşınan bir akıllı telefon, 50 Hz örnekleme. Sinyaller 2,56 saniyelik (128 örnek), %50 örtüşen pencerelere bölünmüş ve her pencereden 561 öznitelik çıkarılmış. Toplam 10.299 pencere, 6 sınıf: yürüme, merdiven çıkma, merdiven inme, oturma, ayakta durma, uzanma.

Veri Android bir telefonla (Samsung Galaxy S II) toplanmış. iPhone'da aynı başarıyı varsaymak doğru olmaz, ölçmek gerekir.

## Çalıştırma

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Veri setini indirip iç içe gelen zip'i de açın, sonra:

```bash
python svm_har.py "UCI HAR Dataset" results
```

Tüm grafikler ve sayılar `results/` klasörüne yazılır.

## Yöntem

- Ölçekleyici ve SVM tek bir `Pipeline` içinde, böylece test verisi eğitime sızmıyor.
- Hiperparametreler yalnızca 21 eğitim deneği üzerinde, denek bazlı 5 katlı `GroupKFold` ile arandı.
- Nihai model test sonucuna göre değil, çapraz geçerleme skoruna göre seçildi (RBF, C=100, γ=0,0001).

## Sonuçlar

| Çekirdek | Test doğruluğu | Makro F1 | Destek vektörü |
|---|---|---|---|
| Doğrusal (C=0,1) | %96,17 | 0,9615 | 903 |
| RBF (C=100, γ=1e-4) | %95,62 | 0,9561 | 1115 |
| Polinom (C=10, derece 3) | %93,65 | 0,9341 | 1853 |

![Karmaşıklık matrisi](results/08_karmasiklik_matrisi.png)

Hataların çoğu oturma ile ayakta durma arasında (61 + 22 pencere). İkisinde de gövde hareketsiz ve beldeki telefon dik duruyor. Uzanma ise hatasız ayrılıyor.

### Nasıl test ettiğin sonucu değiştiriyor

| Senaryo | Doğruluk |
|---|---|
| 9 yeni kişi (holdout) | %95,62 |
| Rastgele 10 katlı çapraz geçerleme | %98,22 |
| Denek gruplu 10 katlı çapraz geçerleme | %95,04 ± 3,53 |

Rastgele bölmede aynı kişinin örtüşen pencereleri hem eğitime hem teste düşüyor, model kişiyi önceden tanımış oluyor. Uygulamayı yeni bir kullanıcı indireceği için bakılması gereken sayı %95-96. Bazı kişilerde %88'e kadar iniyor.

### Daha az öznitelik

| Ön işleme | Öznitelik | Doğruluk |
|---|---|---|
| Ölçeklemesiz | 561 | %95,52 |
| StandardScaler | 561 | %95,62 |
| Korelasyon filtresi (>0,95) | 253 | %94,30 |
| PCA (%95 varyans) | 102 | %93,08 |

## iPhone uygulaması

```
CoreMotion (50 Hz) → 128 örneklik pencere → 117 öznitelik → doğrusal SVM → aktivite
```

561 özniteliği Swift'te birebir hesaplamak yerine ham sinyalden 117 basit öznitelik çıkardım. Aynı formüller `features.py` ve `Features.swift` içinde yazılı, testler ikisinin aynı sayıyı verdiğini kontrol ediyor.

| Model (9 yeni kişi) | Doğruluk |
|---|---|
| 561 öznitelik, doğrusal | %96,17 |
| 117 öznitelik, RBF | %93,79 |
| **117 öznitelik, doğrusal (uygulamadaki)** | **%92,77** |

Model 6 × 117 ağırlık, 6 sabit ve ölçekleme değerlerinden oluşuyor (19 KB JSON). Uygulamada canlı tanıma, günlük süreler, etiketli veri kaydı ve sensörsüz cihaz için demo modu var.

```bash
cd ios && xcodegen generate && open HAR.xcodeproj
```

```bash
cd ios/HARCore && swift test
```

Modeli yeniden eğitmek için: `python train_ios.py "UCI HAR Dataset"`

**Henüz gerçek iPhone'da doğrulanmadı.** Simülatörde hareket sensörü yok, orada yalnızca demo modu denendi. Eğitim verisi Android telefondan ve gürültü filtresinden geçmiş; iOS'ta eksen yönleri ve filtre farkı sonucu düşürebilir.

### Kendi verinle sınamak

Uygulamanın "Kayıt" sekmesinde aktivite ve telefonun yerini (bel, cep, el) seçip kayıt al, CSV'leri bilgisayara gönder:

```bash
python evaluate_recordings.py kayitlar/
```

## Oturma ve ayakta durma: işe yaramayan iki deneme

| Deneme | Sonuç |
|---|---|
| Son k pencerenin skorlarını ortalamak | Eğitim kümesindeki çapraz geçerlemede k arttıkça doğruluk düştü (%91,4 → %86,7). Uygulamada k=1. |
| [HAPT](https://archive.ics.uci.edu/dataset/341) (CC BY 4.0) ile geçişleri öğrenip son duruşu hatırlamak | Oturma/ayakta durma doğruluğu %87,9'dan %73,8'e düştü (`posture_hapt.py`). |

İkinci denemede muhtemel neden, yanlış tanınan tek bir geçişin sonraki pencereleri yanlış duruşa kilitlemesi. Bunu ayrıca ölçmedim.

## Sıradaki adımlar

- Gerçek iPhone'da bel, cep ve el için veri toplayıp ölçmek
- Gerekirse bu verilerle modeli yeniden eğitmek
- Duruş için ikinci bir bilgi kaynağı (örneğin Apple Watch) denemek

## Kaynak

D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz, "A Public Domain Dataset for Human Activity Recognition Using Smartphones", ESANN 2013.

## Lisans

Kod [MIT lisansı](LICENSE) ile paylaşılıyor. `ios/` altındaki örnek pencereler UCI HAR veri setinden alınmıştır ve o veri setinin CC BY 4.0 lisansına tabidir.
