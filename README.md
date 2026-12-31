# iPhone sensörlerinden aktivite tanıma (SVM)

Telefonun ivmeölçeri ve jiroskopu, o an yürüyor mu, merdiven mi çıkıyor, yoksa oturuyor mu olduğunu anlamaya yetiyor mu? Bu projede bunu Destek Vektör Makineleri ile denedim. Amacım, iOS'ta cihazın içinde çalışabilecek kadar hafif bir model bulmaktı.

Eğitimde hiç görülmemiş 9 kişide sonuç: **RBF çekirdek ile %95,62**, **doğrusal çekirdek ile %96,17** doğruluk.

> Bu depo modeli eğiten ve değerlendiren Python kodunu içerir. İçinde henüz bir iOS uygulaması yok; aşağıdaki iOS bölümü modelin telefona nasıl taşınacağını anlatıyor.

Ayrıntılı anlatım: [proje raporu ve sunumu (PDF)](rapor.pdf)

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

## iOS tarafında nasıl çalışır?

```
CoreMotion (50 Hz)  →  128 örneklik pencere  →  561 öznitelik  →  ölçekleme  →  SVM  →  aktivite
```

1. **Sensör:** `CMMotionManager` ile 50 Hz veri alınır. `deviceMotion`, yerçekimi ve kullanıcı ivmesini ayrı verir. Veri setindeki filtreler farklı olduğu için eğitimdekiyle aynı ön işlemeyi uygulamak gerekir.
2. **Öznitelik:** En zor kısım burası. 561 özniteliğin Swift'te (Accelerate / vDSP ile FFT) veri setindekiyle aynı şekilde hesaplanması gerekiyor. Daha pratik yol, az sayıda öznitelik seçip modeli onlarla yeniden eğitmek.
3. **Model:** Doğrusal SVM telefon için uygun aday. scikit-learn'ün `SVC` sınıfı 6 sınıf için 15 ikili karar kurar, yani 15 × 561 ağırlık ve 15 sabit; `Float` olarak yaklaşık 34 KB. Swift'te 15 iç çarpım ve oylama ile yazılabilir. RBF modeli 1115 destek vektörü sakladığı için birkaç MB tutar.
4. **Gizlilik:** Hesap telefonda yapılır, hareket verisinin sunucuya gitmesi gerekmez.

Kullanım fikirleri: gün içinde ne kadar hareketsiz kalındığını gösteren bir sağlık uygulaması, rehabilitasyon takibi, yaşlı bakımında uzun hareketsizlik uyarısı.

## Sıradaki adımlar

- Az öznitelikli modeli eğitip Swift'e taşımak
- iPhone'da, telefon cepte ve eldeyken veri toplayıp doğrulamak
- Oturma / ayakta durma için önceki pencereleri de hesaba katmak

## Kaynak

D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz, "A Public Domain Dataset for Human Activity Recognition Using Smartphones", ESANN 2013.
