\# Diyabetik Retinopati Sınıflandırması



\## Proje Hakkında



Bu proje, retina fundus görüntülerinden diyabetik retinopati sınıflandırması gerçekleştirmek amacıyla geliştirilmiştir.



Proje kapsamında görüntüler üç sınıfa ayrılmıştır:



\- \*\*Healthy:\*\* Retinopati belirtisi bulunmayan görüntüler

\- \*\*NPDR:\*\* Non-Proliferative Diabetic Retinopathy

\- \*\*PDR:\*\* Proliferative Diabetic Retinopathy



Sınıflandırma için ImageNet üzerinde önceden eğitilmiş EfficientNetB0 derin öğrenme modeli kullanılmıştır.



\## 1. Problem ve Proje Amacı



Diyabetik retinopati, retina görüntülerinde çeşitli değişikliklere neden olabilen bir göz hastalığıdır.



Bu projenin amacı, retina fundus görüntülerini kullanarak diyabetik retinopati sınıflarını otomatik olarak ayırt edebilen bir derin öğrenme modeli geliştirmek ve modelin performansını değerlendirmektir.



\## 2. Veri Seti ve Veri Stratejisi



Projede kullanılan veri seti:



\*\*Dataset from fundus images for the study of diabetic retinopathy\*\*



\- Veri kaynağı: \[Zenodo](https://zenodo.org/records/4891308)

\- DOI: 10.5281/zenodo.4891308

\- Toplam görüntü sayısı: 1.437

\- Görüntü türü: RGB retina fundus görüntüleri



Veri setindeki orijinal sınıflar, proje kapsamında üç ana sınıfta birleştirilmiştir.



| Sınıf | Görüntü Sayısı |

|---|---:|

| Healthy | 711 |

| NPDR | 465 |

| PDR | 261 |

| \*\*Toplam\*\* | \*\*1.437\*\* |



\### Veri Bölme



Veri seti eğitim, doğrulama ve test kümelerine ayrılmıştır.



| Veri kümesi | Görüntü sayısı |

|---|---:|

| Eğitim | 1.004 |

| Doğrulama | 216 |

| Test | 217 |

| \*\*Toplam\*\* | \*\*1.437\*\* |



Sınıf dağılımını korumak ve benzer/tekrarlı görüntülerin farklı kümelere dağılma riskini azaltmak amacıyla duplicate-aware stratified split yaklaşımı kullanılmıştır.



Rastgelelik değeri: 42



\## 3. Veri İnceleme



Veri seti üzerinde sınıf dağılımı ve görüntü özellikleri incelenmiştir.



Görüntüler RGB formatındadır ve model giriş boyutuna uygun olarak 224 × 224 piksele yeniden boyutlandırılmıştır.



Veri inceleme çıktıları ve veri bölme kodu proje dosyalarında bulunmaktadır.



\## 4. Model Seçimi



Sınıflandırma görevi için EfficientNetB0 mimarisi seçilmiştir.



Model seçiminde önceden eğitilmiş ağırlıkların kullanılabilmesi ve görüntü sınıflandırma görevlerine uygun olması dikkate alınmıştır.



İlk deneyde:



\- ImageNet önceden eğitilmiş ağırlıkları kullanılmıştır.

\- Temel EfficientNetB0 katmanları dondurulmuştur.

\- Global Average Pooling ve Dropout katmanları eklenmiştir.

\- Üç sınıflı Softmax çıktı katmanı kullanılmıştır.



\## 5. Baseline ve İlk Deney



\### Baseline



Baseline model, test kümesindeki tüm görüntüleri çoğunluk sınıfı olan Healthy olarak tahmin etmiştir.



| Metrik | Baseline |

|---|---:|

| Accuracy | 0.4931 |

| Macro F1 | 0.2202 |



\### İlk EfficientNetB0 Deneyi



İlk deneyde yalnızca sınıflandırma katmanı bir epoch boyunca eğitilmiştir.



| Parametre | Değer |

|---|---|

| Epoch | 1 |

| Batch size | 4 |

| Optimizer | Adam |

| Learning rate | 0.0001 |

| Loss function | Sparse Categorical Crossentropy |

| Görüntü boyutu | 224 × 224 |

| Eğitim ortamı | WSL2 Ubuntu, CPU |



\### Eğitim Sonuçları



| Metrik | Değer |

|---|---:|

| Train Accuracy | 0.5687 |

| Validation Accuracy | 0.6296 |



\## 6. Değerlendirme ve Hata Analizi



EfficientNetB0 modeli test kümesindeki 217 görüntü üzerinde değerlendirilmiştir.



\### Test Sonuçları



| Metrik | Değer |

|---|---:|

| Accuracy | 0.6636 |

| Macro Precision | 0.6698 |

| Macro Recall | 0.5447 |

| Macro F1 | 0.5467 |



\### Sınıf Bazlı Sonuçlar



| Sınıf | Precision | Recall | F1-score |

|---|---:|---:|---:|

| Healthy | 0.68 | 0.96 | 0.80 |

| NPDR | 0.60 | 0.47 | 0.53 |

| PDR | 0.73 | 0.20 | 0.31 |



\### Baseline Karşılaştırması



| Metrik | Baseline | EfficientNetB0 |

|---|---:|---:|

| Accuracy | 0.4931 | 0.6636 |

| Macro F1 | 0.2202 | 0.5467 |



EfficientNetB0 modeli baseline'a göre daha yüksek Accuracy ve Macro F1 değerleri elde etmiştir.



\### Hata Analizi



Test kümesinde toplam 73 görüntü yanlış sınıflandırılmıştır.



Gözlemlenen hata örüntüleri:



\- PDR görüntülerinin NPDR olarak tahmin edilmesi

\- PDR görüntülerinin Healthy olarak tahmin edilmesi

\- NPDR görüntülerinin Healthy olarak tahmin edilmesi



Bu sonuçlar, modelin özellikle hastalık sınıflarını ayırt etme konusunda geliştirilmesi gerektiğini göstermektedir.



\## Kullanılan Teknolojiler



\- Python

\- TensorFlow / Keras

\- EfficientNetB0

\- Pandas

\- NumPy

\- Scikit-learn



\## Proje Durumu



Proje kapsamında 6. aşamaya kadar olan çalışmalar gerçekleştirilmiştir. İlk model deneyi, baseline karşılaştırması ve test kümesi üzerinde hata analizi tamamlanmıştır.



\## Veri Seti Kaynağı



Dataset from fundus images for the study of diabetic retinopathy.



https://zenodo.org/records/4891308



DOI: 10.5281/zenodo.4891308



\## Etik Kullanım



Bu proje akademik araştırma ve eğitim amacıyla geliştirilmiştir. Model klinik tanı veya tıbbi karar verme amacıyla kullanılmamalıdır.



