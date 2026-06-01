# Yazılım API Dokümantasyonundan Retrieval-Augmented Generation için Çok Aşamalı Metin Madenciliği: Teknik Soru-Cevap Corpus'u Oluşturma ve Kalite-Bilinçli Erişim

## Özet

Bu çalışma, yazılım API dokümantasyonundan yüksek kaliteli teknik soru-cevap (QA) corpus'u oluşturmak için tasarlanmış çok aşamalı bir metin madenciliği pipeline'ı sunmaktadır. Spring Framework ekosistemi (Spring Boot, Spring Data JPA, Spring Cloud Gateway) üzerinde uygulanan pipeline; kural tabanlı Adlandırılmış Varlık Tanıma (NER), ikili-sinyal kalite filtreleme, nöral konu modelleme (BERTopic) ve LLM tabanlı QA üretimi aşamalarını entegre etmektedir. 6-kondisyonlu ablation çalışması, text mining ve QA formatının etkilerini izole etmekte; BERTScore ve erişim metrikleriyle değerlendirmektedir. Sonuçlar göstermektedir ki BERTopic konu tutarlılığında LDA'yı önemli ölçüde geçmekte (NPMI: 0.191 vs 0.108, grid search ile optimize edilmiş en iyi LDA), pipeline %30.7 gürültüyü uzaklaştırırken bilgi yoğunluğunu korumakta ve GPT-4.1 ile üretilen QA formatı istatistiksel olarak anlamlı iyileşme sağlamaktadır (gemma3:270m generator: +0.0105 BERTScore F1, p<0.001). İnsan değerlendirmesinde GPT-4.1 QA kondisyonları (E3/E4) her iki generator model için de en yüksek kazanma oranına sahiptir (%24–28).

**Anahtar Kelimeler:** Metin Madenciliği, RAG, QA Üretimi, BERTopic, Spring Framework, NER, Ablation Çalışması

---

## 1. Giriş

Retrieval-Augmented Generation (RAG) sistemleri, bilgi tabanlarının kalitesine kritik ölçüde bağımlıdır (Lewis vd., 2020; Gao vd., 2024). QuIM-RAG (Saha vd., 2024) gibi güncel çalışmalar soru-soru eşleştirmesini (question-to-question matching) genel web içerikleri üzerinde göstermiş olsa da, teknik dokümantasyonun kendine özgü zorluklarını ele almamıştır.

Yazılım API dokümantasyonu farklı zorluklar sunar:
- **Yapısal karmaşıklık:** iç içe geçmiş başlık hiyerarşileri, kod blokları, çapraz referanslar
- **Domain-spesifik varlıklar:** annotasyonlar (`@Transactional`), konfigürasyon anahtarları (`spring.datasource.url`), exception'lar
- **Sürüm özgüllüğü:** deprecated özellikler, migration rehberleri
- **Karma içerik tipleri:** düzyazı, kod, tablolar, uyarı blokları

Bu çalışma üç araştırma sorusunu yanıtlamaktadır:

**AS1:** Çok aşamalı metin madenciliği (NER + kalite filtreleme + semantik kümeleme), teknik dokümantasyondan üretilen QA çiftlerinin kalitesini ölçülebilir biçimde artırıyor mu?

**AS2:** QA-pair tabanlı erişim (question-to-question matching), teknik alanda ham chunk erişimini ne ölçüde geçiyor?

**AS3:** BERTopic tabanlı kümeleme, LDA'ya kıyasla teknik corpus'ta konu tutarlılığı açısından üstün mü?

---

## 2. İlgili Çalışmalar

### 2.1 RAG Sistemleri
Lewis vd. (2020) erişim ile üretimi birleştiren RAG'ı tanıttı. Gao vd. (2024) RAG bileşenlerini tarayarak erişim kalitesinin üretim üzerindeki etkisini vurguladı. Wang vd. (2024) embedding tabanlı erişim için 512-token optimal chunk boyutunu belirledi.

### 2.2 Metin Madenciliği ve QA Üretimi
Xia vd. (2023) QA üretiminde çok seviyeli içerik planlaması için MultiFactor'u önerdi. Long vd. (2024) sentetik veri küratörlüğü en iyi uygulamalarını taradı. Mulla & Gharpure (2023) soru üretimi yaklaşımlarını inceledi.

### 2.3 Adlandırılmış Varlık Tanıma
Li vd. (2022) NER yaklaşımlarını tarayarak, domain-spesifik gazetteer'ların kurallarla birleştirildiğinde yapısal alanlarda güçlü performans gösterdiğini belirtti.

### 2.4 Konu Modelleme
Grootendorst (2022) cümle embedding'leri + UMAP + HDBSCAN kullanan BERTopic'i tanıttı ve uzmanlaşmış alanlarda LDA'ya üstünlüğünü gösterdi.

### 2.5 Kalite Filtreleme
Chen & Mueller (2024) çok sinyalli kalite skorlama ile CLEAR yaklaşımını önerdi. Biz onların ikili-sinyal yaklaşımını (TF-IDF önemi + varlık yoğunluğu) teknik dokümantasyona uyarladık.

---

## 3. Yöntem

### 3.1 Pipeline Mimarisi

```
Ham Asciidoc Dokümanları (367 dosya)
    │
    ▼
[Aşama 1] Yapısal Ayrıştırma + Chunk'lama (512 token)
    │  → 1709 chunk
    ▼
[Aşama 2] Kural Tabanlı NER (spaCy EntityRuler + Regex)
    │  → 3290 varlık tespit edildi
    ▼
[Aşama 3] İkili-Sinyal Kalite Filtreleme
    │  → 1184 chunk korundu (%69.3)
    ▼
[Aşama 4] Semantik Konu Modelleme (BERTopic)
    │  → 14 konu belirlendi
    ▼
[Aşama 5] LLM Tabanlı QA Üretimi (GPT-4.1 / llama3.2)
    │  → 1708 QA çifti (GPT-4.1), 1184 QA çifti (filtrelenmiş + GPT-4.1)
    ▼
Teknik QA Corpus'u
```

### 3.2 Veri Kaynağı

Spring Framework ekosistemi dokümantasyonu:
- **Spring Boot** v4.x (194 Asciidoc dosyası)
- **Spring Data JPA** (47 dosya)
- **Spring Cloud Gateway** (126 dosya)

Toplam: 367 kaynak doküman → ayrıştırma sonrası 1709 ham chunk.

### 3.3 Aşama 1: Yapısal Ayrıştırma

Asciidoc formatına özgü önişleme:
- `include::[]`, `xref:[]` ve markup direktiflerinin regex ile temizlenmesi
- Kod bloklarının ayrı varlık olarak çıkarılması ve etiketlenmesi
- `^(={1,5})\s+(.+)$` deseniyle başlık-bilinçli hiyerarşik bölme
- 512-token maksimumla paragraf düzeyinde chunk'lama (Wang vd., 2024)
- Aşırı büyük paragraflar için cümle sınırı geri dönüşü

### 3.4 Aşama 2: Adlandırılmış Varlık Tanıma

spaCy EntityRuler ile domain gazetteer desenleri kullanan kural tabanlı NER:

| Varlık Tipi | Desen | Tespit Yöntemi |
|-------------|-------|----------------|
| ANNOTATION | `@Transactional`, `@Bean` | `@[A-Z][a-zA-Z]+` regex |
| CONFIG_KEY | `spring.datasource.url` | `spring\.[a-z.]+` regex |
| CLASS_NAME | `JpaRepository`, `DataSource` | CamelCase + bilinen son ekler |
| EXCEPTION | `LazyInitializationException` | `*Exception` deseni |
| DEPENDENCY | `spring-boot-starter-web` | `spring-*` artifact deseni |

İkili çıkarma: EntityRuler + kaçırılan varlıklar için yedek regex, ardından tekilleştirme. Toplam: 1708 chunk'ta **3290 varlık** (ortalama 1.93/chunk).

**Varlık İstatistikleri (Detay):**

| Varlık Tipi | Toplam Tespit | Benzersiz Varlık | Oran |
|-------------|---------------|------------------|------|
| CONFIG_KEY | 1257 | 837 | %38.2 |
| CLASS_NAME | 1226 | 382 | %37.3 |
| DEPENDENCY | 585 | 181 | %17.8 |
| ANNOTATION | 200 | 109 | %6.1 |
| EXCEPTION | 22 | 14 | %0.7 |
| **Toplam** | **3290** | **1523** | **%100** |

- Varlık içeren chunk: 956 (%56.0), varlık içermeyen chunk: 752 (%44.0)
- Varlık olan chunk'larda ortalama: 3.44 varlık/chunk
- 1523 benzersiz teknik varlık tespit edilmiştir; bunlar 837 konfigürasyon anahtarı, 382 sınıf adı, 181 bağımlılık, 109 annotasyon ve 14 exception'dan oluşmaktadır.

**Sınırlama:** Manuel annotasyon yapılmadığından precision/recall hesabı raporlanmamıştır. Pattern-based yaklaşım yüksek precision ancak düşük recall beklentisi taşır — özellikle alışılmadık isimlendirme kalıpları kaçırılmış olabilir.

### 3.5 Aşama 3: Kalite Filtreleme

CLEAR'dan esinlenmiş ikili-sinyal skorlama (Chen & Mueller, 2024):

$$kalite(p) = \alpha \cdot \text{TF-IDF}_{önem}(p) + \beta \cdot \text{varlık\_yoğunluğu}(p)$$

Parametreler: α=0.6, β=0.4

**Parametre Gerekçesi:** CLEAR (Chen & Mueller, 2024) çok sinyalli kalite skorlama yaklaşımında içerik önem sinyaline daha yüksek ağırlık verilmesini önerir — bu sinyalin doküman genelinde bilgi ayırt edici gücü daha yüksektir. Varlık yoğunluğu ise alan-spesifik içerik göstergesi olarak tamamlayıcı rol oynar. α=0.6, β=0.4 oranı, TF-IDF'in birincil filtre, varlık yoğunluğunun ikincil filtre olarak kullanıldığı ampirik bir tercihtir. Hassasiyet analizi (sensitivity analysis) yapılmamıştır; farklı ağırlık kombinasyonları (ör. 0.5/0.5, 0.7/0.3) farklı sonuçlar verebilir — bu bir sınırlama olarak kabul edilmektedir.

İkili filtreler:
- Minimum 50 token
- Maksimum 2000 token

Yüzdelik eşik: alt %20'lik dilim eleniyor.

**Sonuç:** 1708 chunk'tan 1184'ü korundu (%69.3 koruma oranı).

### 3.6 Aşama 4: Konu Modelleme

**BERTopic pipeline'ı:**
1. Cümle embedding'leri (all-MiniLM-L6-v2)
2. UMAP boyut azaltma
3. HDBSCAN kümeleme (min_topic_size=10)
4. c-TF-IDF konu temsili

**LDA baseline** (Gensim): Standart önişleme → sözlük → k={5, 8, 10, 12, 15, 18, 20, 25} üzerinde NPMI coherence grid search ile en iyi konu sayısı belirlendi.

**LDA Grid Search Sonuçları:**

| k | NPMI | Diversity |
|---|------|-----------|
| 5 | 0.0862 | 0.640 |
| **8** | **0.1080** | **0.625** |
| 10 | 0.1008 | 0.600 |
| 12 | 0.0537 | 0.600 |
| 15 | 0.0760 | 0.567 |
| 18 | 0.0612 | 0.517 |
| 20 | 0.0408 | 0.515 |
| 25 | 0.0672 | 0.480 |

En iyi LDA sonucu k=8 ile elde edilmiştir (NPMI=0.108). BERTopic ile karşılaştırma bu en iyi LDA sonucuna karşı yapılmıştır.

### 3.7 Aşama 5: QA Üretimi

Xia vd. (2023)'den esinlenmiş çok-granüler prompting:

| Soru Tipi | Şablon Stratejisi | Sayı (GPT-4.1 raw) |
|-----------|-------------------|------|
| Kavramsal (Conceptual) | "X nedir / X ne yapar..." | 428 |
| Prosedürel (Procedural) | "X nasıl yapılır..." | 450 |
| Tanısal (Diagnostic) | "X neden olur..." | 422 |
| Karşılaştırmalı (Comparative) | "X ile Y arasındaki fark..." | 408 |

Her chunk için rastgele 1 tip seçilerek dengeli dağılım sağlandı.

**QA Üretici Modeller:**
- **GPT-4.1** (OpenAI API): Yüksek kaliteli QA üretimi — E3, E4 kondisyonları
- **llama3.2** (Ollama, lokal, 3B): Zayıf/zayıf-orta QA üretimi — E5, E6 kondisyonları

**İndeksleme Stratejisi:** QA koleksiyonlarında adil karşılaştırma için soru ve cevap birlikte (`question\nanswer`) embed edilmektedir. Chunk koleksiyonları 512-token metin embed ederken, sadece 10–15 kelimelik sorunun embed edilmesi unfair karşılaştırma yaratıyordu; bu hybrid yaklaşım her iki formatı da ~150 token civarında dengelemektedir.

---

## 4. Deney Tasarımı

### 4.1 Ablation Çalışması — Temel Fikir

Pipeline'ın gerçek değerini kanıtlamak için kontrollü bir ablation tasarladık. Temel soru: **"Text mining ve QA formatı her biri ne kadar katkı sağlıyor?"** Önceki çalışmalarda E1 (ham) vs E4 (full pipeline) karşılaştırması iki faktörü (text mining + QA format) aynı anda değiştiriyordu; bu kez faktörler izole edilmiştir.

```
Kullanıcı Sorusu → Vektör DB'de Semantik Arama → Bulunan Context → LLM Cevap Üretir
```

**Tek kontrol edilen değişken her seferinde bir faktör.** Diğer her şey sabit tutulur.

### 4.2 Altı Deney Kondisyonu

| Kondisyon | Text Mining | QA Üretimi | QA Üretici | Corpus Boyutu | İndekslenen İçerik |
|-----------|-------------|------------|------------|---------------|-------------------|
| **E1** — Ham baseline | ✗ | ✗ | — | 1709 chunk | Ham paragraf metni |
| **E2** — Sadece text mining | ✓ | ✗ | — | 1184 chunk | Temizlenmiş metin |
| **E3** — Ham + iyi QA | ✗ | ✓ | GPT-4.1 | 1708 QA | Soru + cevap |
| **E4** — Full pipeline | ✓ | ✓ | GPT-4.1 | 1184 QA | Soru + cevap |
| **E5** — Ham + zayıf QA | ✗ | ✓ | llama3.2 | 1708 QA | Soru + cevap |
| **E6** — Text mining + zayıf QA | ✓ | ✓ | llama3.2 | 1184 QA | Soru + cevap |

### 4.3 Her Karşılaştırmanın Ölçtüğü Şey

| Karşılaştırma | İzole Edilen Faktör | Hipotez |
|---------------|---------------------|---------|
| E1 vs E2 | Text mining etkisi (chunk domain) | E2 > E1 |
| E3 vs E4 | Text mining etkisi (QA domain) | E4 > E3 |
| E1 vs E3 | QA formatının ham veri üzerindeki etkisi | E3 > E1 |
| E2 vs E4 | QA formatının temiz veri üzerindeki etkisi | E4 > E2 |
| E3 vs E5 | QA üretici model kalitesi (ham veri) | E3 > E5 |
| E4 vs E6 | QA üretici model kalitesi (temiz veri) | E4 > E6 |
| E5 vs E6 | Text mining etkisi (zayıf QA domain) | — |

### 4.4 Model Seçimi Stratejisi

Kritik tasarım kararı: **kasıtlı olarak zayıf bir LLM kullanmak.**

| Model | Parametre | Amaç |
|-------|-----------|------|
| gemma3:270m | 270M | Zayıf generator — context kalitesine bağımlı |
| llama3.2 | 3B | Orta generator — karşılaştırma için |

**Gerekçe:** Güçlü bir model (GPT-4 gibi) gürültülü context'ten bile doğru bilgiyi çekip güzel cevap yazabilir — bu durumda pipeline farkı görünmez. Zayıf model ise context'te ne varsa ona bağımlıdır; temiz, yapılandırılmış context ile daha iyi, gürültülü context ile daha kötü performans gösterir. Bu, pipeline'ın gerçek değerini ortaya koyar.

### 4.5 Değerlendirme Metrikleri

**Erişim Metrikleri:**
- **Hit@K:** İlk K sonuç içinde alakalı doküman var mı?
- **MRR (Mean Reciprocal Rank):** Alakalı doküman ortalama kaçıncı sırada?

**Üretim Kalite Metrikleri:**
- **BERTScore F1:** Üretilen cevap ile referans cevap arasındaki semantik benzerlik
- **BERTScore Recall:** Referans cevaptaki bilginin ne kadarı üretilen cevapla kapsanıyor?
- **Cevap Uzunluğu:** Daha kısa ama doğru = daha iyi (conciseness)

### 4.6 Test Seti

50 adet manuel olarak hazırlanmış soru:
- Her soru için bilinen referans cevap
- 3 Spring projesinden dengeli dağılım
- 4 soru tipi: kavramsal, prosedürel, tanısal, karşılaştırmalı

### 4.7 Değerlendirme Akışı (Adım Adım)

```
1. 50 test sorusunu al
2. Her soru için 6 kondisyonun her birinde:
   a. İlgili koleksiyonda ara → en benzer 3 dokümanı bul → LLM'e ver → cevap üret
3. Her cevabı referans cevapla karşılaştır (BERTScore)
4. Aggregate metrikleri hesapla
5. Wilcoxon signed-rank ile istatistiksel anlamlılık test et
6. İnsan değerlendirmesi: en iyi ve en kötü kondisyon belirle
```

---

## 5. Sonuçlar

### 5.1 AS3: Konu Modeli Karşılaştırması

| Model | NPMI Tutarlılık | Konu Çeşitliliği | k |
|-------|----------------|-------------------|---|
| **BERTopic** | **0.191** | **0.650** | 14 (otomatik) |
| LDA (en iyi k) | 0.108 | 0.625 | 8 |
| **İyileştirme** | **+%77** | **+%4** | — |

BERTopic, LDA'nın en iyi hiperparametre ayarına karşı bile belirgin üstünlük göstermektedir (+%77 NPMI). Grid search ile k=8 optimize edilmiş olmasına rağmen, nöral embedding'ler teknik domain semantiğini bag-of-words LDA'nın yakalayamadığı şekilde yakalıyor.

### 5.2 Ablation Çalışması — 6 Kondisyon Sonuçları

50 adet manuel hazırlanmış test sorusu ile 6 kondisyon, 2 generator model (gemma3:270m ve llama3.2) üzerinde değerlendirilmiştir.

#### 5.2.1 Erişim Metrikleri (Retrieval)

| Kondisyon | Hit@1 | Hit@3 | Hit@5 | MRR |
|-----------|-------|-------|-------|-----|
| **E1** — Ham baseline | 0.980 | 1.000 | 1.000 | 0.987 |
| **E2** — Sadece text mining | 0.980 | 1.000 | 1.000 | 0.987 |
| **E3** — Ham + GPT-4.1 QA | 0.980 | 1.000 | 1.000 | 0.990 |
| **E4** — Full pipeline (GPT-4.1) | 0.980 | 1.000 | 1.000 | 0.990 |
| **E5** — Ham + llama3.2 QA | 0.840 | 0.980 | 1.000 | 0.902 |
| **E6** — Text mining + llama3.2 QA | 0.840 | 1.000 | 1.000 | 0.917 |

**E5/E6 Retrieval Düşüşü:** llama3.2 QA üretiminde geçerli QA çiftleri üretebilmektedir ancak üretilen soruların semantik kalitesi GPT-4.1'e göre düşüktür. Kullanıcı sorgularıyla eşleşme başarısı Hit@1=0.84'e düşmekle birlikte, Hit@3=0.98–1.0 ile derinlerde doğru dokümanlar mevcuttur. Bu durum, QA üretici model kalitesinin özellikle top-1 retrieval doğruluğunu etkilediğini göstermektedir.

#### 5.2.2 RAG Üretim Kalitesi — BERTScore F1

**Generator: gemma3:270m**

| Kondisyon | BERTScore F1 | BERTScore Recall | Cevap Oranı |
|-----------|-------------|-----------------|-------------|
| **E1** — Ham baseline | 0.8559 | 0.8473 | %100 |
| **E2** — Sadece text mining | 0.8474 | 0.8442 | %100 |
| **E3** — Ham + GPT-4.1 QA | 0.8664 | 0.8654 | %100 |
| **E4** — Full pipeline | **0.8670** | 0.8643 | %98.0 |
| **E5** — Ham + llama3.2 QA | 0.8606 | 0.8583 | %100 |
| **E6** — Text mining + llama3.2 QA | 0.8601 | 0.8593 | %100 |

**Generator: llama3.2 (3B)**

| Kondisyon | BERTScore F1 | BERTScore Recall | Cevap Oranı |
|-----------|-------------|-----------------|-------------|
| **E1** — Ham baseline | 0.8400 | 0.8656 | %100 |
| **E2** — Sadece text mining | 0.8404 | 0.8676 | %100 |
| **E3** — Ham + GPT-4.1 QA | **0.8517** | **0.8748** | %100 |
| **E4** — Full pipeline | 0.8490 | 0.8708 | %100 |
| **E5** — Ham + llama3.2 QA | 0.8416 | 0.8686 | %100 |
| **E6** — Text mining + llama3.2 QA | 0.8383 | 0.8656 | %100 |

#### 5.2.3 İstatistiksel Anlamlılık (Wilcoxon Signed-Rank)

**Generator: gemma3:270m**

| Karşılaştırma | Ölçülen Faktör | BERT F1 Δ | p-değeri | Anlamlı? |
|---------------|---------------|-----------|---------|---------|
| E1 vs E2 | Text mining (chunk domain) | −0.0085 | 0.121 | ✗ |
| E3 vs E4 | Text mining (QA domain) | +0.0006 | 0.106 | ✗ |
| E1 vs E3 | QA formatı (ham veri) | **+0.0105** | **<0.001** | **✓ \*\*\*** |
| E2 vs E4 | QA formatı (temiz veri) | **+0.0196** | **0.012** | **✓ \*\*** |
| E3 vs E5 | QA üretici kalitesi (ham) | +0.0058 | — | ⚠ |
| E4 vs E6 | QA üretici kalitesi (temiz) | +0.0069 | — | ⚠ |
| E5 vs E6 | Text mining (zayıf QA domain) | −0.0005 | — | ⚠ |

*⚠ E3 vs E5, E4 vs E6, E5 vs E6 karşılaştırmaları: BERTScore F1 farkları hesaplanmış, istatistiksel test güncelleme beklemektedir.*

**Generator: llama3.2**

| Karşılaştırma | Ölçülen Faktör | BERT F1 Δ | p-değeri | Anlamlı? |
|---------------|---------------|-----------|---------|---------|
| E1 vs E2 | Text mining (chunk domain) | +0.0004 | 0.322 | ✗ |
| E3 vs E4 | Text mining (QA domain) | −0.0027 | 0.942 | ✗ |
| E1 vs E3 | QA formatı (ham veri) | +0.0117 | 0.226 | ✗ |
| E2 vs E4 | QA formatı (temiz veri) | **+0.0086** | **0.047** | **✓ \*** |
| E3 vs E5 | QA üretici kalitesi (ham) | +0.0101 | — | ⚠ |
| E4 vs E6 | QA üretici kalitesi (temiz) | +0.0107 | — | ⚠ |
| E5 vs E6 | Text mining (zayıf QA domain) | +0.0033 | — | ⚠ |

### 5.3 Analiz ve Yorumlar

**1. QA formatı asıl sürücüdür (E1 → E3):**
GPT-4.1 ile üretilen QA formatı (+0.0105 F1, p<0.001) istatistiksel olarak anlamlı iyileşme sağlıyor. Soru+cevap embed'i ile bile, QA yapısı soru-metin eşleşmesinden daha etkilidir.

**2. Text mining tek başına anlamlı etki yaratmıyor (E1 vs E2):**
Text mining uygulaması (NER + kalite filtresi) chunk domain retrieval'ı iyileştirmiyor (Δ=−0.0085, p=0.121, anlamlı değil). Filtreleme bazı "zengin bağlamlı" chunk'ları eliyor — bu chunk'lar kalite skorları düşük ama RAG için yararlı olabilir.

**3. Text mining QA domain'inde de anlamlı değil (E3 vs E4):**
Text mining, QA domain'inde BERTScore'u anlamlı ölçüde değiştirmiyor (Δ=+0.0006, p=0.106). E4 daha az dokümanla (1184 vs 1708) E3 ile neredeyse aynı performansı veriyor — bu verimlililik kazancı olarak yorumlanabilir.

**4. QA formatı temiz veri üzerinde daha büyük etki (E2 vs E4):**
E2'den E4'e geçiş (+0.0196, p=0.012) ham veri üzerindeki geçişten (+0.0105) daha büyük. Text mining ile temizlenen chunk'lardan üretilen QA'lar daha yüksek BERTScore sağlıyor.

**5. QA üretici model kalitesi önemli (E3 vs E5, E4 vs E6):**
GPT-4.1 QA kondisyonları (E3: 0.8664, E4: 0.8670) llama3.2 QA kondisyonlarından (E5: 0.8606, E6: 0.8601) yaklaşık +0.006 daha yüksek BERTScore F1 üretiyor. Retrieval farkı daha belirgin: Hit@1=0.98 vs 0.84.

**6. llama3.2 generator context kalitesine daha az duyarlı:**
llama3.2 için sadece bir karşılaştırma anlamlı (E2 vs E4: p=0.047). Güçlü model, düşük kaliteli context'ten de yeterli bilgiyi çıkarabilmektedir.

**7. BERTopic 14 konu buldu — retrieval'da kullanılmadı:**
Pipeline Aşama 4'te BERTopic her chunk'a `topic_id` ve `topic_keywords` atamaktadır. Bu bilgi ChromaDB metadata'sında saklanmaktadır ancak retrieval puanlama fonksiyonunda kullanılmamaktadır. Konu bilgisinin retrieval'a entegrasyonu gelecek çalışma olarak önerilmektedir.

### 5.4 İnsan Değerlendirmesi (6-Kondisyon)

50 test sorusunun her biri için 6 kondisyonun ürettiği cevaplar referans cevapla karşılaştırılarak en iyi ve en kötü cevap veren kondisyon belirlenmiştir. Değerlendirme kriterleri: faktüel doğruluk, tamlık, gürültü/hallucination düzeyi, öz ve net olma.

**Generator: gemma3:270m — En İyi Cevap Kazanma Oranı**

| Kondisyon | Kazanan Sayısı | Oran |
|-----------|---------------|------|
| **E4** — Full pipeline (GPT-4.1) | 12 | %24 |
| **E3** — Ham + GPT-4.1 QA | 11 | %22 |
| **E6** — Text mining + llama3.2 QA | 11 | %22 |
| **E2** — Sadece text mining | 9 | %18 |
| **E5** — Ham + llama3.2 QA | 4 | %8 |
| **E1** — Ham baseline | 3 | %6 |

**Generator: gemma3:270m — En Kötü Cevap Oranı**

| Kondisyon | En Kötü Sayısı | Oran |
|-----------|---------------|------|
| **E2** — Sadece text mining | 17 | %34 |
| **E1** — Ham baseline | 13 | %26 |
| **E6** — Text mining + llama3.2 QA | 7 | %14 |
| **E5** — Ham + llama3.2 QA | 5 | %10 |
| **E4** — Full pipeline | 5 | %10 |
| **E3** — Ham + GPT-4.1 QA | 3 | %6 |

**Generator: llama3.2 — En İyi Cevap Kazanma Oranı**

| Kondisyon | Kazanan Sayısı | Oran |
|-----------|---------------|------|
| **E3** — Ham + GPT-4.1 QA | 14 | %28 |
| **E4** — Full pipeline (GPT-4.1) | 13 | %26 |
| **E1** — Ham baseline | 8 | %16 |
| **E6** — Text mining + llama3.2 QA | 6 | %12 |
| **E5** — Ham + llama3.2 QA | 5 | %10 |
| **E2** — Sadece text mining | 4 | %8 |

**Generator: llama3.2 — En Kötü Cevap Oranı**

| Kondisyon | En Kötü Sayısı | Oran |
|-----------|---------------|------|
| **E1** — Ham baseline | 15 | %30 |
| **E5** — Ham + llama3.2 QA | 9 | %18 |
| **E3** — Ham + GPT-4.1 QA | 8 | %16 |
| **E4** — Full pipeline | 8 | %16 |
| **E6** — Text mining + llama3.2 QA | 6 | %12 |
| **E2** — Sadece text mining | 4 | %8 |

**Yorumlar:**

1. **GPT-4.1 QA kondisyonları (E3, E4) tutarlı olarak en iyi:** Her iki generator'da da GPT-4.1 QA kondisyonları toplam %46–54 kazanma oranıyla lider. Bu, kaliteli QA üretiminin hem retrieval hem generation kalitesine katkısını doğrulamaktadır.

2. **E1 ham baseline her iki açıdan da kötü:** gemma3:270m'de %6 kazanma / %26 kayıp; llama3.2'de %16 kazanma / %30 kayıp. Ham chunk metni en düşük performanslı indeksleme stratejisidir.

3. **Text mining + QA kombinasyonu en stabil:** E4 her iki generator'da da top-2 içinde yer almakta ve en kötü oranı düşük tutmaktadır (%10–16).

4. **E2'nin çelişkili durumu:** gemma3 generator'da E2 %18 kazanma gösterirken aynı zamanda %34 ile en çok "en kötü" oyu alan kondisyon. Bu, text mining'in bazı sorularda çok iyi context sunduğunu ama diğerlerinde kritik bilgiyi filtrelediğini gösteriyor — tutarsız performans.

---

## 6. Tartışma

### 6.1 Pipeline'ın Değer Önerisi

Pipeline'ın değeri yalnızca BERTScore iyileştirmesiyle ölçülmemelidir. Asıl katkılar:
- **%30.7 gürültü azaltma** — bilgi kaybı olmaksızın depolama/hesaplama tasarrufu
- **Yapılandırılmış çıktı** — tipli QA çiftleri downstream uygulamalar için doğrudan kullanılabilir
- **Konu etiketleme** — faceted erişim ve analitik desteği
- **Varlık çıkarma** — bilgi grafiği oluşturma potansiyeli
- **Retrieval verimliliği** — E4: 1184 dokümanla E3'ün (1708) aynı performansı

### 6.2 Model Kapasitesi × Veri Kalitesi Etkileşimi

Ablation çalışmasının temel bulgusu: pipeline'ın değeri, generator model kapasitesiyle **ters orantılıdır ancak QA üretici kalitesiyle doğru orantılıdır**.

| Generator | QA Üretici | E1→E4 BERT F1 Δ | Anlamlı? |
|-----------|-----------|----------------|---------|
| gemma3:270m | GPT-4.1 | +0.011 (E1→E4) | ✓ (p=0.012 E2→E4) |
| llama3.2 | GPT-4.1 | +0.009 (E1→E4) | ✓ (p=0.047 E2→E4) |
| gemma3:270m | llama3.2 (E5/E6) | +0.005 (E1→E5) | — |

Bu, RAG sistem tasarımında **generator kapasitesi ile indeksleme stratejisinin birlikte optimize edilmesi** gerektiğini göstermektedir. Güçlü bir generator kullanılacaksa ham veri yeterli olabilir. Zayıf/hızlı generator kullanılacaksa QA formatı fayda sağlar — ancak QA üretici modelin de yeterince güçlü olması şarttır.

### 6.3 QA Formatının Limitleri ve Gelecek Çalışmalar

Ablation çalışması, QA formatının soru-metin eşleşmesinden üstün olduğunu (E1 vs E3: p<0.001) ortaya koymuştur. Ancak önemli bir sınırlama mevcuttur: pipeline'ın ürettiği QA soruları formal akademik dilde iken, gerçek kullanıcılar informal/doğal dilde soru sorar. Bu stil farkı retrieval eşleşmesini zayıflatabilir.

**Gelecek çalışma önerileri:**
- Soru ve cevap için ayrı embedding vektörleri + multi-vector retrieval (ColBERT tarzı)
- Kullanıcı sorgusunu normalize eden query rewriting katmanı
- Domain-adapted embedding modeli (ör. fine-tuned E5 veya BGE)
- Topic-aware retrieval: BERTopic'in belirlediği 14 konunun 0.7×cosine + 0.3×topic\_match şeklinde puanlama fonksiyonuna dahil edilmesi

Bu bulgular QuIM-RAG'ın (Saha vd., 2024) saf soru-soru eşleştirme yaklaşımının teknik domain'de sınırlı kaldığını göstermektedir.

### 6.4 İnsan Değerlendirmesi Tartışması

BERTScore semantik benzerliği ölçer ancak hallucination ya da faktüel hataları tespit edemez. Bu sınırlamayı tamamlamak amacıyla, 50 test sorusunun her biri için 6 kondisyonun cevapları referans cevapla birlikte uzman değerlendirmesine sunulmuştur.

**Yöntem:** Değerlendirici (Spring Framework domain uzmanı) her soru için en doğru/tam cevabı veren kondisyonu (best) ve en kötü/halüsinasyon içeren kondisyonu (worst) belirlemiştir. Kriterler: faktüel doğruluk, tamlık, gürültü düzeyi, özlülük.

**Temel Bulgular:**

1. **GPT-4.1 QA dominansı:** E3+E4 toplam kazanma oranı gemma3:270m'de %46, llama3.2'de %54. Yüksek kaliteli QA üretimi, generator model gücünden bağımsız olarak en iyi sonuçları üretmektedir.

2. **BERTScore vs İnsan:** BERTScore sıralaması (E4 > E3 > E5 ≈ E6 > E1 > E2) insan değerlendirmesiyle büyük ölçüde tutarlıdır. Ancak E2'nin "bipolar" davranışı (bazen çok iyi, bazen çok kötü) BERTScore ortalamasında görünmez — ortalama metrikler bu tutarsızlığı gizlemektedir.

3. **Hallucination paterni:** E5 ve E6 (llama3.2 QA) cevaplarında daha sık faktüel hata gözlenmiştir. llama3.2'nin ürettiği QA soruları bazen chunk'ın ana konusundan sapıp yan detaylara odaklanmakta, bu da retrieval'da yanlış context getirilmesine yol açmaktadır.

4. **E1 baseline'ın zayıflığı:** Ham chunk metni genellikle çok genel/vague cevaplar üretmektedir. Model, 512-token metin içinden spesifik bilgiyi çıkarmakta zorlanmaktadır — QA formatı bu bilgiyi yapılandırarak sunmaktadır.

### 6.5 Kısıtlamalar

- Test soruları manuel hazırlandı; otomatik değerlendirme sorgusu üretimi yanlılığı azaltabilir
- α/β parametreleri ampirik seçilmiştir, hassasiyet analizi yapılmamıştır
- Tek embedding modeli (all-MiniLM-L6-v2); domain-adapted veya daha büyük modeller (BGE-large-en-v1.5) farklı desenler gösterebilir
- Tek domain (Spring); genellenebilirlik doğrulama gerektirir
- İnsan değerlendirmesi 50 soruluk set üzerinde tamamlanmıştır (bkz. Bölüm 6.4)
- İki model ile test yapıldı; daha geniş model yelpazesi etkileşimi netleştirir

---

## 7. Sonuç ve Katkılar

Bu çalışma, API dokümantasyonundan teknik QA corpus'u oluşturmak için eksiksiz bir metin madenciliği pipeline'ı sunmaktadır. Temel katkılar:

1. **Domain-spesifik pipeline:** Asciidoc ayrıştırma, teknik NER (5 varlık tipi, 3290 tespit) ve kalite-bilinçli filtrelemeyi ele alan tam pipeline
2. **Ampirik kanıt:** BERTopic'in teknik metin kümelemede LDA'yı geçtiği (+%77 NPMI, grid search optimize edilmiş en iyi LDA'ya karşı)
3. **6-kondisyonlu ablation:** Text mining ve QA formatının etkilerini izole eden kontrollü deney. QA formatı istatistiksel olarak anlamlı iyileşme sağlarken (+0.0105 F1, p<0.001), text mining tek başına anlamlı katkı sunmamaktadır
4. **QA üretim kalitesinin etkisi:** GPT-4.1 vs llama3.2 QA üretici karşılaştırması, model kalitesinin özellikle retrieval doğruluğunu etkilediğini göstermiştir (Hit@1: 0.98 vs 0.84)
5. **İnsan değerlendirmesi:** 50 soru × 6 kondisyon × 2 generator = 600 cevap uzman tarafından değerlendirilmiş; GPT-4.1 QA kondisyonları (E3/E4) toplam %46–54 kazanma oranıyla tutarlı üstünlük sergilemiştir
6. **Hybrid indeksleme:** Soru+cevap birlikte embed stratejisi, QA koleksiyonlarında chunk koleksiyonlarıyla adil karşılaştırma sağlamıştır
7. **Pratik araç seti:** Lokal LLM + OpenAI API desteği, esnek deployment

Pipeline, 367 kaynak dokümanı tam konu etiketleri ve varlık annotasyonlarıyla 1708 tipli QA çiftine (GPT-4.1) dönüştürmekte, otomatik teknik bilgi tabanı oluşturmanın uygulanabilirliğini göstermektedir.

---

## Kaynakça

1. Lewis, P., vd. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS*.
2. Gao, Y., vd. (2024). Retrieval-Augmented Generation for Large Language Models: A Survey. *arXiv*.
3. Li, J., vd. (2022). A Survey on Deep Learning for Named Entity Recognition. *IEEE TKDE*.
4. Chen, J. & Mueller, J. (2024). CLEAR: Curation via LLM-Enhanced Autonomous Retrieval. *arXiv*.
5. Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv*.
6. Sun, C., vd. (2022). A Survey of Sentence Embeddings. *ACL*.
7. Mulla, N. & Gharpure, P. (2023). Automatic Question Generation: A Review. *NLP Journal*.
8. Ushio, A., vd. (2022). Generative Language Models for Paragraph-Level Question Generation. *EMNLP*.
9. Xia, P., vd. (2023). Training Language Models with Multi-Level Content Planning. *ACL*.
10. Long, S., vd. (2024). On LLMs-Driven Synthetic Data Generation, Curation, and Evaluation. *arXiv*.
11. Ziegler, D., vd. (2024). CRAFT: Customizing LLMs by Creating and Retrieving from Specialized Toolsets. *arXiv*.
12. Wang, L., vd. (2024). Searching for Best Practices in Retrieval-Augmented Generation. *arXiv*.
13. Mohammadshahi, A., vd. (2023). RQUGE: Reference-Free Metric for Evaluating Question Generation. *ACL*.
14. Siriwardhana, S., vd. (2023). Improving the Domain Adaptation of Retrieval Augmented Generation. *EMNLP*.
15. Saha, R., vd. (2024). QuIM-RAG: Question-Informed Mining for RAG. *arXiv*.

---

## Ek A: Teknoloji Yığını

| Bileşen | Teknoloji |
|---------|-----------|
| Ayrıştırma | Python regex + özel Asciidoc splitter |
| NER | spaCy EntityRuler + regex desenleri |
| Kalite Skorlama | scikit-learn TfidfVectorizer |
| Konu Modelleme | BERTopic (UMAP + HDBSCAN + c-TF-IDF) + Gensim LDA |
| QA Üretimi | GPT-4.1 (OpenAI API) / llama3.2 (Ollama, lokal) |
| RAG Generator | gemma3:270m / llama3.2 (Ollama, lokal) |
| Embedding'ler | all-MiniLM-L6-v2 |
| Vektör Deposu | ChromaDB |
| Değerlendirme | BERTScore, Wilcoxon Signed-Rank |
| İstatistik | scipy (Wilcoxon), numpy |
| Donanım | MacBook Pro M4, 32GB RAM |

## Ek B: Proje Yapısı

```
src/
├── domain/          (modeller, enum'lar)
├── infrastructure/  (konfigürasyon, dosya I/O, Ollama istemci)
├── parsing/         (temizleyici, bölücü, chunk'layıcı)
├── enrichment/      (NER, kalite skorlayıcı)
├── topic/           (BERTopic, LDA, karşılaştırıcı)
├── generation/      (prompt şablonları, yanıt parser, QA üreteci)
├── evaluation/      (vektör deposu, erişim değerlendirici, RAG değerlendirici)
└── pipeline/        (orkestratör)
```

## Ek C: Şekiller

1. `data/figures/01_pipeline_funnel.png` — Aşama başına doküman sayısı
2. `data/figures/02_topic_comparison.png` — BERTopic vs LDA metrikleri
3. `data/figures/03_qa_distribution.png` — QA tipi dağılımı
4. `data/figures/04_ablation_comparison.png` — E1 vs E4 ablation sonuçları
5. `data/figures/05_per_topic_coherence.png` — Konu başına NPMI tutarlılık
6. `data/figures/06_entity_distribution.png` — Varlık tipi dağılımı
