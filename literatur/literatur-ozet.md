# Literatür Özeti
---

## 1. Lewis, P. et al. (2020). "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"

**Yayın:** NeurIPS 2020  
**Yazarlar:** Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, Douwe Kiela  
**Kurum:** Facebook AI Research, University College London, New York University  
**Link:** https://proceedings.neurips.cc/paper_files/paper/2020/file/6b493230205f780e1bc26945df7481e5-Paper.pdf

### Problem
Büyük önceden eğitilmiş dil modelleri (LLM) parametrelerinde olgusal bilgi depolayabilmektedir, ancak bu bilgiye erişim ve hassas manipülasyon yetenekleri sınırlıdır. Bilgi-yoğun görevlerde (knowledge-intensive tasks) performansları, göreve özel mimarilerin gerisinde kalmaktadır. Ayrıca kararlarının kaynağını göstermek (provenance) ve dünya bilgilerini güncellemek hâlâ açık araştırma problemleridir. Önceki non-parametrik bellek kullanan modeller sadece çıkarıcı (extractive) görevler için araştırılmıştır.

### Veri Setleri
- **Non-parametrik bellek:** Wikipedia Aralık 2018 dump'ı (her makale 100 kelimelik parçalara bölünmüş, toplam 21 milyon doküman)
- **Open-Domain QA:** Natural Questions (NQ), TriviaQA (TQA), WebQuestions (WQ), CuratedTrec (CT)
- **Abstractive QA:** MS-MARCO NLG task v2.1
- **Soru Üretimi:** SearchQA Jeopardy splits (100K train, 14K dev, 27K test)
- **Fact Verification:** FEVER (3-way ve 2-way classification)

### Yöntem
Model iki bileşenden oluşur:
1. **Retriever (DPR - Dense Passage Retriever):** İki ayrı BERT_BASE encoder kullanır (biri sorgu, biri doküman için). Dokümanlar ve sorgular yoğun vektörlere dönüştürülür, Maximum Inner Product Search (MIPS) ile en ilgili K doküman getirilir. FAISS kütüphanesi ve HNSW yaklaşımı ile hızlı arama yapılır.
2. **Generator (BART-large):** 400M parametreli önceden eğitilmiş seq2seq transformer. Girdi x ile getirilen doküman z birleştirilerek (concatenation) cevap üretilir.

İki formülasyon sunulur:
- **RAG-Sequence:** Tüm çıktı dizisi için aynı getirilen doküman kullanılır. Her doküman için çıktı olasılığı hesaplanır ve marjinalleştirilir.
- **RAG-Token:** Her üretilen token için farklı bir doküman kullanılabilir. Token bazında marjinalizasyon yapılır.

**Eğitim:** Retriever ve generator birlikte eğitilir (end-to-end). Getirilen doküman gizli (latent) değişken olarak işlenir. Doküman encoder'ı sabit tutulur, sadece sorgu encoder'ı ve BART generator fine-tune edilir.

### Etiketler/Sınıflandırma
- FEVER görevi için: supports, refutes, not enough info (3-way); supports/refutes (2-way)
- QA görevleri için: Exact Match (EM) skoru ile değerlendirme

### Bulgular ve Kıyaslamalar
| Görev | RAG Sonucu | Kıyaslama |
|-------|-----------|-----------|
| Natural Questions | 44.5 EM (RAG-Seq) | REALM: 40.4, DPR: 41.5 |
| TriviaQA | 56.1 EM (RAG-Seq) | T5+SSM: 36.6, DPR: 57.9 |
| WebQuestions | 45.5 EM (RAG-Seq) | DPR: 42.4 |
| CuratedTrec | 52.8 EM (RAG-Seq) | DPR: 49.4 |
| MS-MARCO | 44.2 Rouge-L (RAG-Seq) | BART: 41.6 |
| Jeopardy QG | 22.2 Q-BLEU-1 (RAG-Token) | BART: 19.7 |
| FEVER 3-way | 72.5% (RAG-Token) | SOTA pipeline: 76.8% |

- RAG, doğru cevap getirilen dokümanlarda bulunmasa bile %11.8 doğruluk sağlar (extractive modeller %0).
- İnsan değerlendirmesinde: RAG, BART'tan %42.7 oranında daha olgusal, %7.1 oranında daha az olgusal bulunmuştur.
- RAG üretimleri BART'a göre önemli ölçüde daha çeşitlidir (distinct n-gram oranı yüksek).
- Index hot-swap: Wikipedia 2016 → 2018 indeksi değiştirildiğinde model yeniden eğitim gerektirmeden güncel bilgiye erişebilmiştir.

### Önemli Atıflar ve İlişkileri
- **Karpukhin et al. (2020) - DPR:** RAG'ın retriever bileşeni DPR'dan başlatılır. DPR, BERT tabanlı bi-encoder ile dense retrieval yapar.
- **Lewis et al. (2020) - BART:** RAG'ın generator bileşeni. Denoising objective ile önceden eğitilmiş seq2seq model.
- **Guu et al. (2020) - REALM:** RAG ile aynı dönemde geliştirilen, masked language model + differentiable retriever kullanan model. RAG'dan farklı olarak pahalı "salient span masking" ön-eğitimi gerektirir.
- **Lee et al. (2019) - ORQA:** Soru cevaplama için retrieve-then-read yaklaşımı, ancak sadece extractive QA ile sınırlı.
- **Raffel et al. (2020) - T5:** Parametrik-only baseline; retrieval kullanmadan büyük ölçekli ön-eğitim ile bilgi depolama.



---

## 2. Gao, Y. et al. (2024). "Retrieval-Augmented Generation for Large Language Models: A Survey"

**Yayın:** arXiv preprint  
**Yazarlar:** Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, Haofen Wang  
**Kurum:** Fudan University, Tongji University  
**DOI:** 10.48550/arXiv.2312.10997  
**Link:** https://simg.baai.ac.cn/paperfile/25a43194-c74c-4cd3-b60f-0a1f27f8b8af.pdf


### Problem

Bu çalışma yeni bir model önermek yerine, Retrieval-Augmented Generation (RAG) alanındaki mevcut yöntemleri sistematik biçimde incelemeyi amaçlamaktadır. Makalenin hedefi; büyük dil modellerinde görülen halüsinasyon, güncelliğini yitirmiş bilgi kullanımı ve dış bilgiye erişim eksikliği gibi problemlere karşı geliştirilen RAG yöntemlerini sınıflandırmak, bileşenlerini analiz etmek, değerlendirme yöntemlerini özetlemek ve gelecekteki araştırma yönlerini ortaya koymaktır.

Ayrıca RAG sistemlerinde yalnızca üretim modeli değil; retrieval kalitesi, context yönetimi ve değerlendirme metodolojisinin de kritik olduğu vurgulanmaktadır.

---

### Veri Setleri

Makale, literatürde kullanılan çok sayıda benchmark ve veri setini derlemektedir. İncelenen başlıca veri setleri:

#### Question Answering (QA)

- Natural Questions
- TriviaQA
- HotpotQA
- MS MARCO
- WebQuestions
- SQuAD tabanlı türev çalışmalar

#### Fact Verification

- FEVER

#### Dialogue / Conversational Knowledge Tasks

- Wizard of Wikipedia

#### Summarization

- Multi-document summarization veri setleri

#### RAG Evaluation / Benchmark Frameworkleri

- RGB
- RECALL
- CRUD
- RAGAS
- ARES
- TruLens

Makale, yaklaşık 26 görev tipi ve onlarca veri seti üzerinden RAG sistemlerinin değerlendirildiğini özetlemektedir.

---

### Bulgular ve Kıyaslamalar

Makale, RAG sistemlerini mimari yapılarına göre karşılaştırmaktadır:

#### 1. Naive RAG

Temel akış:

Indexing → Retrieval → Generation

Klasik retrieve-read yapısıdır.

#### 2. Advanced RAG

Ek optimizasyonlar içerir:

- Query rewriting
- Query expansion
- Metadata enrichment
- Fine-grained chunking
- Sliding window segmentation
- Re-ranking
- Context compression

#### 3. Modular RAG

Bağımsız modüllerden oluşan sistemler:

- Search
- Memory
- Routing
- Predict
- Task Adapter

Adaptive retrieval ve iterative retrieval desteklenir.

#### Retrieval Sistemleri

##### Sparse Retrieval

- BM25

##### Dense Retrieval

- DPR
- Contriever

##### Hybrid Retrieval

Sparse + Dense birlikte kullanım

#### Framework / Tooling

- LangChain
- LlamaIndex
- HayStack
- RAGAS
- TruLens
- ARES

---

#### Genel Sonuçlar

- RAG sistemleri, bilgi yoğun görevlerde saf LLM kullanımına göre daha başarılı bulunmuştur.
- Özellikle factual question answering görevlerinde dış bilgi erişimi performansı artırmaktadır.
- Retrieval kalitesi, final cevap kalitesini doğrudan etkilemektedir.
- Yanlış veya alakasız context verildiğinde generation performansı düşmektedir.
- Query optimization ve re-ranking teknikleri retrieval başarısını artırmaktadır.
- Hybrid retrieval yöntemleri çoğu çalışmada yalnızca sparse veya yalnızca dense yöntemlerden daha güçlü sonuçlar vermektedir.
- Çok fazla context eklemek her zaman daha iyi sonuç vermemektedir; noise artışı performansı düşürebilmektedir.
- Modular ve adaptive RAG sistemleri daha esnek ve gelişebilir yapı olarak sunulmaktadır.

---

### Önemli Atıflar

- Lewis et al. (2020): Retrieval-Augmented Generation yaklaşımının temel çalışması.
- Karpukhin et al. (2020): DPR (Dense Passage Retrieval).
- Izacard & Grave (2021): FiD (Fusion-in-Decoder).
- Borgeaud et al. (2022): RETRO, pre-training aşamasında retrieval kullanan yaklaşım.
- Shi et al. (2023): Irrelevant context’in LLM performansını düşürdüğünü gösteren çalışma.
- LangChain / LlamaIndex / HayStack: Endüstriyel RAG pipeline araçları.

---


## 3. Li, J. et al. (2022). "A Survey on Deep Learning for Named Entity Recognition"

**Yayın:** IEEE Transactions on Knowledge and Data Engineering (TKDE), Vol. 34, No. 1, pp. 50-70  
**DOI:** 10.1109/TKDE.2020.2981314  
**Link:** https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9039685

### Problem

Bu çalışma, Named Entity Recognition (NER) alanında deep learning tabanlı yöntemleri sistematik biçimde incelemeyi amaçlamaktadır. Makalenin hedefi; kural tabanlı ve geleneksel machine learning yöntemlerinden sonra ortaya çıkan derin öğrenme yaklaşımlarını sınıflandırmak, kullanılan mimarileri karşılaştırmak, performans sonuçlarını özetlemek ve açık araştırma problemlerini ortaya koymaktır.

NER görevi; metin içerisindeki kişi, kurum, lokasyon, tarih, para miktarı gibi varlıkların tespit edilmesi ve etiketlenmesidir.

Makale özellikle şu sorulara odaklanmaktadır:

- Deep learning yöntemleri NER performansını nasıl geliştirmiştir?
- Kelime temsili, bağlam modelleme ve etiketleme katmanları nasıl tasarlanmaktadır?
- Hangi mimariler benchmark veri setlerinde daha başarılıdır?
- NER alanında devam eden temel problemler nelerdir?

---

### Veri Setleri

Makale, literatürde yaygın kullanılan çok sayıda benchmark veri setini derlemektedir.

#### Genel Amaçlı İngilizce Veri Setleri

- CoNLL-2003
- OntoNotes 5.0
- MUC-6
- MUC-7
- ACE 2004
- ACE 2005

#### Çok Dilli / Diğer Diller

- Dutch CoNLL
- Spanish CoNLL
- GermEval
- Chinese NER veri setleri
- Weibo NER

#### Domain-Specific Veri Setleri

- Biomedical NER veri setleri
- Social Media / Twitter tabanlı veri setleri

Bu veri setleri üzerinden farklı NER modellerinin precision, recall ve F1 skorları karşılaştırılmıştır.

---

### Kıyaslanan Araçlar ve Sistemler

Makale, NER modellerini üç temel bileşen altında incelemektedir:

#### 1. Input Representation (Girdi Temsili)

##### Word Embeddings

- Word2Vec
- GloVe
- fastText

##### Character-Level Representations

- Character CNN
- Character LSTM

##### Handcrafted Features ile birleşik yapılar

- POS tags
- Gazetteers
- Orthographic features

---

#### 2. Context Encoder (Bağlam Modelleme)

- CNN
- RNN
- LSTM
- GRU
- BiLSTM

Özellikle BiLSTM modelleri yaygın olarak karşılaştırılmıştır.

---

#### 3. Tag Decoder (Etiketleme Katmanı)

- Softmax classifier
- CRF (Conditional Random Field)

---

#### Yaygın Mimari Kombinasyonlar

- Word Embedding + BiLSTM + CRF
- Character CNN + BiLSTM + CRF
- Character LSTM + BiLSTM + CRF
- CNN + CRF
- LSTM + Softmax

---

### Kullanılan Temel Metrikler

- Precision
- Recall
- F1 Score

NER alanında ana karşılaştırma metriği çoğunlukla F1 score olarak verilmiştir.

---

### Genel Bulgular

- Deep learning tabanlı yöntemler, feature engineering ağırlıklı geleneksel yöntemlerden daha yüksek performans göstermiştir.
- Character-level temsil kullanımı, nadir kelimeler ve bilinmeyen kelimelerde başarıyı artırmıştır.
- BiLSTM modelleri, tek yönlü RNN/LSTM yapılarına göre daha güçlü sonuçlar vermiştir.
- CRF katmanı kullanımı, bağımsız Softmax etiketlemeye göre daha iyi sequence labeling performansı sağlamıştır.
- Word embedding + sequence encoder + CRF kombinasyonları benchmark veri setlerinde güçlü sonuçlar üretmiştir.

---

### Öne Çıkan Mimari

Makale döneminde en güçlü ve yaygın mimarilerden biri olarak:

- Character-level encoder + Word Embedding + BiLSTM + CRF

yapısı öne çıkmaktadır.

---

### Açık Problemler

- Etiketli veri eksikliği
- Domain adaptation
- Cross-lingual transfer
- Nested entities
- Rare / unseen entities
- Low-resource languages

---

### Önemli Atıflar

Makale içinde sık referans verilen temel çalışmalar:

- Collobert et al. (2011): Neural network tabanlı erken dönem sequence labeling çalışmaları.
- Huang et al. (2015): BiLSTM-CRF mimarisi.
- Lample et al. (2016): Character embeddings + BiLSTM-CRF yaklaşımı.
- Ma and Hovy (2016): CNN + BiLSTM + CRF mimarisi.
- Chiu and Nichols (2016): BiLSTM-CNN tabanlı NER modeli.
- Peters et al. (2018): ELMo contextual embeddings.
- Devlin et al. (2018): BERT contextual language model yaklaşımı.
---


## 4. Chen, J. & Mueller, J. (2024). "Automated Data Curation for Robust Language Model Fine-Tuning"

**Yayın:** arXiv preprint  
**Yazarlar:** Jiuhai Chen, Jonas Mueller  
**Link:** https://arxiv.org/pdf/2403.12776

### Problem

Bu çalışma, Large Language Model (LLM) fine-tuning süreçlerinde kullanılan gerçek dünya veri setlerinin çoğunlukla gürültülü (noisy) örnekler içermesi problemine odaklanmaktadır. Bu gürültü; yanlış hedef yanıtlar, belirsiz prompt’lar, alakasız prompt-response eşleşmeleri ve düşük kaliteli instruction örnekleri şeklinde ortaya çıkabilmektedir.

Makalenin hedefi, fine-tuning öncesinde veri kalitesini otomatik biçimde değerlendirerek düşük kaliteli örnekleri filtreleyen veya düzelten bir yöntem geliştirmektir.

Araştırmada ayrıca mevcut data curation yöntemlerinin sınırlamaları ele alınmaktadır:

- Daha güçlü bir harici LLM gerektirmesi
- Ek hesaplama maliyeti oluşturması
- Ayrı yeniden eğitim süreçleri gerektirmesi

Bu problemlere karşı önerilen yöntem: **CLEAR (Confidence-based LLM Evaluation And Rectification)**

---

### Veri Setleri

Makale, instruction tuning ve supervised fine-tuning senaryolarında kullanılan çeşitli veri setleri üzerinde deneyler gerçekleştirmektedir.

#### Kullanılan Veri Türleri

- Instruction tuning veri setleri
- Prompt-response çiftlerinden oluşan supervised fine-tuning veri setleri
- Gerçek dünya noisy training data örnekleri

#### Değerlendirilen Model Aileleri

- GPT-3.5
- Llama2

Makale, farklı model ve veri kombinasyonlarında yöntemin etkisini test etmektedir.

---

### Kıyaslanan Araçlar ve Sistemler

#### Önerilen Sistem: CLEAR

CLEAR yöntemi üç temel adımdan oluşmaktadır:

##### 1. Quality Estimation (Kalite Tahmini)

Her training örneği için (prompt, response) çifti değerlendirilir. Model tabanlı confidence score üretilir.

##### 2. Filtering / Rectification

Düşük kaliteli olduğu tespit edilen örnekler:

- veri setinden çıkarılır
veya
- düzeltilir

##### 3. Conservative Modification

Yalnızca model yeterince yüksek güvene sahipse veri üzerinde değişiklik yapılır.

---

#### Kıyaslanan Yaklaşımlar

Makale CLEAR yöntemini aşağıdaki yaklaşımlarla karşılaştırmaktadır:

- Raw / uncurated training data ile doğrudan fine-tuning
- Harici güçlü model gerektiren data curation yaklaşımları
- Filtreleme temelli veri temizleme stratejileri
- Instruction tuning baseline yöntemleri

---

#### Yöntemin Özellikleri

- Model-agnostic yapı
- Daha güçlü dış LLM gerektirmez
- Mevcut fine-tuning pipeline’ına entegre edilebilir
- Ek fine-tuning turu gerektirmez
- Hesaplama yükünü minimize etmeyi hedefler

---

### Sonuçlar

Makale, CLEAR yönteminin farklı modeller ve veri setlerinde tutarlı performans artışı sağladığını rapor etmektedir.

#### Genel Bulgular

- GPT-3.5 fine-tuning deneylerinde performans artışı gözlemlenmiştir.
- Llama2 fine-tuning deneylerinde performans artışı gözlemlenmiştir.
- Veri temizleme sonrası modeller daha robust sonuçlar üretmiştir.
- Noisy data etkisi azaltılmıştır.
- Farklı deney ayarlarında yöntemin istikrarlı çalıştığı belirtilmiştir.

---

#### Değerlendirme Boyutları

Makalede görev bazlı benchmark sonuçları üzerinden karşılaştırmalar yapılmaktadır. Kullanılan ölçümler görev türüne göre değişmekle birlikte genel olarak:

- Accuracy
- Instruction-following performance
- General benchmark performance
- Robustness across datasets

üzerinden değerlendirme sunulmaktadır.

---

#### Özet

Makale tek bir evrensel skor yerine şu sonucu vurgulamaktadır:

- CLEAR + fine-tuning yaklaşımı, raw noisy data ile yapılan fine-tuning’e göre daha iyi sonuç vermektedir.
- İyileşme hem kapalı model (GPT-3.5) hem açık model (Llama2) tarafında gözlemlenmiştir.

---

### Önemli Atıflar

- Ouyang et al. (2022): InstructGPT, instruction tuning paradigması.
- Touvron et al. (2023): Llama2 model ailesi.
- Zhou et al. (2023): LIMA, veri kalitesinin veri miktarından önemli olabileceğini savunan çalışma.
- OpenAI GPT-3.5: Fine-tuning deneylerinde değerlendirilen model ailesi.

---

## 5. Grootendorst, M. (2022). "BERTopic: Neural Topic Modeling with a Class-Based TF-IDF Procedure"

**Yayın:** arXiv preprint  
**Yazar:** Maarten Grootendorst  
**DOI:** 10.48550/arXiv.2203.05794  
**Link:** https://arxiv.org/pdf/2203.05794


### Problem Nedir?

Bu çalışma, büyük belge koleksiyonlarındaki gizli konuları keşfetmek için kullanılan **konu modelleme (topic modeling)** alanına odaklanmaktadır. Makalenin temel problemi, geleneksel konu modelleme yöntemlerinin (LDA, NMF gibi) iki önemli sınırlılığıdır:

1. **Bag-of-words yaklaşımı:** Belgeleri kelimelerin bağımsız birer öğe olarak ele alır. Bu, kelimelerin cümle içindeki **bağlamını ve anlamsal ilişkilerini** tamamen göz ardı eder.

2. **Merkez (centroid) varsayımı problemi:** Son yıllarda geliştirilen embedding tabanlı konu modelleme yöntemleri (örneğin Top2Vec), belgeleri vektörlere dönüştürüp kümeler ve her kümenin merkezine en yakın kelimeleri o konunun temsilcisi olarak alır. Makale, bir belge kümesinin her zaman mükemmel bir küre şeklinde olmadığını, bu nedenle merkeze yakınlık varsayımının yanıltıcı olabileceğini belirtir.

**Hedeflenen Çözüm:** BERTopic adı verilen yeni bir konu modelleme tekniği geliştirmektir. Bu teknik:
- Belgeleri anlamsal olarak gömme (embedding) ve kümeleme adımlarını ayırır
- Merkez tabanlı yaklaşımın sınırlılıklarını aşmak için **c-TF-IDF (class-based TF-IDF)** adlı yeni bir yöntemle konu temsillerini çıkarır
- Dinamik (zaman içinde evrilen) konu modellemeyi destekler

---

### Veri Setleri

Makale, BERTopic'i doğrulamak için dört ana veri seti üzerinde deneyler gerçekleştirmektedir:

| Veri Seti | İçerik | Belge Sayısı | Ön İşlem Düzeyi | Kullanım Amacı |
| :--- | :--- | :--- | :--- | :--- |
| **20 NewsGroups** | 20 farklı kategoriden haber makaleleri | 16.309 | Ağır (noktalama silme, lemmatizasyon, stopwords çıkarma) | Temel konu modelleme performansı |
| **BBC News** | BBC News web sitesinden haberler (2004-2005) | 2.225 | Ağır | Temel konu modelleme performansı |
| **Trump Tweets** | Trump'ın tweet'leri (2009-2021, retweetler hariç) | 44.253 | Hafif (sadece küçük harfe dönüştürme) | Kısa metinlerde performans + dinamik konu modelleme |
| **UN General Debates** | Birleşmiş Milletler genel tartışma konuşmaları (2006-2015) | - | - | Dinamik konu modelleme (9 zaman dilimi) |

---

### Kıyaslanan Araçlar ve Sistemler

BERTopic aşağıdaki modellerle karşılaştırılmıştır:

#### Klasik Modeller (OCTIS ile çalıştırılmış)
- **LDA (Latent Dirichlet Allocation)**
- **NMF (Non-Negative Matrix Factorization)**

#### Daha Yeni Neural Topic Modelleri
- **CTM (Contextualized Topic Model)** - MPNET SBERT embedding modeli ile
- **Top2Vec** - İki varyasyonu:
  - Doc2Vec ile
  - "all-mpnet-base-v2" SBERT modeli ile

#### BERTopic Varyasyonları (4 farklı dil modeli ile test edilmiş)
- BERTopic-USE (Universal Sentence Encoder)
- BERTopic-Doc2Vec
- BERTopic-MiniLM ("all-MiniLM-L6-v2")
- BERTopic-MPNET ("all-mpnet-base-v2")

#### Dinamik Konu Modelleme Karşılaştırması
- **LDA Sequence** (orijinal dinamik konu modeli)
- **BERTopic** (doğrusal evrim varsayımı olmadan)
- **BERTopic-Evolve** (doğrusal evrim varsayımı ile, smoothing uygulanmış)

---

### Sonuçlar

#### Temel Performans 

| Model (MPNET ile) | 20 NewsGroups (TC) | 20 NewsGroups (TD) | BBC News (TC) | BBC News (TD) | Trump (TC) | Trump (TD) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| LDA | 0.058 | 0.749 | 0.014 | 0.577 | -0.011 | 0.502 |
| NMF | 0.089 | 0.663 | 0.012 | 0.549 | 0.009 | 0.379 |
| Top2Vec-MPNET | 0.068 | 0.718 | -0.027 | 0.540 | -0.213 | 0.698 |
| Top2Vec-Doc2Vec | 0.192 | 0.823 | 0.171 | 0.792 | -0.169 | 0.658 |
| CTM | 0.096 | **0.886** | 0.094 | **0.819** | 0.009 | **0.855** |
| **BERTopic-MPNET** | **0.166** | 0.851 | **0.167** | 0.794 | **0.066** | 0.663 |

**Metrikler:**
- **TC (Topic Coherence - NPMI):** Bir konudaki kelimelerin birbiriyle ne kadar anlamlı olduğu. [-1, 1] aralığında, 1 mükemmel ilişkiyi gösterir.
- **TD (Topic Diversity):** Konuların kullandığı benzersiz kelimelerin yüzdesi. [0, 1] aralığında, 1 daha çeşitli konuları gösterir.

**En İyi Sonuçlar:**
- **Topic Coherence'da:** BERTopic-MPNET, Trump veri setinde en yüksek skoru (0.066) alırken, 20 NewsGroups (0.166) ve BBC News'te (0.167) Top2Vec-Doc2Vec'ten (sırasıyla 0.192 ve 0.171) sonra ikinci en iyi sonucu almıştır.
- **Topic Diversity'de:** CTM tüm veri setlerinde en yüksek skorları almıştır (0.886, 0.819, 0.855). BERTopic ise rekabetçi seviyelerdedir.

#### Farklı Dil Modelleriyle BERTopic 

| Dil Modeli | 20 NewsGroups (TC) | BBC News (TC) | Trump (TC) |
| :--- | :--- | :--- | :--- |
| USE | 0.149 | 0.158 | 0.051 |
| Doc2Vec | 0.173 | 0.168 | **-0.088** |
| MiniLM | 0.159 | 0.170 | 0.060 |
| MPNET | 0.166 | 0.167 | 0.066 |

**Önemli Bulgu:** Doc2Vec, Trump tweet'leri gibi kısa ve gürültülü metinlerde başarısız olmuştur (negatif coherence skoru -0.088). MPNET en dengeli performansı göstermiştir.

#### Dinamik Konu Modelleme 

| Model | Trump (TC) | Trump (TD) | UN (TC) | UN (TD) |
| :--- | :--- | :--- | :--- | :--- |
| LDA Sequence | 0.009 | 0.715 | 0.173 | **0.820** |
| BERTopic | **0.079** | 0.862 | **0.231** | 0.779 |
| BERTopic-Evolve | **0.079** | **0.863** | 0.226 | 0.769 |

**Yorum:** BERTopic, dinamik konu modellemede LDA Sequence'i açık ara geçmiştir. Doğrusal evrim varsayımı (smoothing) performansı anlamlı düzeyde değiştirmemiştir.

#### Hız Karşılaştırması 
- **En yavaş:** CTM (çok yüksek süre)
- **Orta hız:** BERTopic ve Top2Vec (benzer süreler)
- **En hızlı:** LDA ve NMF (klasik yöntemler)

BERTopic içinde MiniLM modeli, MPNET'e göre daha hızlıdır ve performans kaybı minimumdur.

---

### Önemli Atıflar

- **Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003):** Latent Dirichlet Allocation (LDA) - Klasik konu modellemenin temel çalışması.
- **Devlin, J. et al. (2018):** BERT - Contextual dil modellerinin temelini oluşturan çalışma.
- **Reimers, N. & Gurevych, I. (2019):** Sentence-BERT (SBERT) - BERT tabanlı cümle gömme yöntemi. BERTopic'in embedding adımında kullanılmıştır.
- **McInnes, L., Healy, J., & Astels, S. (2017):** HDBSCAN - Yoğunluk tabanlı kümeleme algoritması.
- **McInnes, L., Healy, J., & Melville, J. (2018):** UMAP - Boyut indirgeme yöntemi.
- **Angelov, D. (2020):** Top2Vec - Embedding tabanlı konu modelleme yöntemi. BERTopic'in karşılaştırıldığı ana yöntemlerden biridir.
- **Sia, S., Dalmia, A., & Mielke, S. J. (2020):** Clustering embeddings for topic modeling - Embedding kümelemeye dayalı yaklaşım.
- **Blei, D. M. & Lafferty, J. D. (2006):** Dynamic Topic Models - Dinamik konu modellemenin temel çalışması.
- **Dieng, A. B., Ruiz, F. J. R., & Blei, D. M. (2020):** Topic modeling in embedding spaces - Topic diversity metriğinin tanımlandığı çalışma.
- **Bouma, G. (2009):** NPMI (Normalized Pointwise Mutual Information) - Coherence metriğinin hesaplanma yöntemi.

---

## 6. Sun, X. et al. (2022). "Sentence Similarity Based on Contexts"

**Yayın:** Transactions of the Association for Computational Linguistics (TACL), Vol. 10, pp. 573–588  
**DOI:** 10.1162/tacl_a_00477  
**Link:** https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00477/111218  

### Problem

Mevcut cümle benzerliği ölçüm yöntemleri iki temel zorlukla karşı karşıyadır:

1. **Etiketli veri yetersizliği:** Cümle çiftleri ve benzerlik skorları içeren etiketli veri setleri çok küçüktür (örn. STS Benchmark 8.6K, SICK-Relatedness 9.8K çift). Bu boyutlar derin sinir ağlarını eğitmek için yetersizdir.

2. **Eğitim-test boşluğu (train-test gap):** BERT gibi denetimsiz dil modelleri token düzeyinde eğitilmektedir (kelime tahmini). Ancak test aşamasında cümle düzeyinde anlam benzerliği hesaplanması gerekmektedir. Eğitim sırasında cümle semantiği açıkça modellenmediği için, BERT embedding'leri benzerlik görevlerinde ortalama GloVe embedding'lerinden bile düşük performans gösterebilmektedir.

---

### Veri Setleri

#### Değerlendirme Veri Setleri

- STS 2012, 2013, 2014, 2015, 2016 (her yıl ayrı veri seti)
- STS Benchmark (STSb) — 8,628 cümle çifti (train: 5,749 / dev: 1,500 / test: 1,379)
- SICK-Relatedness — 9,800 cümle çifti
- Argument Facet Similarity (AFS) — 6,000 argüman çifti (gun control, gay marriage, death penalty)
- Wikipedia Sections Distinction

#### Eğitim Verisi

- CommonCrawl'dan çıkarılmış 100 milyar token'lık corpus (contextual model eğitimi için)
- SNLI (570K cümle çifti) + Multi-Genre NLI (433K çift) — partially supervised setup için

Tüm STS veri setlerinde cümle çiftleri 0-5 arası benzerlik skorları ile etiketlenmiştir.

---

### Kıyaslanan Araçlar ve Sistemler

#### Baseline Modeller

- Avg. GloVe embeddings
- Avg. Skip-Thought embeddings
- InferSent (BiLSTM + max-pooling, NLI üzerinde eğitilmiş)
- Avg. BERT embeddings
- BERT [CLS]
- BERTScore
- BLEURT
- DPR (Dense Passage Retriever)
- Universal Sentence Encoder
- SBERT / SRoBERTa (Siamese BERT yapıları)

#### Önerilen Sistem

Üç aşamalı bir framework:

1. **Contextual Model:** Bir cümlenin sol ve sağ bağlama uyma olasılığını hesaplayan discriminative (BiLSTM) + generative (Transformer-large, Seq2Seq) model.
2. **Origin Model:** İki cümlenin benzerliğini, aynı bağlam verildiğinde üretilme olasılıklarının karşılaştırılmasıyla hesaplar.
3. **Surrogate Model:** RoBERTa tabanlı Siamese yapı. Origin modelin çıktılarıyla eğitilir, hızlı çıkarım sağlar.

---

### Sonuçlar

#### Unsupervised STS (Spearman ρ, ortalama)

| Model | Ortalama |
|-------|---------|
| Avg. GloVe | 61.32 |
| BERT [CLS] | 29.19 |
| Universal Sent Encoder | 71.22 |
| **Origin (önerilen)** | **76.93** |
| Surrogate-large | 75.20 |

#### Partially Supervised (NLI eğitimli, Spearman ρ ortalama)

| Model | Ortalama |
|-------|---------|
| SBERT-NLI (large) | 76.55 |
| SRoBERTa-NLI (large) | 76.68 |
| **Surrogate-NLI (large)** | **79.33** |

- Origin modeli, tüm baseline'ları denetimsiz ayarda ortalama 5+ puan farkla geçmektedir.
- Surrogate-NLI (large), NLI eğitimli en güçlü baseline olan SRoBERTa-NLI'dan 2.65 puan daha yüksek performans göstermiştir.
- AFS veri setinde de hem unsupervised hem supervised ayarlarda tutarlı iyileşme raporlanmıştır.

---

### Önemli Atıflar

- Reimers & Gurevych (2019): Sentence-BERT — BERT tabanlı Siamese cümle temsili. Ana karşılaştırma modeli.
- Devlin et al. (2018): BERT — Pre-trained language model. Cümle benzerliğinde doğrudan kullanımının sorunlu olduğu gösterilmiştir.
- Li et al. (2020): BERT'in anizotropik cümle uzayı ürettiğini ve bunun benzerlik performansını düşürdüğünü gösteren çalışma.
- Gao et al. (2021): SimCSE — Contrastive learning ile cümle temsili. Aynı döneme ait rekabetçi yaklaşım.
- Karpukhin et al. (2020): DPR — Bi-encoder yapısı ile dense retrieval.
- Harris (1954): Distributional hypothesis — "Bir kelimenin anlamı bağlamı tarafından belirlenir" prensibi. Bu makalenin temel motivasyonu.

---


## 7. Mulla, N. & Gharpure, P. (2023). "Automatic Question Generation: A Review of Methodologies, Datasets, Evaluation Metrics, and Applications"

**Yayın:** Progress in Artificial Intelligence (Springer), Vol. 12, pp. 1–32  
**DOI:** 10.1007/s13748-023-00295-9  
**Link:** https://link.springer.com/article/10.1007/s13748-023-00295-9  

### Problem

Bu çalışma, otomatik soru üretimi (Automatic Question Generation - AQG) alanındaki araştırma ilerlemesini sistematik biçimde incelemeyi amaçlamaktadır. Makalenin hedefi:

- AQG sistemlerini kullanım senaryolarına göre sınıflandırmak
- Kullanılan yöntemleri karşılaştırmak
- Mevcut veri setlerini ve değerlendirme metriklerini derlemek
- Alandaki açık zorlukları ve uygulama alanlarını ortaya koymak

AQG'nin nihai hedefi, sözdizimsel ve anlamsal olarak doğru, bağlama uygun sorular üretebilen sistemler geliştirmektir.

---

### Veri Setleri

Makale, QG alanında kullanılan veri setlerini üç kullanım senaryosuna göre sınıflandırmaktadır:

#### Standalone Question Generation

- SQuAD (Stanford Question Answering Dataset)
- MS MARCO
- NewsQA
- NarrativeQA
- HotpotQA
- RACE
- LearningQ

#### Visual Question Generation

- VQA (Visual Question Answering)
- Visual7W
- CLEVR
- VQG (Visual Question Generation)

#### Conversational Question Generation

- CoQA
- QuAC
- Wizard of Wikipedia

---

### Kıyaslanan Araçlar ve Sistemler

Makale, AQG yöntemlerini üç ana kategoride incelemektedir:

#### 1. Kural Tabanlı Yaklaşımlar

- Sözdizimsel dönüşümler (syntactic transformations)
- Şablon tabanlı (template-based) sistemler
- Dependency parsing tabanlı yöntemler

#### 2. İstatistiksel / Machine Learning Yaklaşımları

- Sequence labeling
- Sınıflandırma ve sıralama modelleri

#### 3. Derin Öğrenme Tabanlı Yaklaşımlar

- Seq2Seq (RNN/LSTM/GRU encoder-decoder)
- Attention mekanizmalı modeller
- Copy mechanism / Pointer networks
- Transformer tabanlı modeller (BERT, T5, GPT)
- GAN tabanlı soru üretimi
- Reinforcement learning tabanlı yöntemler

---

### Sonuçlar

Makale bir araştırma makalesi (survey) olduğu için tek bir deneysel sonuç sunmamaktadır. Genel bulguları:

#### Değerlendirme Metrikleri

**Otomatik Metrikler:**
- BLEU (n-gram overlap)
- ROUGE (recall tabanlı)
- METEOR (stem, synonym, paraphrase matching)
- CIDEr, GLEU

**İnsan Değerlendirme Kriterleri:**
- Grammaticality / Fluency
- Correctness / Relevance
- Answerability
- Diversity

#### Genel Gözlemler

- Transformer tabanlı pre-trained modeller (T5, BART, GPT) en güçlü performansı göstermektedir.
- Otomatik metrikler (BLEU, ROUGE) insan değerlendirmesiyle her zaman uyumlu değildir.
- Paragraph-level bilgi kullanımı sentence-level'a göre daha zengin sorular üretmektedir.
- Copy mechanism, özellikle teknik ve domain-specific metinlerde soru kalitesini artırmaktadır.

#### Açık Zorluklar

- Üretilen soruların çeşitliliğinin düşük olması (mode collapse)
- Otomatik metriklerin insan değerlendirmesiyle tutarsızlığı
- Domain adaptasyonu zorluğu
- Cevap-farkında (answer-aware) ve cevap-bağımsız (answer-agnostic) üretim dengesizliği

---

### Önemli Atıflar

- Du et al. (2017): Neural question generation from text — İlk başarılı neural QG çalışmalarından.
- Zhao et al. (2018): Paragraph-level neural question generation — Paragraf seviyesi bilgi kullanımı.
- Zhou et al. (2017): Neural Question Generation from Text — Attention + copy mechanism.
- Chan & Fan (2019): Recurrent BERT — Recurrent yapı ile soru üretimi.
- Dong et al. (2019): Unified Language Model (UniLM) — Pre-training ile QG.
- Krishna & Iyyer (2019): Generating question-answer hierarchies.

---

## 8. Ushio, A. et al. (2022). "Generative Language Models for Paragraph-Level Question Generation"

**Yayın:** EMNLP 2022, pp. 670–688  
**Yazarlar:** Asahi Ushio, Fernando Alva-Manchego, Jose Camacho-Collados  
**Link:** https://aclanthology.org/2022.emnlp-main.42.pdf

### Problem

Soru üretimi (QG) alanındaki ilerlemeyi ölçmek güçtür çünkü yaklaşımlar arasında standartlaştırılmış bir karşılaştırma ortamı bulunmamaktadır. Mevcut çalışmalar farklı veri setleri, farklı ön işleme adımları ve farklı değerlendirme metrikleri kullanmaktadır.

Bu çalışmanın hedefleri:
- QG için çok dilli ve çok alanlı standart bir benchmark (QG-Bench) sunmak
- Generative dil modellerinin QG yeteneklerini sistematik biçimde analiz etmek
- Otomatik değerlendirmeyi kapsamlı insan değerlendirmesiyle tamamlamak
- Domain adaptasyonu ve çok dilli QG performansını incelemek

---

### Veri Setleri

#### QG-Bench (Sunulan Benchmark)

Mevcut QA veri setlerini standart QG formatına dönüştürerek oluşturulmuştur:

- **Genel amaçlı:** SQuAD (İngilizce)
- **10 farklı domain** üzerinden veri setleri
- **2 farklı stil:** Answer-aware ve answer-agnostic QG
- **8 farklı dil** (multilingual evaluation)

---

### Kıyaslanan Araçlar ve Sistemler

- T5 (farklı boyutlarda: small, base, large)
- BART
- Multilingual T5 (mT5)
- Fine-tuned modeller vs. zero-shot performans

Modeller QG-Bench üzerinde fine-tune edilip standart metriklerle değerlendirilmiştir.

---

### Sonuçlar

- Fine-tuned T5 ve BART modelleri güçlü QG baseline'ları oluşturmaktadır.
- Otomatik metrikler (BLEU, ROUGE, METEOR) ile insan değerlendirmesi arasında tutarsızlıklar tespit edilmiştir.
- Multilingual modeller İngilizce dışı dillerde performans kaybı göstermektedir ancak transfer öğrenme kapasiteleri mevcuttur.
- Domain adaptasyonu sırasında performans düşüşü gözlemlenmiştir; domain-specific fine-tuning önerilmektedir.
- Tüm fine-tuned modeller ve kod açık kaynak olarak paylaşılmıştır: https://github.com/asahi417/lm-question-generation

---

### Önemli Atıflar

- Du et al. (2017): Neural question generation from text — SQuAD üzerinde ilk neural QG.
- Raffel et al. (2020): T5 — Text-to-text framework, QG için ana model.
- Lewis et al. (2020): BART — Denoising autoencoder, generative görevlerde güçlü baseline.
- Reimers & Gurevych (2019): Sentence-BERT — Değerlendirmede kullanılan embedding modeli.
- Papineni et al. (2002): BLEU — QG'de en yaygın otomatik metrik.

---

## 9. Xia, Z. et al. (2023). "Improving Question Generation with Multi-level Content Planning"

**Yayın:** Findings of EMNLP 2023, pp. 800–814  
**Yazarlar:** Zehua Xia, Qi Gou, Bowen Yu, Haiyang Yu, Fei Huang, Yongbin Li, Cam-Tu Nguyen  
**Link:** https://aclanthology.org/2023.findings-emnlp.57.pdf

### Problem

Bu çalışma, verilen bir bağlam ve cevaptan soru üretme problemine odaklanmaktadır. Özellikle uzun bağlamlarda multi-hop reasoning gerektiren soruların üretilmesi hedeflenmektedir.

Mevcut yöntemlerdeki zorluklar:
- Key phrase seçimi QG için kritiktir, ancak birbirinden kopuk anahtar ifadeleri anlamlı bir soruya dönüştürmek güçtür
- Uzun bağlamlarda bu zorluk daha da artmaktadır
- Kısa cevap ile bağlamdaki anahtar ifadeler arasındaki bağlantı kurulamamaktadır

Önerilen çözüm: **MultiFactor** — Çok seviyeli içerik planlama tabanlı bir QG framework'ü.

---

### Veri Setleri

- **SQuAD 1.1** — 100K+ soru-cevap çifti, Wikipedia paragrafları üzerinde
- **HotpotQA** — Multi-hop reasoning gerektiren sorular

---

### Kıyaslanan Araçlar ve Sistemler

#### Önerilen Sistem: MultiFactor

İki bileşenden oluşmaktadır:

1. **FA-Model (Full Answer Model):** Anahtar ifadeleri seçer ve kısa cevabı genişleterek "full answer" üretir. Bu full answer, cevap-farkında bir özet görevi görür.
2. **Q-Model (Question Model):** Full answer'ı ek girdi olarak alarak soruyu üretir.

Her iki model de **Phrase-Enhanced Transformer** yapısıyla implemente edilmiştir (phrase selection + text generation birlikte yapılır).

#### Baseline Modeller

- Seq2Seq + Attention
- NQG++ (Zhou et al., 2017)
- Diğer content planning tabanlı QG yöntemleri

---

### Sonuçlar

- MultiFactor, SQuAD ve HotpotQA veri setlerinde güçlü baseline'ları geçmiştir.
- Full answer üretimi, kısa cevap ile bağlam arasında köprü kurarak soru kalitesini artırmıştır.
- Multi-hop sorularda belirgin iyileşme raporlanmıştır.
- Kod açık kaynak olarak paylaşılmıştır: https://github.com/zeaver/MultiFactor

---

### Önemli Atıflar

- Zhou et al. (2017): NQG++ — Neural question generation with answer position.
- Du et al. (2017): İlk neural QG çalışması.
- Zhao et al. (2018): Paragraph-level QG with maxout pointer and gated self-attention.
- Pan et al. (2020): Semantic graph-based QG for multi-hop questions.

---

## 10. Long, L. et al. (2024). "On LLMs-Driven Synthetic Data Generation, Curation, and Evaluation: A Survey"

**Yayın:** Findings of ACL 2024  
**Yazarlar:** Lin Long, Rui Wang, Ruixuan Xiao, Junbo Zhao, Xiao Ding, Gang Chen, Haobo Wang  
**Kurum:** Zhejiang University, Harbin Institute of Technology  
**Link:** https://arxiv.org/pdf/2406.15126

### Problem

Bu çalışma, LLM'ler tarafından yönlendirilen sentetik veri üretimi alanını sistematik biçimde incelemeyi amaçlamaktadır. Ele alınan temel problem:

- Derin öğrenme modellerinin eğitimi için yüksek kaliteli ve yeterli miktarda veri gereksinimi devam etmektedir
- İnsan tarafından üretilen veriler maliyetli, sınırlı ve önyargılıdır
- Mevcut sentetik veri üretimi araştırmaları birleşik bir framework'ten yoksundur

Makale, sentetik veri üretimi için genel bir iş akışı sunarak generation, curation ve evaluation konularını organize etmektedir.

---

### Veri Setleri

Makale bir survey olarak aşağıdaki alanlardan veri setlerini incelemektedir:

- **Pre-training verileri:** TinyStories, Phi serisi
- **Fine-tuning verileri:** Alpaca, Vicuna, OpenHermes 2.5, Openchat 3.5
- **Instruction tuning:** Self-Instruct, Evol-Instruct çıktıları
- **Domain-specific:** Matematik (GSM8K türevleri), kod üretimi, tıbbi veriler
- **Evaluation:** HuggingFace'te 300+ "synthetic" etiketli veri seti (Haziran 2024 itibarıyla)

---

### Kıyaslanan Araçlar ve Sistemler

Makale, sentetik veri üretim yöntemlerini şu kategorilerde sınıflandırmaktadır:

#### Generation Yöntemleri

**Prompt Engineering:**
- Task specification + generation conditions + in-context demonstrations
- Attribute manipulation ile çeşitlilik artırma

**Multi-step Generation:**
- Iterative üretim
- Pipeline tabanlı sistemler

#### Curation Yöntemleri

- Rule-based filtering
- Model-based scoring (reward model, verifier)
- Data selection / deduplication

#### Evaluation Yöntemleri

- Direct assessment (LLM-as-judge)
- Downstream task performance
- Human evaluation

#### İncelenen Sistemler

- Self-Instruct (Wang et al., 2023)
- Evol-Instruct (Xu et al., 2023)
- RLHF / RLAIF
- Knowledge distillation yaklaşımları

---

### Sonuçlar

Makalenin genel bulguları:

- **Faithfulness (doğruluk)** ve **diversity (çeşitlilik)** sentetik veri kalitesinin iki temel gereksinimidir
- LLM'lerin halüsinasyon problemi sentetik veride factual errors olarak ortaya çıkmaktadır
- Tamamen sentetik veriler genellikle tekrarlayan ve düşük çeşitlilikte olmaktadır
- Curation (filtreleme/temizleme) adımı veri kalitesini önemli ölçüde artırmaktadır
- İnsan verisi ile sentetik verinin birlikte kullanımı (hybrid) en iyi sonuçları vermektedir
- Küçük modellerin büyük model çıktılarıyla eğitilmesi (distillation) yaygın ve etkili bir yaklaşımdır

---

### Önemli Atıflar

- Wang et al. (2023): Self-Instruct — LLM'den instruction veri seti üretimi.
- Xu et al. (2023): Evol-Instruct (WizardLM) — Instruction karmaşıklığını artırma.
- Ouyang et al. (2022): InstructGPT — RLHF ile instruction tuning.
- Gunasekar et al. (2023): Phi serisi — Sentetik veri ile küçük model eğitimi.
- Eldan & Li (2023): TinyStories — Sentetik hikayelerle küçük LM eğitimi.
- Taori et al. (2023): Alpaca — GPT-3.5 çıktılarıyla instruction tuning.

---



## 11. Ziegler, I. et al. (2024). "CRAFT Your Dataset: Task-Specific Synthetic Dataset Generation Through Corpus Retrieval and Augmentation"

**Yayın:** TACL (Transactions of the Association for Computational Linguistics)  
**Yazarlar:** Ingo Ziegler, Abdullatif Köksal, Desmond Elliott, Hinrich Schütze  
**Kurum:** University of Copenhagen, LMU Munich  
**DOI:** 10.1162/TACL.a.56  
**Link:** https://arxiv.org/pdf/2409.02098

### Problem

Özelleştirilmiş görevler için yüksek kaliteli veri seti oluşturmak zaman alıcı, kaynak yoğun ve domain bilgisi gerektiren bir süreçtir. Mevcut sentetik veri üretim yöntemlerinin iki temel problemi:

1. **Tamamen sentetik yöntemler** (Self-Instruct, Evol-Instruct): Üretilen örneklerde yüksek tekrar oranı ve tutarsız veri kalitesi sorunları bulunmaktadır.
2. **Kısmen sentetik yöntemler:** Güçlü bir ara model (GPT-4 gibi) gerektiren çok aşamalı pipeline'lar gerekmektedir.

Önerilen çözüm: **CRAFT (Corpus Retrieval and Augmentation for Fine-Tuning)** — Az sayıda insan yazımı few-shot örneği ile büyük ölçekli görev-spesifik sentetik veri seti üretimi.

---

### Veri Setleri

#### Embedding Database Kaynakları (383 milyon doküman)

- C4 (Raffel et al., 2020)
- English Wikipedia
- Stack Exchange
- WikiHow

#### Değerlendirme Görevleri

| Görev | Alan | Değerlendirme Veri Seti |
|-------|------|------------------------|
| BioQA | Biyoloji soru-cevap | Biology multiple-choice QA |
| MedQA | Tıp soru-cevap | Medical QA benchmark |
| CommonsenseQA | Genel bilgi | CommonsenseQA |
| Summarization | Özetleme | Summarization benchmark |

#### Üretilen Veri Seti Boyutları

- Her görev için binlerce sentetik örnek üretilmiştir
- Few-shot sayısı: 3-5 insan yazımı örnek yeterlidir

---

### Kıyaslanan Araçlar ve Sistemler

#### Önerilen Sistem: CRAFT

1. **Few-Shot Design:** Kullanıcı birkaç yüksek kaliteli görev örneği yazar
2. **Document Retrieval:** Few-shot'lar embed edilir, 383M dokümanlık veritabanından cosine similarity ile en benzer dokümanlar getirilir (MiniLM multi-qa modeli, 384D embedding)
3. **Task Sample Synthesis:** Getirilen ham dokümanlar, Mistral 7B Instruct ile few-shot örneklerin formatına dönüştürülür
4. **Fine-tuning:** Üretilen sentetik veri ile hedef model fine-tune edilir

#### Kıyaslanan Yöntemler

- **Self-Instruct** (Wang et al., 2023): Tamamen sentetik instruction üretimi
- **Evol-Instruct** (Xu et al., 2023): Instruction evrim yöntemi
- **Zero-shot / Few-shot prompting** (doğrudan LLM kullanımı)
- **İnsan küratörlüğünde veri ile fine-tuning**

---

### Sonuçlar

- CRAFT ile fine-tune edilen modeller QA görevlerinde genel LLM'lerle eşdeğer veya daha iyi performans göstermiştir.
- Özetleme görevinde CRAFT, insan küratörlüğünde veri ile eğitilen modelleri **46 preference puanı** farkla geçmiştir.
- CRAFT, Self-Instruct ve Evol-Instruct yöntemlerinden daha iyi performans göstermiştir.
- Başlangıç few-shot'larının kalitesi değişse bile CRAFT robust kalmıştır.
- Farklı görevler, LLM'ler ve veri seti boyutlarında tutarlı sonuçlar elde edilmiştir.

---

### Önemli Atıflar

- Wang et al. (2023): Self-Instruct — Ana karşılaştırma yöntemi.
- Xu et al. (2023): Evol-Instruct / WizardLM — Ana karşılaştırma yöntemi.
- Reimers & Gurevych (2019): SentenceTransformers — Retrieval embedding modeli.
- Raffel et al. (2020): C4 corpus ve T5 — Embedding veritabanı kaynağı.
- Jiang et al. (2023): Mistral 7B — Task sample synthesis için kullanılan LLM.
- Köksal et al. (2023): Reverse instruction generation — Partially synthetic data yaklaşımı.

---

## 12. Wang, X. et al. (2024). "Searching for Best Practices in Retrieval-Augmented Generation"

**Yayın:** EMNLP 2024, pp. 17716–17736  
**Yazarlar:** Xiaohua Wang, Zhenghua Wang, Xuan Gao, Feiran Zhang, Yixin Wu, Zhibo Xu, Tianyuan Shi, Zhengyuan Wang, Shizheng Li, Qi Qian, Ruicheng Yin, Changze Lv, Xiaoqing Zheng, Xuanjing Huang  
**Kurum:** Fudan University  
**DOI:** 10.18653/v1/2024.emnlp-main.981  
**Link:** https://aclanthology.org/2024.emnlp-main.981.pdf

### Problem

RAG sistemleri birçok işlem adımı içermektedir ve her adım farklı şekillerde implemente edilebilmektedir. Mevcut sorunlar:

- Kompleks implementasyon ve uzun yanıt süreleri
- Her adım için hangi yöntemin en iyi olduğu sistematik olarak araştırılmamıştır
- Performans ve verimlilik arasındaki dengenin belirlenmesi

Bu çalışma, mevcut RAG yaklaşımlarını ve olası kombinasyonlarını inceleyerek optimal RAG uygulamalarını deneysel olarak belirlemeyi hedeflemektedir.

---

### Veri Setleri

#### Retrieval Değerlendirmesi

- TREC DL 2019 (passage ranking)
- TREC DL 2020 (passage ranking)
- namespace-Pt/msmarco (queries)
- namespace-Pt/msmarco-corpus

#### Chunking Değerlendirmesi

- lyft_2021 (finansal doküman)

#### Genel RAG Değerlendirmesi

- General capability benchmarks
- Domain-specific benchmarks
- RAG-specific evaluation datasets

---

### Kıyaslanan Araçlar ve Sistemler

#### RAG Workflow Bileşenleri

**1. Query Classification:**
- BERT-base-multilingual classifier (F1: 0.95)

**2. Chunking:**
- Token-level, Sentence-level, Semantic-level
- Chunk boyutları: 128, 256, 512, 1024, 2048
- Small-to-big, Sliding window teknikleri

**3. Embedding Modelleri:**
- BAAI/LLM-Embedder
- BAAI/bge serisi (small/base/large)
- Alibaba-NLP/gte serisi
- jinaai/jina-embeddings
- intfloat/e5 serisi
- sentence-transformers/all-mpnet-base-v2

**4. Retrieval Yöntemleri:**
- BM25 (sparse)
- Contriever (dense, unsupervised)
- LLM-Embedder (dense, supervised)
- Query Rewriting
- Query Decomposition
- HyDE (pseudo-document generation)
- Hybrid Search (sparse + dense)

**5. Vector Databases:**
- Milvus, Faiss, Chroma, Qdrant, Weaviate

**6. Reranking, Repacking, Summarization modülleri**

---

### Sonuçlar

#### Chunking

| Chunk Boyutu | Faithfulness | Relevancy |
|---|---|---|
| 2048 | 80.37 | 91.11 |
| 512 | **97.59** | **97.41** |
| 256 | 97.22 | 97.78 |

Optimal chunk boyutu: **512 token** (faithfulness ve relevancy dengesi).

#### Retrieval (TREC DL19, mAP)

| Yöntem | mAP |
|--------|-----|
| BM25 | 30.13 |
| Contriever | 23.99 |
| LLM-Embedder | 44.66 |
| + HyDE | 50.87 |
| + Hybrid Search | 47.14 |
| **+ HyDE + Hybrid** | **52.13** |

- **En iyi retrieval:** HyDE + Hybrid Search kombinasyonu
- **En iyi embedding:** BAAI/LLM-Embedder ve bge-large-en (benzer performans, LLM-Embedder 3x küçük)
- **Vector database:** Milvus tüm kriterleri karşılayan tek çözüm
- Sliding window chunking, original chunking'e göre faithfulness'ı artırmaktadır
- Query classification, gereksiz retrieval'ı azaltarak yanıt süresini düşürmektedir
- Multimodal retrieval, görsel soru-cevaplamada performansı artırmaktadır

---

### Önemli Atıflar

- Lewis et al. (2020): RAG — Temel RAG çalışması.
- Karpukhin et al. (2020): DPR — Dense passage retrieval.
- Gao et al. (2024): RAG survey — Retrieval yöntemlerinin sınıflandırması.
- Zhang et al. (2023): LLM-Embedder — Bu çalışmada önerilen embedding modeli.
- Xia et al. (2024): BAAI/bge serisi — Embedding model karşılaştırması.
- Gao & Callan (2021): HyDE — Pseudo-document generation ile retrieval iyileştirme.

---


## 13. Mohammadshahi, A. et al. (2023). "RQUGE: Reference-Free Metric for Evaluating Question Generation by Answering the Question"

**Yayın:** Findings of ACL 2023, pp. 6845–6867  
**Yazarlar:** Alireza Mohammadshahi, Thomas Scialom, Majid Yazdani, Pouya Yanki, Angela Fan, James Henderson, Marzieh Saeidi  
**Link:** https://aclanthology.org/2023.findings-acl.428.pdf

### Problem

Otomatik soru üretimi (QG) kalitesini değerlendiren mevcut metrikler (BLEU, ROUGE, BERTScore, BLEURT) referans soruya dayalı çalışmaktadır. Bu yaklaşımın iki temel sorunu:

1. **Pahalı insan referans soruları** gereklidir
2. **Geçerli ama farklı sorular cezalandırılır** — referansa leksikal veya anlamsal olarak benzemeyen geçerli sorular düşük skor alır

Önerilen çözüm: **RQUGE** — Referans soruya ihtiyaç duymadan, üretilen sorunun bağlam verildiğinde cevaplanabilirliğine dayalı bir değerlendirme metriği.

---

### Veri Setleri

- SQuAD (değerlendirme için)
- Çeşitli QG model çıktıları (farklı QG sistemlerinin ürettiği sorular)
- Out-of-domain QA veri setleri (sentetik veri ile iyileştirme deneyleri için)
- İnsan değerlendirme skorları (korelasyon hesaplama için)

---

### Kıyaslanan Araçlar ve Sistemler

#### Önerilen Sistem: RQUGE

İki modülden oluşmaktadır:

1. **Question-Answering (QA) Modülü:** Üretilen soruyu bağlam üzerinde cevaplar
2. **Span Scorer Modülü:** QA modülünün bulduğu cevap span'inin güvenilirliğini skorlar

Her iki modül de mevcut pre-trained modellerden kullanılmaktadır, ek eğitim gerektirmez.

#### Kıyaslanan Metrikler

- BLEU
- ROUGE
- BERTScore
- BLEURT

---

### Sonuçlar

- RQUGE, referans soru gerektirmeden insan değerlendirmesiyle daha yüksek korelasyon göstermiştir.
- Adversarial bozulmalara (corruptions) karşı BLEU/ROUGE'dan daha robust olduğu gösterilmiştir.
- QG modeli tarafından üretilen ve RQUGE ile sıralanan sentetik verilerle QA modellerinin fine-tune edilmesi, out-of-domain veri setlerinde performansı önemli ölçüde artırmıştır.
- Referans-tabanlı metriklerin geçerli ama farklı formülasyonlu soruları haksız yere cezalandırdığı doğrulanmıştır.

---

### Önemli Atıflar

- Papineni et al. (2002): BLEU — N-gram overlap metriği.
- Zhang et al. (2020): BERTScore — BERT embedding tabanlı benzerlik metriği.
- Sellam et al. (2020): BLEURT — BERT tabanlı learned metrik.
- Du et al. (2017): Neural question generation — QG baseline.
- Rajpurkar et al. (2016): SQuAD — QA/QG veri seti.

---

## 14. Siriwardhana, S. et al. (2023). "Improving the Domain Adaptation of Retrieval Augmented Generation (RAG) Models for Open Domain Question Answering"

**Yayın:** Transactions of the Association for Computational Linguistics (TACL), Vol. 11, pp. 1–17  
**Yazarlar:** Shamane Siriwardhana, Rivindu Weerasekera, Elliott Wen, Tharindu Kaluarachchi, Rajib Rana, Suranga Nanayakkara  
**DOI:** 10.1162/tacl_a_00530  
**Link:** https://aclanthology.org/2023.tacl-1.1.pdf

### Problem

RAG modeli yalnızca Wikipedia tabanlı bilgi kaynağı ile eğitilmiş ve değerlendirilmiştir. Sağlık, haberler veya konuşma gibi özelleştirilmiş alanlarda (domains) kullanım için optimize edilmemiştir.

Bu çalışmanın temel problemi:
- Orijinal RAG'ın retriever ve generator bileşenlerinin domain-specific bilgi kaynağına adaptasyonunun yetersiz olması
- Doküman encoder'ının (passage encoder) eğitim sırasında sabit tutulması nedeniyle yeni domain bilgisinin öğrenilememesi

Önerilen çözüm: **RAG-end2end** — Retriever ve generator'ın birlikte (joint) eğitildiği, tüm bilgi kaynağı bileşenlerinin güncellendiği bir RAG uzantısı.

---

### Veri Setleri

Üç farklı domain'den veri setleri kullanılmıştır:

| Domain | Veri Seti | Açıklama |
|--------|-----------|----------|
| COVID-19 | COVID-QA benzeri veri seti | Pandemi ile ilgili sorular |
| News | Haber tabanlı QA | Haber makalelerinden soru-cevap |
| Conversations | Konuşma tabanlı QA | Diyalog tabanlı bilgi erişimi |

Her domain için domain-specific knowledge base kullanılmıştır (Wikipedia dışı kaynaklar).

---

### Kıyaslanan Araçlar ve Sistemler

#### Önerilen Sistem: RAG-end2end

Orijinal RAG'dan farklı olarak:

1. **Retriever ve generator birlikte eğitilir** (end-to-end training)
2. **Doküman encoder'ı da güncellenir** (orijinal RAG'da sabit tutulur)
3. **Auxiliary training signal:** Model, harici bilgi kaynağından ilgili bilgiye erişerek verilen bir cümleyi yeniden oluşturmaya zorlanır (domain-specific bilgi enjeksiyonu)

#### Baseline Modeller

- Orijinal RAG (Lewis et al., 2020)
- RAG (domain-specific bilgi kaynağı ile, ancak end-to-end eğitim olmadan)

---

### Sonuçlar

- RAG-end2end, üç domain'de de (COVID-19, News, Conversations) orijinal RAG modeline göre önemli performans artışı sağlamıştır.
- Joint training (retriever + generator birlikte) domain adaptasyonunu belirgin şekilde iyileştirmektedir.
- Auxiliary reconstruction loss, domain-specific bilginin öğrenilmesine katkıda bulunmaktadır.
- Çalışma HuggingFace Transformers kütüphanesine entegre edilerek açık kaynak olarak paylaşılmıştır.

---

### Önemli Atıflar

- Lewis et al. (2020): RAG — Temel model, bu çalışmanın üzerine inşa edildiği yapı.
- Karpukhin et al. (2020): DPR — Dense retrieval, RAG'ın retriever bileşeni.
- Petroni et al. (2021): KILT — Knowledge-intensive language tasks benchmark.
- Izacard & Grave (2021): FiD (Fusion-in-Decoder) — Retrieval-augmented generation alternatifi.
- Guu et al. (2020): REALM — Pre-training sırasında retrieval kullanan model.

---


## 15. Saha, B., Saha, U. & Malik, M.Z. (2024). "QuIM-RAG: Advancing Retrieval-Augmented Generation with Inverted Question Matching for Enhanced QA Performance"

**Yayın:** IEEE Access, Volume 12, pp. 185401–185410  
**Yazarlar:** Binita Saha, Utsha Saha, Muhammad Zubair Malik  
**Kurum:** North Dakota State University  
**DOI:** 10.1109/ACCESS.2024.3513155  
**Link:** https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10781379

### Problem

Geleneksel RAG sistemleri büyük hacimli verilerle çalışırken iki temel zorlukla karşılaşmaktadır:

1. **Information dilution (bilgi seyrelmesi):** Veri hacmi arttığında yanıtların spesifikliği ve doğruluğu düşmektedir.
2. **Hallucination (halüsinasyon):** Model, dilbilgisel olarak tutarlı ancak olgusal olarak yanlış veya sorguyla alakasız çıktılar üretmektedir.

Bu çalışma, doküman parçalarından potansiyel sorular üreterek ve kullanıcı sorgusunu bu sorularla eşleştirerek en ilgili metin parçalarını belirlemeyi amaçlayan yeni bir retrieval mekanizması önermektedir: **QuIM-RAG (Question-to-question Inverted Index Matching)**.

---

### Veri Setleri

#### Özel Veri Seti (Custom Corpus)

NDSU (North Dakota State University) web sitesinden oluşturulmuştur:

| Kaynak | Scrape Edilen Link | Üretilen Soru | Chunk Sayısı |
|--------|-------------------|---------------|-------------|
| NDSU Catalog | 288 | 9,027 | 296 |
| NDSU Career Advising | 399 | 13,582 | 435 |
| **Toplam** | **687** | **22,609** | **731** |

- Web scraping ile toplanan ham veriler temizlenmiş ve 1000 token'lık chunk'lara bölünmüştür (200 karakter overlap)
- Her chunk için GPT-3.5-turbo-instruct ile soru setleri üretilmiştir
- Ground truth QA çiftleri manuel olarak hazırlanmıştır

---

### Kıyaslanan Araçlar ve Sistemler

#### Önerilen Sistem: QuIM-RAG

1. **Veri Hazırlama:** Web scraping → temizleme → chunking → LLM ile her chunk'tan soru üretimi
2. **Embedding:** BAAI/bge-large-en-v1.5 modeli ile sorular ve dokümanlar vektörlere dönüştürülür
3. **Quantization ve Inverted Index:** Embedding vektörleri prototype vektörlere kuantize edilir, inverted index oluşturulur (ChromaDB kullanılır)
4. **Query Matching:** Kullanıcı sorgusu embed edilir → en yakın prototype bulunur → o prototype'a ait sorular/chunk'lar getirilir (top-3)
5. **Generation:** Meta-LLaMA3-8B-instruct modeli getirilen chunk'ları context olarak kullanarak cevap üretir

#### Baseline

- Geleneksel RAG (doğrudan chunk embedding ile cosine similarity tabanlı retrieval)
- Aynı veri seti üzerinde, aynı LLM ile

---

### Sonuçlar

Değerlendirme metrikleri:
- **BERT-Score:** Üretilen cevap ile referans cevap arasındaki anlamsal benzerlik
- **RAGAS:** RAG sistemleri için özel değerlendirme framework'ü

Sonuçlar:
- QuIM-RAG, hem BERT-Score hem RAGAS metriklerinde geleneksel RAG'ı geçmiştir.
- Soru-soru eşleştirmesi (question-to-question matching), doğrudan doküman-sorgu eşleştirmesine göre daha doğru retrieval sağlamaktadır.
- Bilgi seyrelmesi problemi, chunk'ları sorulara dönüştürerek ve sorgu ile sorguyu eşleştirerek azaltılmıştır.
- Her yanıtla birlikte kaynak linkleri sunularak güvenilirlik artırılmıştır.

---

### Önemli Atıflar

- Lewis et al. (2020): RAG — Temel retrieval-augmented generation mimarisi.
- Lewis et al. (2021): PAQ (Probably Asked Questions) — QA-pair tabanlı retrieval yaklaşımı. QuIM-RAG'ın kavramsal öncüsü.
- Touvron et al. (2023): LLaMA — Generation modeli olarak kullanılan model ailesi.
- Xiao et al. (2023): BAAI/bge — Embedding modeli.
- Es et al. (2024): RAGAS — RAG evaluation framework'ü.
