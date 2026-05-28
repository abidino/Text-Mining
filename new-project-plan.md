## Revize Edilmiş Proje Planı (5-Günlük Uygulama Versiyonu)

> **Kısıt:** 5 tam gün, LLM destekli geliştirme. Akademik çerçeve korunuyor, implementasyon scope'u gerçekçi.

### Başlık

*"Software API Documentation Mining for Retrieval-Augmented Generation: A Multi-Stage Text Mining Pipeline for Technical QA Corpus Construction and Quality-Aware Retrieval"*

**Novelty:** QuIM-RAG (Saha et al., 2024) question-to-question matching'i genel web metinleri üzerinde yaptı. Bu proje, **mining pipeline kalitesinin QA corpus'una — ve dolayısıyla RAG performansına — etkisini** ablation study ile kanıtlıyor. Teknik API dokümantasyonuna özgü zorluklar (kod blokları, annotasyon yoğunluğu, sürüm özgüllüğü) mevcut çalışmalarda ele alınmamış.

---

### Problem Tanımı

QuIM-RAG, üniversite web sitesi gibi düz, yapısal olmayan metinleri kullanmıştır. Yazılım API dokümantasyonu farklı bir beast: iç içe geçmiş başlık hiyerarşisi, `@Bean`, `@EnableAutoConfiguration` gibi teknik named entity'ler, sürüm-spesifik kod blokları, deprecation notice'ları ve cross-reference linkler içerir. Ham bu veriyi doğrudan QA üretimine sokmak "junk-in, junk-out" sorununa yol açar. Bu proje, **mining pipeline'ının QA kalitesi üzerindeki etkisini** ölçen bir ablation study ile bunu kanıtlar.

**Research Questions:**
1. Multi-stage text mining (NER + kalite filtreleme + semantik kümeleme) teknik dokümantasyondan üretilen QA çiftlerinin kalitesini ölçülebilir biçimde artırıyor mu?
2. QA-pair tabanlı retrieval (question-to-question matching), teknik domanda ham chunk retrieval'ı ne ölçüde geçiyor?
3. BERTopic tabanlı kümeleme, LDA'ya kıyasla teknik corpus'ta topic coherence açısından üstün mü?

---

### Veri Seti

Spring ekosistemi üçlüsü (Spring Boot v4.x, Spring Data JPA, Spring Cloud Config/Gateway) — yeterli çeşitlilik ve hacim sağlıyor.

- Ham veri boyutu tahmini: ~3.000-4.000 paragraf
- Mining sonrası: ~1.000-1.500 kaliteli chunk
- Hedef QA çifti: ~1.000-1.500

---

### Yöntem — 5 Aşamalı Pipeline

**Aşama 1 — Yapısal Parsing ve Rule-Based NER**

Asciidoc formatının kendine özgü zorlukları var: `include::[]`, `[source,java]`, `xref:[]` direktifleri içerik değil markup. Parser bu direktifleri regex ile ayırır, kod bloklarını ayrı entity olarak işaretler.

NER katmanında Li et al. (2022) survey'i referans alınarak, **spaCy EntityRuler + regex pattern matcher** ile Spring'e özgü entity type'lar tanımlanacak:

| Entity Type | Pattern Örneği | Tespit Yöntemi |
|---|---|---|
| `ANNOTATION` | `@Transactional`, `@Bean` | `@[A-Z][a-zA-Z]+` regex |
| `CONFIG_KEY` | `spring.datasource.url` | `spring\.[a-z.]+` regex |
| `CLASS_NAME` | `JpaRepository`, `DataSource` | CamelCase + known suffixes |
| `EXCEPTION` | `LazyInitializationException` | `*Exception` pattern |
| `DEPENDENCY` | `spring-boot-starter-web` | `spring-*` artifact pattern |

> **Uygulama notu:** Tam BERT-based NER yerine rule-based yaklaşım tercih ediliyor — teknik dokümantasyonda entity'ler güçlü morfolojik pattern'lara sahip. Bu, Li et al.'ın önerdiği "domain-specific gazetteer + rule" kombinasyonuyla uyumlu.

**Aşama 2 — Dual-Signal Kalite Filtreleme (CLEAR-inspired)**

Chen & Mueller (2024)'ün CLEAR yaklaşımından esinlenerek, hibrit bir kalite skoru:

```
quality_score(p) = α × TF-IDF_importance(p) 
                 + β × entity_density(p)   ← Aşama 1'den gelen NER çıktısı
```

- **α = 0.6, β = 0.4** (başlangıç ağırlıkları, corpus istatistiklerine göre normalize)
- Eşik: alt %20'lik dilim eleniyor (deprecation notice, "see also" yönlendirmeleri, changelog girişleri)
- Ek binary filtre: 50 token'dan kısa paragraflar ve sadece kod içeren bloklar direkt eleniyor

> **Neden 2 sinyal?** 4 sinyalli orijinal formül güçlü ama tuning süresi 5 günde lüks. TF-IDF + entity_density zaten bilgi yoğunluğunu yakalıyor. Structural depth ve code_block_ratio bonus metrik olarak raporda tartışılabilir.

**Aşama 3 — Semantik Kümeleme (BERTopic vs LDA)**

Grootendorst (2022) açıkça LDA'nın yetersizliğini teknik metinler için de geçerli olan bag-of-words sorunuyla ortaya koyuyor. BERTopic pipeline:

```
Filtered Chunks → Sentence Embeddings (all-MiniLM-L6-v2) 
→ UMAP (dim reduction) → HDBSCAN (clustering) 
→ c-TF-IDF (topic representation)
```

**LDA karşılaştırması:** Aynı corpus üzerinde Gensim LDA çalıştırılacak, Topic Coherence (NPMI) ve Topic Diversity metrikleriyle karşılaştırılacak. BERTopic kütüphanesi bu karşılaştırmayı birkaç satır kodla yapılabilir kılıyor.

Wang et al. (2024) bulgusu olan **512 token optimal chunk size** bu aşamada chunk boyutu kararında referans alınacak.

**Aşama 4 — Multi-Granularity Sentetik QA Üretimi**

**Ollama (qwen2.5:14b)** ile lokal üretim yapılacak — geliştirme ve test süresince API maliyeti sıfır. Xia et al. (2023)'ün MultiFactor yaklaşımından ilham alarak **soru tipine göre çeşitlendirilmiş prompt'lar:**

| Soru Tipi | Örnek | Hedef | Prompt Stratejisi |
|---|---|---|---|
| Conceptual | "What is the purpose of `@Transactional`?" | Kavram anlama | "Generate a 'what is' question..." |
| Procedural | "How do you configure a custom DataSource?" | Adım adım uygulama | "Generate a 'how to' question..." |
| Diagnostic | "Why does `LazyInitializationException` occur?" | Hata analizi | "Generate a 'why does X happen' question..." |
| Comparative | "When should you use `@Query` over derived queries?" | Karar verme | "Generate a 'when/which' comparison question..." |

Her chunk için rastgele 1 tip seçilecek — bu QuIM-RAG'dan kritik farklılaşma noktası (onlar sadece factual sorular üretiyor).

> **Model stratejisi:**
> - **QA üretimi:** `qwen2.5:14b` (Ollama, lokal) — structured output'ta güçlü, M4 32GB'de ~25 tok/s
> - **RAG generator (ablation):** `llama3.2:3b` (Ollama, lokal) — kasıtlı küçük, pipeline farkını belirgin gösterir
> - **Final üretim (opsiyonel):** Sonuçlardan memnun kalınırsa GPT-4o-mini ile tek seferde yeniden üretim

**Aşama 5 — Validasyon ve RAG Değerlendirmesi**

Validasyon iki katmanlı:
1. **Otomatik:** Cosine similarity ile duplikasyon eleme (threshold > 0.92 → remove), BERTScore ile cevap-bağlam uyumu kontrolü
2. **Proxy RQUGE:** Mohammadshahi et al. (2023)'ün yaklaşımını basitleştirilmiş şekilde uygula — üretilen soruyu bir QA modeline (`deepset/roberta-base-squad2`) sor, cevap span'i orijinal context'te bulunuyorsa "answerable" say

RAG değerlendirmesi: RAGAS framework ile faithfulness, answer_relevancy, context_precision metrikleri.

---

### Ablation Study Tasarımı

Pipeline'ın her aşamasının katkısını izole ederek ölçen kontrollü deney:

| Deney | Retrieval Kaynağı | Beklenti |
|---|---|---|
| **E1 — Baseline** | Ham Asciidoc chunks (512 token, filtresiz) | En düşük retrieval kalitesi |
| **E4 — QA-Full** | Tam pipeline (NER + filtre + kümeleme + QA) | En yüksek beklenen başarı |

**Bonus (zaman kalırsa):**

| Deney | Retrieval Kaynağı | Beklenti |
|---|---|---|
| E2 — Filtered | E1 + Aşama 2 kalite filtresi | Noise azalır |
| E3 — Clustered | E2 + BERTopic kümeleme | Balanced coverage |

> **Minimum viable ablation:** E1 vs E4 karşılaştırması bile novelty'yi kanıtlar. E2, E3 eklenirse güçlenir ama zorunlu değil.

Her deneyde aynı embedding modeli (BGE-large-en-v1.5) ve aynı generator (`llama3.2:3b` via Ollama — küçük model, pipeline farkını belirgin gösterir) kullanılacak.

**Metrikler:**
- **Retrieval:** Hit@1, Hit@3, MRR
- **Cevap kalitesi:** BERTScore, Faithfulness (RAGAS)
- **Mining kalitesi:** Topic Coherence (NPMI), Topic Diversity

---

### Teknoloji Stack'i

```
Parsing:      Python regex + custom Asciidoc splitter
NER:          spaCy EntityRuler + regex patterns
Quality:      scikit-learn (TfidfVectorizer) + custom scoring
Topic:        BERTopic (UMAP + HDBSCAN + c-TF-IDF) + Gensim LDA
QA Gen:       Ollama — qwen2.5:14b (lokal, M4 optimized)
RAG Gen:      Ollama — llama3.2:3b (ablation generator)
Embeddings:   sentence-transformers (BAAI/bge-large-en-v1.5)
Vector Store: ChromaDB (kolay setup, persist destekli)
Evaluation:   RAGAS, BERTScore, transformers pipeline (QA proxy)
Orchestration: Jupyter Notebooks (her aşama ayrı notebook)
Hardware:     MacBook Pro M4, 32GB RAM
```

---

### Literatür Pozisyonlaması

| # | Paper | Projeye Katkısı |
|---|---|---|
| 1 | Lewis et al. (2020) | RAG temel mimarisi — projenin üzerine inşa edildiği paradigma |
| 2 | Gao et al. (2024) RAG Survey | RAG bileşenlerinin sınıflandırması, retrieval kalitesinin önemi |
| 3 | Li et al. (2022) NER Survey | NER yaklaşımlarının teorik zemini, rule-based vs deep learning |
| 4 | Chen & Mueller (2024) CLEAR | Kalite filtreleme yaklaşımının ilham kaynağı |
| 5 | Grootendorst (2022) BERTopic | LDA'ya karşı kullanılan topic modeling yöntemi |
| 6 | Sun et al. (2022) | Sentence similarity ve embedding yaklaşımları |
| 7 | Mulla & Gharpure (2023) | QG alan taraması, soru tipi çeşitlendirmesi |
| 8 | Ushio et al. (2022) | Generative QG modelleri ve benchmark'ları |
| 9 | Xia et al. (2023) MultiFactor | Multi-level content planning, soru çeşitliliği stratejisi |
| 10 | Long et al. (2024) | Sentetik veri üretimi survey, curation best practices |
| 11 | Ziegler et al. (2024) CRAFT | Corpus retrieval + augmentation yaklaşımı |
| 12 | Wang et al. (2024) | Chunk boyutu (512), embedding modeli seçimi (BGE), RAG best practices |
| 13 | Mohammadshahi et al. (2023) RQUGE | Referanssız QA validasyon metriği |
| 14 | Siriwardhana et al. (2023) | Domain adaptation for RAG |
| 15 | Saha et al. (2024) QuIM-RAG | Temel retrieval yöntemi, projenin doğrudan üzerine inşa ettiği çalışma |

---

### Proje Takvimi (5 Gün — LLM Destekli)

| Gün | Sabah (4-5 saat) | Öğleden Sonra (4-5 saat) | Çıktı |
|---|---|---|---|
| **1** | GitHub'dan Spring docs clone + Asciidoc parser yazımı (regex ile markup temizleme, kod blokları ayırma, 512-token chunking) | spaCy EntityRuler pattern'ları tanımla + NER pipeline'ı çalıştır + entity istatistikleri çıkar | `raw_chunks.json`, `chunks_with_entities.json`, NER coverage raporu |
| **2** | TF-IDF + entity_density kalite skoru implementasyonu + threshold belirleme + filtreleme | BERTopic çalıştır + LDA çalıştır + NPMI & Topic Diversity karşılaştırma tablosu | `filtered_chunks.json`, `topic_model_comparison.csv`, topic visualization |
| **3** | 4 soru tipi için prompt template'leri tasarla + küçük örnekle test + Ollama qwen2.5:14b ile batch QA üretimi başlat | QA üretimi tamamla + cosine similarity dedup + BERTScore ile kalite kontrol + proxy RQUGE | `qa_corpus.json` (~1000-1500 çift), kalite metrikleri |
| **4** | ChromaDB setup + E1 baseline index (ham chunks) + E4 full pipeline index (QA pairs) + test query seti hazırla (30-50 soru) | RAGAS evaluation çalıştır + Hit@K, MRR hesapla + E1 vs E4 karşılaştırma tablosu | `evaluation_results.csv`, ablation tablosu |
| **5** | Tüm sonuçları birleştir + grafikler (matplotlib/seaborn) + pipeline diyagramı | Rapor/sunum yazımı — Introduction, Method, Results, Discussion, Conclusion | Final rapor/sunum dosyası |

**Kritik zaman tasarrufu noktaları:**
- Gün 1: Parser'ı LLM ile birlikte yaz, regex pattern'ları hızla iterate et
- Gün 3: Ollama qwen2.5:14b lokal çalışır — API bekleme yok, iterasyon hızlı, maliyet sıfır
- Gün 4: Ablation'da llama3.2:3b kullan — küçük model farkı belirgin gösterir
- Gün 5: Rapor taslağını LLM'e yazdır, sen sadece düzenle ve Türkçe'ye uyarla

---

### Akademik Katkı (Novelty) Özeti

Projeyi savunurken şu argümanları kullan:

1. **Pipeline katkısı:** QuIM-RAG genel metin üzerinde soru üretir ve retrieval yapar. Bu proje, **mining pipeline kalitesinin** QA corpus'unu ve dolayısıyla RAG performansını nasıl etkilediğini ablation study ile kanıtlar.

2. **Domain-specific zorluklar:** Teknik API dokümantasyonuna özgü zorluklar (kod blokları, annotasyon yoğunluğu, sürüm özgüllüğü) mevcut çalışmalarda ele alınmamış.

3. **QA çeşitliliği:** 4 farklı soru tipi (conceptual, procedural, diagnostic, comparative) — QuIM-RAG sadece factual soru üretiyor.

4. **BERTopic vs LDA:** Teknik corpus'ta neural topic modeling'in geleneksel yöntemlere üstünlüğünün ampirik kanıtı.

Bu, "domain-specific mining pipeline design" sorusunu yanıtlayan özgün bir katkıdır.

---

### Risk Yönetimi

| Risk | Olasılık | Çözüm |
|---|---|---|
| Asciidoc parsing'de beklenmeyen format | Orta | İlk 100 dosyayı manuel incele, edge case'leri belirle |
| GPT-4o-mini API rate limit | Düşük | Batch boyutunu küçült, exponential backoff |
| BERTopic kötü cluster üretir | Düşük | min_topic_size parametresini ayarla, UMAP n_neighbors tune et |
| E1 vs E4 farkı anlamlı çıkmaz | Düşük | Beklenmez — ama olursa "pipeline overhead vs. gain" tartışması yap |
| Zaman yetmez | Orta | E2-E3 bonus deneyleri at, minimum E1 vs E4 + BERTopic vs LDA yeterli |