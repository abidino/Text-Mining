# Text Mining Pipeline for RAG — Spring Framework Documentation

> **Yazılım API Dokümantasyonundan Retrieval-Augmented Generation için Çok Aşamalı Metin Madenciliği**

Bu proje, Spring Framework dokümantasyonundan yüksek kaliteli teknik soru-cevap (QA) corpus'u oluşturmak için tasarlanmış 5 aşamalı bir metin madenciliği pipeline'ı içerir. Pipeline; Asciidoc ayrıştırma, kural tabanlı NER, kalite filtreleme, BERTopic konu modelleme ve LLM tabanlı QA üretimi aşamalarını entegre eder.

## 📋 İçindekiler

- [Pipeline Mimarisi](#-pipeline-mimarisi)
- [Detaylı Pipeline Akışı](#-detaylı-pipeline-akışı)
- [Kurulum](#-kurulum)
- [Hızlı Başlangıç](#-hızlı-başlangıç)
- [Ablation Çalışması (E1-E6)](#-ablation-çalışması-e1-e6)
- [Demo Server](#-demo-server)
- [Çalışma Süreleri](#-çalışma-süreleri)
- [Proje Yapısı](#-proje-yapısı)

---

## 🏗️ Pipeline Mimarisi

```
Ham Asciidoc Dokümanları (367 dosya)
    │
    ▼
[Aşama 1] Yapısal Ayrıştırma + Chunk'lama
    │  → 1709 chunk (512 token max)
    ▼
[Aşama 2] Kural Tabanlı NER (spaCy + Regex)
    │  → 3290 varlık tespit edildi
    ▼
[Aşama 3] İkili-Sinyal Kalite Filtreleme
    │  → 1184 chunk korundu (%69.3)
    ▼
[Aşama 4] Semantik Konu Modelleme (BERTopic vs LDA)
    │  → 14 konu belirlendi
    ▼
[Aşama 5] LLM Tabanlı QA Üretimi
    │  → 1708 QA çifti (GPT-4.1)
    ▼
Teknik QA Corpus'u
```

---

## 🔬 Detaylı Pipeline Akışı

### Aşama 1: Yapısal Ayrıştırma ve Chunk'lama

**Dosya:** `src/service/parsing/DocumentParsingService.py`


#### 1.1. Kod Bloklarını Çıkarma (İLK ADIM)

**Dosya:** `src/service/parsing/AsciidocCleaner.py`

**Regex Pattern:**
```python
CODE_BLOCK_PATTERN = re.compile(
    r'(?:^\[source[^\]]*\]\n)?^----\s*\n(.*?)^----\s*$',
    re.MULTILINE | re.DOTALL
)
```

**Ne yapar:**
- Asciidoc kod bloklarını (`----` ile çevrili) tespit eder
- Kod içeriğini ayrı bir listeye kaydeder
- Kod bloğunu metinden çıkarır (sadece `\n` bırakır)

**Örnek:**
```asciidoc
[source,java]
----
@SpringBootApplication
public class MyApp {
    public static void main(String[] args) {
        SpringApplication.run(MyApp.class, args);
    }
}
----
```
→ Kod bloğu çıkarılır, `codeBlocks` listesine eklenir

#### 1.2. Asciidoc Markup Temizleme

**Dosya:** `src/service/parsing/AsciidocCleaner.py`

**Satır Bazlı Temizleme (18 regex pattern):**

| Pattern | Açıklama | Örnek |
|---------|----------|-------|
| `include::[^\]]*\]` | Include direktifleri | `include::partial.adoc[]` |
| `xref:[^\[]*\[[^\]]*\]` | Çapraz referanslar | `xref:boot.adoc[Spring Boot]` |
| `\[\[.*?\]\]` | Anchor'lar | `[[my-section]]` |
| `:!?[a-zA-Z_-]+!?:.*$` | Attribute tanımları | `:toc: left` |
| `^\[NOTE\|TIP\|WARNING\]` | Admonition blokları | `[NOTE]` |
| `^image::[^\]]*\]` | Resim referansları | `image::diagram.png[]` |
| `javadoc:\{[^}]+\}[^\s\[]*\[[^\]]*\]` | Javadoc + Asciidoc değişken | `javadoc:{url-lombok}[Lombok]` |

**Inline Markup Temizleme (8 regex pattern):**

| Pattern | Replacement | Açıklama |
|---------|-------------|----------|
| `` `([^`]+)` `` | `\1` | Inline kod: `` `@Bean` `` → `@Bean` |
| `\*\*([^*]+)\*\*` | `\1` | Kalın: `**bold**` → `bold` |
| `<<([^,>]+)[^>]*>>` | `\1` | Internal link: `<<section>>` → `section` |
| `link:[^\[]*\[([^\]]*)\]` | `\1` | Link: `link:url[text]` → `text` |
| `javadoc:([^\s\[]+)\[[^\]]*\]` | `\1` | Javadoc ref: `javadoc:DataSource[]` → `DataSource` |

**Çıktı:** Temiz düzyazı metin (kod blokları çıkarılmış, markup temizlenmiş)



#### 1.3. Başlık Bazlı Bölme

**Dosya:** `src/service/parsing/HeadingSplitter.py`

**Regex Pattern:**
```python
HEADING_PATTERN = re.compile(r'^(={1,5})\s+(.+)$', re.MULTILINE)
```

**Ne yapar:**
- Asciidoc başlıklarını tespit eder (`= Title`, `== Subtitle`, vb.)
- Başlık hiyerarşisini takip eder
- Her başlık altındaki metni ayrı bir section olarak ayırır

**Örnek:**
```asciidoc
= Spring Boot
== Auto-configuration
Auto-configuration automatically configures...
== Starters
Starters are dependency descriptors...
```

→ 2 section oluşur:
1. `hierarchy: ["Spring Boot", "Auto-configuration"]`, `text: "Auto-configuration automatically..."`
2. `hierarchy: ["Spring Boot", "Starters"]`, `text: "Starters are dependency..."`

#### 1.4. Chunk'lama (512 Token Maksimum)

**Dosya:** `src/service/parsing/Chunker.py`

**Strateji:** Paragraf bazlı → Cümle bazlı geri dönüş

**Algoritma:**
1. **Token tahmini:** `len(text) // 4` (yaklaşık)
2. **Paragraf bölme:** `\n\n+` regex ile ayır
3. **Paragrafları birleştir:** 512 token'ı geçmeyecek şekilde
4. **Aşırı büyük paragraflar:** Cümle bazlı böl (`(?<=[.!?])\s+` regex)

**Örnek:**
```
Paragraf 1 (200 token)
Paragraf 2 (250 token)  → Chunk 1 (450 token)
Paragraf 3 (300 token)  → Chunk 2 (300 token)
Paragraf 4 (800 token)  → Cümle bazlı bölünür → Chunk 3, 4
```

**Çıktı:** `raw_chunks.json` (1709 chunk)

---

### Aşama 2: Adlandırılmış Varlık Tanıma (NER)

**Dosya:** `src/service/enrichment/NerEnrichmentService.py`

**İkili Çıkarma Stratejisi:**
1. **spaCy EntityRuler** (gazetteer desenleri)
2. **Regex Extractor** (kaçırılan varlıklar için)
3. **Pozisyon bazlı tekilleştirme** (aynı span'i iki kez saymama)

#### 2.1. spaCy EntityRuler Desenleri

**Dosya:** `src/service/enrichment/EntityRulerFactory.py`

5 varlık tipi için gazetteer desenleri:

| Varlık Tipi | Desen Örnekleri |
|-------------|-----------------|
| **ANNOTATION** | `@SpringBootApplication`, `@Transactional`, `@Bean` |
| **CONFIG_KEY** | `spring.datasource.url`, `server.port`, `logging.level.root` |
| **CLASS_NAME** | `JpaRepository`, `DataSource`, `RestTemplate` |
| **EXCEPTION** | `LazyInitializationException`, `NullPointerException` |
| **DEPENDENCY** | `spring-boot-starter-web`, `spring-data-jpa` |

#### 2.2. Regex Fallback Desenleri

**Dosya:** `src/service/enrichment/RegexExtractor.py`

```python
REGEX_PATTERNS = {
    EntityType.ANNOTATION: re.compile(r'@[A-Z][a-zA-Z]+(?:\([^)]*\))?'),
    EntityType.CONFIG_KEY: re.compile(r'(?:spring|server|management|logging)\.[a-z][a-z0-9._-]+'),
    EntityType.CLASS_NAME: re.compile(
        r'\b[A-Z][a-z]+(?:[A-Z][a-z]+){1,}'
        r'(?:Repository|Service|Controller|Factory|Builder|Handler|...)\b'
    ),
    EntityType.EXCEPTION: re.compile(r'\b[A-Z][a-zA-Z]*Exception\b'),
    EntityType.DEPENDENCY: re.compile(r'spring-(?:boot|cloud|data|security)-[a-z-]+'),
}
```

**Çıktı:** `chunks_with_entities.json` (3290 varlık tespit edildi)



---

### Aşama 3: Kalite Filtreleme

**Dosya:** `src/service/enrichment/QualityScorer.py`

**İkili-Sinyal Skorlama:**

```
quality_score = α × TF-IDF_norm + β × entity_density_norm
```

**Parametreler:**
- `α = 0.6` (TF-IDF ağırlığı)
- `β = 0.4` (Varlık yoğunluğu ağırlığı)

**Filtreleme Adımları:**

1. **TF-IDF Hesaplama:**
   - scikit-learn `TfidfVectorizer` kullanılır
   - `max_features=10000`, `stop_words="english"`
   - Her chunk için ortalama TF-IDF skoru hesaplanır

2. **Varlık Yoğunluğu:**
   ```python
   entity_density = entity_count / (token_count / 100)
   ```

3. **Normalizasyon:**
   ```python
   normalized = (value - min) / (max - min + 1e-8)
   ```

4. **İkili Filtreler:**
   - Minimum 50 token
   - Maksimum 2000 token

5. **Yüzdelik Filtre:**
   - Alt %20'lik dilim elenir
   - Threshold: `np.percentile(scores, 20)`

**Sonuç:**
- **Giriş:** 1708 chunk
- **Çıkış:** 1184 chunk (%69.3 koruma oranı)
- **Elenen:** 524 chunk (%30.7)

**Çıktı:** `filtered_chunks.json`

---

### Aşama 4: Konu Modelleme

**Dosya:** `src/service/topic/TopicModelingService.py`

#### 4.1. BERTopic Pipeline

**Dosya:** `src/service/topic/BertopicRunner.py`

**Adımlar:**
1. **Cümle Embedding:** `all-MiniLM-L6-v2` (sentence-transformers)
2. **Boyut Azaltma:** UMAP (n_components=5, n_neighbors=15)
3. **Kümeleme:** HDBSCAN (min_cluster_size=10)
4. **Konu Temsili:** c-TF-IDF (class-based TF-IDF)

**Sonuç:** 14 konu belirlendi (otomatik)

#### 4.2. LDA Baseline

**Dosya:** `src/service/topic/LdaRunner.py`

**Adımlar:**
1. **Önişleme:** Tokenization, stopword removal, lemmatization
2. **Sözlük Oluşturma:** Gensim `Dictionary`
3. **Bag-of-Words:** Corpus oluşturma
4. **LDA Modeli:** `n_topics=15` (manuel)

#### 4.3. Metrik Karşılaştırması

| Metrik | BERTopic | LDA | İyileştirme |
|--------|----------|-----|-------------|
| **NPMI Coherence** | 0.1876 | 0.0573 | **+%77** |
| **Topic Diversity** | 0.6214 | 0.56 | +%4 |
| **Konu Sayısı** | 14 (otomatik) | 15 (manuel) | — |

**Çıktılar:**
- `topic_model_comparison.json` (karşılaştırma sonuçları)
- `chunks_with_topics.json` (her chunk'a `topicId` ve `topicKeywords` eklendi)
- `bertopic_model` (model dosyası)



---

### Aşama 5: QA Üretimi

**Dosya:** `src/service/generation/QaGenerationService.py`

**Çok-Granüler Prompting Stratejisi:**

| Soru Tipi | Şablon | Örnek |
|-----------|--------|-------|
| **Conceptual** | "What is X?" | "What is @SpringBootApplication annotation?" |
| **Procedural** | "How to X?" | "How do you configure a custom DataSource?" |
| **Diagnostic** | "Why does X occur?" | "Why does LazyInitializationException occur?" |
| **Comparative** | "What is the difference between X and Y?" | "What is the difference between @Component and @Service?" |

**Prompt Yapısı:**
```
You are a technical documentation expert for Spring Framework.
Generate a {question_type} question and answer based on this content.

Content:
{chunk_text}

Requirements:
- Question must be specific and answerable from the content
- Answer must be concise (2-3 sentences)
- Use technical terminology correctly

Output format:
Question: [your question]
Answer: [your answer]
```

**QA Üretici Modeller:**
- **GPT-4.1** (OpenAI API): Yüksek kaliteli QA
- **llama3.2** (Ollama, lokal): Orta kaliteli QA

**Çıktılar:**
- `qa_corpus.jsonl` (filtrelenmiş chunk'lardan GPT-4.1 ile, 1184 QA)
- `qa_corpus_raw_gpt4.jsonl` (ham chunk'lardan GPT-4.1 ile, 1708 QA)
- `qa_corpus_raw_llama.jsonl` (ham chunk'lardan llama3.2 ile, 1708 QA)
- `qa_corpus_filtered_llama.jsonl` (filtrelenmiş chunk'lardan llama3.2 ile, 1184 QA)

---

## 🚀 Kurulum

### Gereksinimler

- **Python:** 3.11+
- **uv:** Python paket yöneticisi ([kurulum](https://docs.astral.sh/uv/))
- **Ollama:** Lokal LLM çalıştırma ([kurulum](https://ollama.ai/))
- **OpenAI API Key:** GPT-4.1 için (opsiyonel)

### 1. Projeyi Klonlayın

```bash
git clone <repo-url>
cd text-mining-project
```

### 2. Bağımlılıkları Yükleyin

```bash
# uv ile otomatik virtual environment + bağımlılık yükleme
uv sync
```

### 3. Ollama Modellerini İndirin

```bash
# Ollama'yı başlatın (ayrı terminal)
ollama serve

# Modelleri indirin
ollama pull gemma3:270m
ollama pull llama3.2
```

### 4. Ortam Değişkenlerini Ayarlayın

`.env` dosyası oluşturun:

```bash
# OpenAI API (QA üretimi için)
OPENAI_API_KEY=your_key_here

# Ollama (RAG değerlendirmesi için)
EVAL_PROVIDER=ollama
EVAL_BASE_URL=http://localhost:11434
EVAL_MODELS=gemma3:270m,llama3.2

# QA Üretimi
QA_PROVIDER=openai
QA_MODEL=gpt-4.1-turbo
QA_BASE_URL=https://api.openai.com/v1
```

### 5. Ham Veriyi Hazırlayın

Spring Framework dokümantasyonunu `data/raw/` altına yerleştirin:

```
data/raw/
├── spring-boot/          # Spring Boot .adoc dosyaları
├── spring-data-jpa/      # Spring Data JPA .adoc dosyaları
└── spring-cloud-gateway/ # Spring Cloud Gateway .adoc dosyaları
```

---

## ⚡ Hızlı Başlangıç

### Tüm Pipeline'ı Çalıştırma

```bash
# Tüm 5 aşamayı sırayla çalıştır
uv run python main.py
```

**Çıktılar:**
- `data/processed/raw_chunks.json` (1709 chunk)
- `data/processed/chunks_with_entities.json` (NER eklenmiş)
- `data/processed/filtered_chunks.json` (1184 chunk)
- `data/processed/chunks_with_topics.json` (konu ID'leri eklenmiş)
- `data/processed/topic_model_comparison.json` (BERTopic vs LDA)
- `data/processed/qa_corpus.jsonl` (1184 QA çifti)



### Tek Aşama Çalıştırma

```bash
# Sadece parsing
uv run python main.py parsing

# Sadece NER
uv run python main.py ner

# Sadece kalite filtreleme
uv run python main.py filter

# Sadece konu modelleme
uv run python main.py topics

# Sadece QA üretimi
uv run python main.py qa
```

---

## 🧪 Ablation Çalışması (E1-E6)

Ablation çalışması, text mining ve QA formatının etkilerini izole etmek için 6 kondisyon karşılaştırır.

### Kondisyon Tanımları

| Kondisyon | Text Mining | QA Üretimi | QA Üretici | Corpus Boyutu | Açıklama |
|-----------|-------------|------------|------------|---------------|----------|
| **E1** | ✗ | ✗ | — | 1709 | Ham chunk metni (baseline) |
| **E2** | ✓ | ✗ | — | 1184 | Sadece text mining |
| **E3** | ✗ | ✓ | GPT-4.1 | 1708 | Ham + GPT-4.1 QA |
| **E4** | ✓ | ✓ | GPT-4.1 | 1184 | Full pipeline (GPT-4.1) |
| **E5** | ✗ | ✓ | llama3.2 | 1708 | Ham + llama3.2 QA |
| **E6** | ✓ | ✓ | llama3.2 | 1184 | Text mining + llama3.2 QA |

### Ortak Adımlar (Tüm Kondisyonlar İçin)

#### 1. Pipeline'ı Çalıştır (ZORUNLU)

```bash
# Tüm aşamaları çalıştır
uv run python main.py
```

Bu adım şunları üretir:
- `raw_chunks.json` → E1, E3, E5 için gerekli
- `filtered_chunks.json` → E2, E4, E6 için gerekli
- `qa_corpus.jsonl` → E4 için gerekli (filtrelenmiş + GPT-4.1)

#### 2. Ek QA Corpus'ları Üret

**E3 için (Ham + GPT-4.1):**
```bash
# Zaten main.py içinde üretilmiş olabilir
# Eğer yoksa:
uv run python scripts/RunQaGeneration.py \
  --input data/processed/raw_chunks.json \
  --output data/processed/qa_corpus_raw_gpt4.jsonl \
  --provider openai \
  --model gpt-4.1-turbo
```

**E5 için (Ham + llama3.2):**
```bash
uv run python scripts/RunQaGeneration.py \
  --input data/processed/raw_chunks.json \
  --output data/processed/qa_corpus_raw_llama.jsonl \
  --provider ollama \
  --model llama3.2
```

**E6 için (Filtrelenmiş + llama3.2):**
```bash
uv run python scripts/RunQaGeneration.py \
  --input data/processed/filtered_chunks.json \
  --output data/processed/qa_corpus_filtered_llama.jsonl \
  --provider ollama \
  --model llama3.2
```

### Ablation Çalışmasını Çalıştırma

```bash
# İlk kez çalıştırıyorsanız (index'leri oluşturur):
uv run python scripts/RunAblationStudy.py

# Index'ler zaten varsa (daha hızlı):
uv run python scripts/RunAblationStudy.py --skip-build

# Sadece retrieval değerlendirmesi (RAG olmadan):
uv run python scripts/RunAblationStudy.py --retrieval-only
```

**Bu script şunları yapar:**

1. **6 ChromaDB koleksiyonu oluşturur:**
   - `e1_raw_chunks` (ham chunk metni)
   - `e2_text_mining_only` (filtrelenmiş chunk metni)
   - `e3_raw_qa_gpt4` (ham + GPT-4.1 QA)
   - `e4_filtered_qa_gpt4` (filtrelenmiş + GPT-4.1 QA)
   - `e5_raw_qa_llama` (ham + llama3.2 QA)
   - `e6_filtered_qa_llama` (filtrelenmiş + llama3.2 QA)

2. **Retrieval metrikleri hesaplar:**
   - Hit@1, Hit@3, Hit@5, MRR
   - 50 test sorusu üzerinde

3. **RAG değerlendirmesi yapar:**
   - 2 generator model (gemma3:270m, llama3.2)
   - BERTScore F1, Recall
   - Cevap oranı, ortalama cevap uzunluğu

4. **İstatistiksel anlamlılık testleri:**
   - Wilcoxon signed-rank test
   - 7 karşılaştırma (E1 vs E2, E3 vs E4, vb.)

5. **İnsan değerlendirme formu oluşturur:**
   - `human_evaluation_form_gemma3_270m.json`
   - `human_evaluation_form_llama3_2.json`

6. **Özet rapor üretir:**
   - `ablation_results_summary.md`

**Çıktılar:**
```
data/evaluation/
├── retrieval_metrics.json
├── rag_evaluation_gemma3_270m.json
├── rag_evaluation_llama3_2.json
├── statistical_significance.json
├── human_evaluation_form_gemma3_270m.json
├── human_evaluation_form_llama3_2.json
└── ablation_results_summary.md
```



### Kondisyonlar Arası Farklar

#### E1 vs E2: Text Mining Etkisi (Chunk Domain)
- **Fark:** E2'de kalite filtreleme uygulanmış (1184 chunk vs 1709)
- **Ölçülen:** Text mining'in chunk retrieval'a etkisi
- **Sonuç:** İstatistiksel olarak anlamlı değil (Δ=-0.0063, p=0.172)

#### E3 vs E4: Text Mining Etkisi (QA Domain)
- **Fark:** E4'te filtrelenmiş chunk'lardan QA üretilmiş
- **Ölçülen:** Text mining'in QA domain'deki etkisi
- **Sonuç:** İstatistiksel olarak anlamlı değil (Δ=-0.0058, p=0.533)

#### E1 vs E3: QA Formatının Etkisi (Ham Veri)
- **Fark:** E3'te GPT-4.1 ile QA formatı
- **Ölçülen:** QA formatının ham veri üzerindeki etkisi
- **Sonuç:** **İstatistiksel olarak anlamlı** (Δ=+0.0131, p<0.001) ✅

#### E3 vs E5: QA Üretici Model Kalitesi
- **Fark:** GPT-4.1 vs llama3.2
- **Ölçülen:** QA üretici model kalitesinin etkisi
- **Sonuç:** BERTScore'da anlamlı değil, ama insan değerlendirmesinde GPT-4.1 açık ara üstün

---

## 🖥️ Demo Server

**Dosya:** `scripts/DemoServer.py`

Demo server, iki kondisyonu yan yana karşılaştırmak için web arayüzü sağlar.

### Çalıştırma

```bash
# ÖNCE: Ablation çalışmasını çalıştırın (ChromaDB index'leri gerekli)
uv run python scripts/RunAblationStudy.py

# Demo server'ı başlatın
uv run python scripts/DemoServer.py
```

**Tarayıcıda açın:** http://localhost:8888

### Özellikler

- **Kondisyon seçimi:** E1-E6 arası herhangi iki kondisyonu karşılaştırın
- **Model seçimi:** gemma3:270m veya llama3.2
- **Yan yana cevaplar:** İki kondisyonun cevabını aynı anda görün
- **Kaynak gösterimi:** Top-3 retrieval sonuçları ve distance skorları
- **Gerçek zamanlı:** Her soru için canlı LLM çağrısı

### Örnek Sorular

```
- What is @SpringBootApplication annotation?
- How do you configure a custom DataSource in Spring Boot?
- Why does LazyInitializationException occur in Spring Data JPA?
- What is the difference between @Component and @Service?
- How does Spring Cloud Gateway route requests?
```

### Ortam Değişkenleri

```bash
# Demo server portu (varsayılan: 8888)
export DEMO_PORT=8888

# Generator modeller (virgülle ayrılmış)
export EVAL_MODELS=gemma3:270m,llama3.2

# LLM provider
export EVAL_PROVIDER=ollama
export EVAL_BASE_URL=http://localhost:11434
```

---

## ⏱️ Çalışma Süreleri

**Test Ortamı:** MacBook Pro M4, 32GB RAM

| Aşama | Süre | Açıklama |
|-------|------|----------|
| **Aşama 1: Parsing** | ~2 dakika | 367 .adoc dosyası → 1709 chunk |
| **Aşama 2: NER** | ~3 dakika | spaCy + regex, 1708 chunk |
| **Aşama 3: Filtering** | ~30 saniye | TF-IDF + kalite skorlama |
| **Aşama 4: Topic Modeling** | ~5 dakika | BERTopic + LDA karşılaştırması |
| **Aşama 5: QA Generation** | **~2-4 saat** | GPT-4.1 API (1184 chunk × ~6s/chunk) |
| **Toplam (QA hariç)** | **~10 dakika** | İlk 4 aşama |
| **Toplam (QA dahil)** | **~2-4 saat** | Tüm pipeline |

### Ablation Çalışması Süreleri

| Adım | Süre | Açıklama |
|------|------|----------|
| **Index Building** | ~5 dakika | 6 ChromaDB koleksiyonu oluşturma |
| **Retrieval Eval** | ~1 dakika | 50 soru × 6 kondisyon |
| **RAG Eval (1 model)** | **~15-20 dakika** | 50 soru × 6 kondisyon × ~3s/soru |
| **RAG Eval (2 model)** | **~30-40 dakika** | gemma3:270m + llama3.2 |
| **Toplam** | **~35-45 dakika** | Tüm ablation çalışması |

### QA Üretimi Hızlandırma İpuçları

1. **Lokal LLM kullanın:** llama3.2 (Ollama) GPT-4.1'den ~10x daha hızlı
2. **Batch processing:** Birden fazla chunk'ı paralel işleyin
3. **Resume özelliği:** Script kesintiye uğrarsa kaldığı yerden devam eder
4. **Daha küçük corpus:** Test için ilk 100 chunk ile başlayın

```bash
# İlk 100 chunk ile test
head -100 data/processed/filtered_chunks.json > data/processed/test_chunks.json
uv run python main.py qa --input data/processed/test_chunks.json
```



---

## 📁 Proje Yapısı

```
text-mining-project/
├── data/
│   ├── raw/                          # Ham Asciidoc dokümanları
│   │   ├── spring-boot/
│   │   ├── spring-data-jpa/
│   │   └── spring-cloud-gateway/
│   ├── processed/                    # Pipeline çıktıları
│   │   ├── raw_chunks.json           # Aşama 1 çıktısı (1709 chunk)
│   │   ├── chunks_with_entities.json # Aşama 2 çıktısı (NER eklenmiş)
│   │   ├── filtered_chunks.json      # Aşama 3 çıktısı (1184 chunk)
│   │   ├── chunks_with_topics.json   # Aşama 4 çıktısı (konu ID'leri)
│   │   ├── topic_model_comparison.json # BERTopic vs LDA
│   │   ├── qa_corpus.jsonl           # Aşama 5 çıktısı (E4)
│   │   ├── qa_corpus_raw_gpt4.jsonl  # E3 için
│   │   ├── qa_corpus_raw_llama.jsonl # E5 için
│   │   └── qa_corpus_filtered_llama.jsonl # E6 için
│   ├── evaluation/                   # Değerlendirme sonuçları
│   │   ├── chromadb/                 # Vector store (6 koleksiyon)
│   │   ├── retrieval_metrics.json
│   │   ├── rag_evaluation_*.json
│   │   ├── statistical_significance.json
│   │   ├── human_evaluation_form_*.json
│   │   └── ablation_results_summary.md
│   └── test_queries.json             # 50 test sorusu
│
├── src/
│   ├── domain/
│   │   ├── model/                    # Chunk, Entity veri modelleri
│   │   └── enum/                     # EntityType enum
│   ├── infrastructure/
│   │   ├── config/                   # PipelineConfig
│   │   ├── connector/                # LlmConnector (OpenAI, Ollama)
│   │   └── repository/               # FileRepository, VectorStoreRepository
│   ├── service/
│   │   ├── parsing/                  # Aşama 1: Parsing
│   │   │   ├── DocumentParsingService.py
│   │   │   ├── AsciidocCleaner.py    # Regex temizleme
│   │   │   ├── HeadingSplitter.py    # Başlık bazlı bölme
│   │   │   └── Chunker.py            # 512-token chunk'lama
│   │   ├── enrichment/               # Aşama 2-3: NER + Filtering
│   │   │   ├── NerEnrichmentService.py
│   │   │   ├── EntityRulerFactory.py # spaCy gazetteer
│   │   │   ├── RegexExtractor.py     # Regex fallback
│   │   │   └── QualityScorer.py      # TF-IDF + entity density
│   │   ├── topic/                    # Aşama 4: Topic Modeling
│   │   │   ├── TopicModelingService.py
│   │   │   ├── BertopicRunner.py
│   │   │   └── LdaRunner.py
│   │   ├── generation/               # Aşama 5: QA Generation
│   │   │   └── QaGenerationService.py
│   │   └── evaluation/               # Değerlendirme servisleri
│   │       ├── RetrievalEvaluationService.py
│   │       └── RagEvaluationService.py
│   └── pipeline/
│       └── Pipeline.py               # Ana orchestrator
│
├── scripts/
│   ├── RunAblationStudy.py           # 6-kondisyon ablation çalışması
│   ├── RunQaGeneration.py            # Ek QA corpus üretimi
│   ├── LdaGridSearch.py              # LDA hiperparametre optimizasyonu
│   ├── DemoServer.py                 # Web demo (yan yana karşılaştırma)
│   ├── generate_results_summary.py   # Sonuç özeti
│   └── statistical_significance.py   # Wilcoxon testleri
│
├── main.py                           # Pipeline entry point
├── pyproject.toml                    # Bağımlılıklar (uv)
├── .env                              # Ortam değişkenleri
├── README.md                         # Bu dosya
├── RAPOR.md                          # Detaylı rapor (Türkçe)
└── RAPOR_IEEE.html                   # IEEE formatında rapor
```

---

## 🔧 Ek Scriptler

### LDA Grid Search

LDA'nın en iyi konu sayısını bulmak için:

```bash
uv run python scripts/LdaGridSearch.py
```

**Çıktı:** `data/evaluation/lda_grid_search_results.json`

**Test edilen k değerleri:** 5, 8, 10, 12, 15, 18, 20, 25

### İstatistiksel Anlamlılık Testleri

Wilcoxon signed-rank testlerini ayrı çalıştırmak için:

```bash
uv run python scripts/statistical_significance.py
```

### Sonuç Özeti Oluşturma

Tüm değerlendirme sonuçlarını özetleyen markdown raporu:

```bash
uv run python scripts/generate_results_summary.py
```

---

## 📊 Temel Bulgular

### 1. BERTopic > LDA

- **NPMI Coherence:** 0.1876 vs 0.0573 (+%77)
- **Topic Diversity:** 0.6214 vs 0.56 (+%4)
- **Sonuç:** BERTopic teknik metin kümelemede LDA'yı geçiyor

### 2. QA Formatı Asıl Sürücü

- **E1 → E3:** +0.0131 BERTScore F1 (p<0.001) ✅
- **E2 → E4:** +0.0136 BERTScore F1 (p=0.003) ✅
- **Sonuç:** QA formatı istatistiksel olarak anlamlı iyileşme sağlıyor

### 3. Text Mining Tek Başına Anlamlı Değil

- **E1 → E2:** -0.0063 BERTScore F1 (p=0.172) ❌
- **E3 → E4:** -0.0058 BERTScore F1 (p=0.533) ❌
- **Sonuç:** Kalite filtreleme tek başına BERTScore'u iyileştirmiyor

### 4. İnsan Değerlendirmesi: GPT-4.1 QA Dominansı

- **E3 (Ham + GPT-4.1):** %36 kazanma oranı (gemma3 generator)
- **E4 (Full pipeline):** %28 kazanma oranı
- **E3+E4 toplam:** %64 kazanma oranı
- **Sonuç:** Yüksek kaliteli QA üretimi faktüel doğruluk açısından belirleyici

---

## 🐛 Sorun Giderme

### Ollama Bağlantı Hatası

```bash
# Ollama'nın çalıştığından emin olun
ollama serve

# Modellerin indirildiğini kontrol edin
ollama list
```

### OpenAI API Rate Limit

```bash
# .env dosyasında timeout artırın
QA_TIMEOUT=120

# Veya lokal llama3.2 kullanın
QA_PROVIDER=ollama
QA_MODEL=llama3.2
```

### ChromaDB Index Hatası

```bash
# Index'leri sıfırlayın
rm -rf data/evaluation/chromadb/

# Yeniden oluşturun
uv run python scripts/RunAblationStudy.py
```

### spaCy Model Eksik

```bash
# spaCy İngilizce modelini indirin
python -m spacy download en_core_web_sm
```

---

## 📚 Referanslar

1. Lewis, P., vd. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS*.
2. Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv*.
3. Chen, J. & Mueller, J. (2024). CLEAR: Curation via LLM-Enhanced Autonomous Retrieval. *arXiv*.
4. Wang, L., vd. (2024). Searching for Best Practices in Retrieval-Augmented Generation. *arXiv*.

---

## 📝 Lisans

Bu proje akademik araştırma amaçlıdır.

---

## 👥 Katkıda Bulunanlar

- **Proje Sahibi:** [Abidin Özdurmaz]
- **Danışman:** [Furkan Göz]
- **Kurum:** [Kocaeli Üniversitesi]

---

## 📧 İletişim

Sorularınız için: [contact@abidino.dev]

---

**Son Güncelleme:** 2026
