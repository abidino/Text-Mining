# Ablation Study Sonuçları

Tarih: 2026-06-01 10:36

## Retrieval Metrikleri (Tüm Kondisyonlar)

| Kondisyon | Açıklama | Hit@1 | Hit@3 | Hit@5 | MRR |
|-----------|----------|-------|-------|-------|-----|
| e1_raw_chunks | E1 — Ham chunk metni (baseline) | 0.980 | 1.000 | 1.000 | 0.987 |
| e2_text_mining_only | E2 — Sadece text mining (chunk domain) | 0.980 | 1.000 | 1.000 | 0.987 |
| e3_raw_qa_gpt4 | E3 — Ham + QA (GPT-4.1) | 0.980 | 1.000 | 1.000 | 0.990 |
| e4_filtered_qa_gpt4 | E4 — Text Mining + QA (GPT-4.1) | 0.980 | 1.000 | 1.000 | 0.990 |
| e5_raw_qa_llama | E5 — Ham + QA (llama3.2) | 0.840 | 0.980 | 1.000 | 0.902 |
| e6_filtered_qa_llama | E6 — Text Mining + QA (llama3.2) | 0.840 | 1.000 | 1.000 | 0.917 |

## RAG Metrikleri (Generator: gemma3:270m)

| Kondisyon | BERTScore F1 | BERTScore Recall | Cevap Oranı | Ort. Cevap Uzunluğu |
|-----------|-------------|-----------------|-------------|---------------------|
| e1_raw_chunks | 0.8559 | 0.8473 | 100.0% | 23 |
| e2_text_mining_only | 0.8474 | 0.8442 | 100.0% | 41 |
| e3_raw_qa_gpt4 | 0.8664 | 0.8654 | 100.0% | 37 |
| e4_filtered_qa_gpt4 | 0.8670 | 0.8643 | 98.0% | 34 |
| e5_raw_qa_llama | 0.8606 | 0.8583 | 100.0% | 36 |
| e6_filtered_qa_llama | 0.8601 | 0.8593 | 100.0% | 39 |

## RAG Metrikleri (Generator: llama3.2)

| Kondisyon | BERTScore F1 | BERTScore Recall | Cevap Oranı | Ort. Cevap Uzunluğu |
|-----------|-------------|-----------------|-------------|---------------------|
| e1_raw_chunks | 0.8400 | 0.8656 | 100.0% | 120 |
| e2_text_mining_only | 0.8404 | 0.8676 | 100.0% | 124 |
| e3_raw_qa_gpt4 | 0.8517 | 0.8748 | 100.0% | 105 |
| e4_filtered_qa_gpt4 | 0.8490 | 0.8708 | 100.0% | 103 |
| e5_raw_qa_llama | 0.8416 | 0.8686 | 100.0% | 118 |
| e6_filtered_qa_llama | 0.8383 | 0.8656 | 100.0% | 120 |

## İstatistiksel Anlamlılık (Wilcoxon Signed-Rank)


### Generator: gemma3:270m

| Karşılaştırma | Ölçülen Şey | BERT F1 A | BERT F1 B | Δ | p-değeri | Anlamlı? |
|---------------|-------------|-----------|-----------|---|---------|----------|
| e1_raw_chunks vs e2_text_mining_only | Text mining (chunk domain) | 0.8559 | 0.8474 | -0.0085 | 0.1205 | ✗ |
| e3_raw_qa_gpt4 vs e4_filtered_qa_gpt4 | Text mining (QA domain) | 0.8664 | 0.8670 | +0.0006 | 0.1057 | ✗ |
| e1_raw_chunks vs e3_raw_qa_gpt4 | QA format (ham veri) | 0.8559 | 0.8664 | +0.0105 | 0.0000 | ✓ |
| e2_text_mining_only vs e4_filtered_qa_gpt4 | QA format (temiz veri) | 0.8474 | 0.8670 | +0.0196 | 0.0116 | ✓ |
| e3_raw_qa_gpt4 vs e5_raw_qa_weak | QA üretici kalitesi (ham) | - | - | - | - | SKIPPED |
| e4_filtered_qa_gpt4 vs e6_filtered_qa_weak | QA üretici kalitesi (temiz) | - | - | - | - | SKIPPED |
| e5_raw_qa_weak vs e6_filtered_qa_weak | Text mining (zayıf QA domain) | - | - | - | - | SKIPPED |

### Generator: llama3.2

| Karşılaştırma | Ölçülen Şey | BERT F1 A | BERT F1 B | Δ | p-değeri | Anlamlı? |
|---------------|-------------|-----------|-----------|---|---------|----------|
| e1_raw_chunks vs e2_text_mining_only | Text mining (chunk domain) | 0.8400 | 0.8404 | +0.0004 | 0.3224 | ✗ |
| e3_raw_qa_gpt4 vs e4_filtered_qa_gpt4 | Text mining (QA domain) | 0.8517 | 0.8490 | -0.0027 | 0.9423 | ✗ |
| e1_raw_chunks vs e3_raw_qa_gpt4 | QA format (ham veri) | 0.8400 | 0.8517 | +0.0117 | 0.2257 | ✗ |
| e2_text_mining_only vs e4_filtered_qa_gpt4 | QA format (temiz veri) | 0.8404 | 0.8490 | +0.0086 | 0.0473 | ✓ |
| e3_raw_qa_gpt4 vs e5_raw_qa_weak | QA üretici kalitesi (ham) | - | - | - | - | SKIPPED |
| e4_filtered_qa_gpt4 vs e6_filtered_qa_weak | QA üretici kalitesi (temiz) | - | - | - | - | SKIPPED |
| e5_raw_qa_weak vs e6_filtered_qa_weak | Text mining (zayıf QA domain) | - | - | - | - | SKIPPED |

## İnsan Değerlendirmesi

### Generator: gemma3:270m — En İyi Cevap Kazanma

| Kondisyon | Kazanan Sayısı | Oran |
|-----------|---------------|------|
| e4_filtered_qa_gpt4 | 12 | %24 |
| e3_raw_qa_gpt4 | 11 | %22 |
| e6_filtered_qa_llama | 11 | %22 |
| e2_text_mining_only | 9 | %18 |
| e5_raw_qa_llama | 4 | %8 |
| e1_raw_chunks | 3 | %6 |

### Generator: llama3.2 — En İyi Cevap Kazanma

| Kondisyon | Kazanan Sayısı | Oran |
|-----------|---------------|------|
| e3_raw_qa_gpt4 | 14 | %28 |
| e4_filtered_qa_gpt4 | 13 | %26 |
| e1_raw_chunks | 8 | %16 |
| e6_filtered_qa_llama | 6 | %12 |
| e5_raw_qa_llama | 5 | %10 |
| e2_text_mining_only | 4 | %8 |

---

*Bu dosya otomatik olarak oluşturulmuştur. İnsan değerlendirme alanları manuel olarak doldurulmalıdır.*