# Ablation Study Sonuçları

Tarih: 2026-06-01 15:17

## Retrieval Metrikleri (Tüm Kondisyonlar)

| Kondisyon | Açıklama | Hit@1 | Hit@3 | Hit@5 | MRR |
|-----------|----------|-------|-------|-------|-----|
| e1_raw_chunks | E1 — Ham chunk metni (baseline) | 0.940 | 1.000 | 1.000 | 0.970 |
| e2_text_mining_only | E2 — Sadece text mining (chunk domain) | 0.980 | 1.000 | 1.000 | 0.990 |
| e3_raw_qa_gpt4 | E3 — Ham + QA (GPT-4.1) | 0.980 | 1.000 | 1.000 | 0.990 |
| e4_filtered_qa_gpt4 | E4 — Text Mining + QA (GPT-4.1) | 0.980 | 1.000 | 1.000 | 0.990 |
| e5_raw_qa_llama | E5 — Ham + QA (llama3.2) | 0.980 | 0.980 | 1.000 | 0.985 |
| e6_filtered_qa_llama | E6 — Text Mining + QA (llama3.2) | 0.940 | 0.980 | 1.000 | 0.961 |

## RAG Metrikleri (Generator: gemma3:270m)

| Kondisyon | BERTScore F1 | BERTScore Recall | Cevap Oranı | Ort. Cevap Uzunluğu |
|-----------|-------------|-----------------|-------------|---------------------|
| e1_raw_chunks | 0.8568 | 0.8472 | 98.0% | 21 |
| e2_text_mining_only | 0.8505 | 0.8447 | 100.0% | 88 |
| e3_raw_qa_gpt4 | 0.8699 | 0.8679 | 100.0% | 35 |
| e4_filtered_qa_gpt4 | 0.8641 | 0.8627 | 98.0% | 36 |
| e5_raw_qa_llama | 0.8641 | 0.8609 | 100.0% | 32 |
| e6_filtered_qa_llama | 0.8595 | 0.8559 | 100.0% | 36 |

## RAG Metrikleri (Generator: llama3.2)

| Kondisyon | BERTScore F1 | BERTScore Recall | Cevap Oranı | Ort. Cevap Uzunluğu |
|-----------|-------------|-----------------|-------------|---------------------|
| e1_raw_chunks | 0.8401 | 0.8682 | 100.0% | 126 |
| e2_text_mining_only | 0.8399 | 0.8675 | 100.0% | 125 |
| e3_raw_qa_gpt4 | 0.8501 | 0.8740 | 100.0% | 118 |
| e4_filtered_qa_gpt4 | 0.8474 | 0.8727 | 100.0% | 124 |
| e5_raw_qa_llama | 0.8414 | 0.8687 | 100.0% | 128 |
| e6_filtered_qa_llama | 0.8369 | 0.8654 | 100.0% | 131 |

## İstatistiksel Anlamlılık (Wilcoxon Signed-Rank)


### Generator: gemma3:270m

| Karşılaştırma | Ölçülen Şey | BERT F1 A | BERT F1 B | Δ | p-değeri | Anlamlı? |
|---------------|-------------|-----------|-----------|---|---------|----------|
| e1_raw_chunks vs e2_text_mining_only | Text mining (chunk domain) | 0.8568 | 0.8505 | -0.0063 | 0.1715 | ✗ |
| e3_raw_qa_gpt4 vs e4_filtered_qa_gpt4 | Text mining (QA domain) | 0.8699 | 0.8641 | -0.0058 | 0.5332 | ✗ |
| e1_raw_chunks vs e3_raw_qa_gpt4 | QA format (ham veri) | 0.8568 | 0.8699 | +0.0131 | 0.0000 | ✓ |
| e2_text_mining_only vs e4_filtered_qa_gpt4 | QA format (temiz veri) | 0.8505 | 0.8641 | +0.0136 | 0.0033 | ✓ |
| e3_raw_qa_gpt4 vs e5_raw_qa_llama | QA üretici kalitesi (ham) | 0.8699 | 0.8641 | -0.0058 | 0.3589 | ✗ |
| e4_filtered_qa_gpt4 vs e6_filtered_qa_llama | QA üretici kalitesi (temiz) | 0.8641 | 0.8595 | -0.0046 | 0.9286 | ✗ |
| e5_raw_qa_llama vs e6_filtered_qa_llama | Text mining (zayıf QA domain) | 0.8641 | 0.8595 | -0.0046 | 0.2731 | ✗ |

### Generator: llama3.2

| Karşılaştırma | Ölçülen Şey | BERT F1 A | BERT F1 B | Δ | p-değeri | Anlamlı? |
|---------------|-------------|-----------|-----------|---|---------|----------|
| e1_raw_chunks vs e2_text_mining_only | Text mining (chunk domain) | 0.8401 | 0.8399 | -0.0002 | 0.7574 | ✗ |
| e3_raw_qa_gpt4 vs e4_filtered_qa_gpt4 | Text mining (QA domain) | 0.8501 | 0.8474 | -0.0027 | 0.4900 | ✗ |
| e1_raw_chunks vs e3_raw_qa_gpt4 | QA format (ham veri) | 0.8401 | 0.8501 | +0.0100 | 0.7427 | ✗ |
| e2_text_mining_only vs e4_filtered_qa_gpt4 | QA format (temiz veri) | 0.8399 | 0.8474 | +0.0075 | 0.7101 | ✗ |
| e3_raw_qa_gpt4 vs e5_raw_qa_llama | QA üretici kalitesi (ham) | 0.8501 | 0.8414 | -0.0087 | 0.5877 | ✗ |
| e4_filtered_qa_gpt4 vs e6_filtered_qa_llama | QA üretici kalitesi (temiz) | 0.8474 | 0.8369 | -0.0105 | 0.2402 | ✗ |
| e5_raw_qa_llama vs e6_filtered_qa_llama | Text mining (zayıf QA domain) | 0.8414 | 0.8369 | -0.0045 | 0.4900 | ✗ |

## İnsan Değerlendirmesi

### Generator: gemma3:270m — En İyi Cevap

| Kondisyon | Kazanan | Oran | En Kötü | Oran |
|-----------|---------|------|---------|------|
| E1 — Ham baseline | 4 | %8 | 9 | %18 |
| E2 — Sadece text mining | 3 | %6 | 11 | %22 |
| **E3 — Ham + GPT-4.1 QA** | **18** | **%36** | 8 | %16 |
| E4 — Full pipeline (GPT-4.1) | 14 | %28 | 5 | %10 |
| E5 — Ham + llama3.2 QA | 5 | %10 | 7 | %14 |
| E6 — TM + llama3.2 QA | 6 | %12 | 10 | %20 |

### Generator: llama3.2 — En İyi Cevap

| Kondisyon | Kazanan | Oran | En Kötü | Oran |
|-----------|---------|------|---------|------|
| E1 — Ham baseline | 7 | %14 | 9 | %18 |
| E2 — Sadece text mining | 4 | %8 | 8 | %16 |
| **E3 — Ham + GPT-4.1 QA** | **15** | **%30** | 6 | %12 |
| E4 — Full pipeline (GPT-4.1) | 13 | %26 | 5 | %10 |
| E5 — Ham + llama3.2 QA | 7 | %14 | 5 | %10 |
| E6 — TM + llama3.2 QA | 4 | %8 | **17** | **%34** |

---

*Bu dosya otomatik olarak oluşturulmuştur. İnsan değerlendirme alanları manuel olarak doldurulmalıdır.*