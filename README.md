# Quantifying OCR Error Propagation in LLM-Based Historical Information Extraction from Scanned Bengali Prose

**Pre-Test Code Freeze Tag:** `v1.0-frozen-pre-test` (`seed = 42`) | **Gold Standard Release:** `Gold v1.1` (38 Verbatim Core Prose Pages)  
**Primary Unified Monograph Report (Single PDF):** [`docs/Bengali_Historical_OCR_IE_Unified_Report_v1_1.pdf`](docs/Bengali_Historical_OCR_IE_Unified_Report_v1_1.pdf)

---

## 1. Overview

This repository implements an end-to-end, reproducible experimental benchmark measuring how Optical Character Recognition (OCR) noise propagates into Large Language Model (LLM) structured knowledge graph extraction (Entities, Directed Relations, and Multi-Slot Historical Event Frames) on 300-DPI scanned Bengali prose from the 2026 NCTB Class 9–10 *Bangladesh and Global Studies* (*বাংলাদেশ ও বিশ্বপরিচয়*) textbook.

Out of 44 rendered pages across Chapters 1, 2, 8, and 9, **6 end-of-chapter exercise/MCQ pages** (`p012`, `p013`, `p025`, `p106`, `p115`, `p116`) are excluded prior to modeling, leaving **38 verbatim core prose pages** partitioned strictly at chapter boundaries:
- **Development Set (`11` pages, `ch01`: `p001`–`p011`):** Used for OCR baseline selection (`C2`) and controlled pipeline ablations (`A1` Post-OCR Correction, `A2` Chunking Strategy, `A3` Prompting, Consistency & Open-Weight LLM comparison).
- **Held-Out Test Set (`27` pages, `ch02`: `p014`–`p024`, `ch08`: `p098`–`p105`, `ch09`: `p107`–`p114`):** Transcribed word-for-word directly from the 300-DPI PNG page scans (**Gold Standard v1.1**), evaluated once under the frozen `v1.0` extraction configuration (`Arm A: No Correction`, `S1 <= 2,500 chars`, `Gemini` at `T = 0.0`, Phase 5b deterministic post-processing).

---

## 2. Key Repository Deliverables & Directory Map

| Path | Description |
| :--- | :--- |
| [`docs/Bengali_Historical_OCR_IE_Unified_Report_v1_1.pdf`](docs/Bengali_Historical_OCR_IE_Unified_Report_v1_1.pdf) | **Single Unified 10-Page Academic Monograph PDF** integrating formal annotation guidelines, per-annotator IAA, disagreement analysis, anti-leakage proof, 10-page random audit framework, full 7-system Test OCR (`C2`), Error Propagation (`C3`), Dev Ablations (`A1–A3`), limitations, and APA/ACL references. |
| [`docs/ANNOTATION_GUIDELINES.md`](docs/ANNOTATION_GUIDELINES.md) | Operational definitions, domain/range constraints, and Bengali textbook examples for all **6 Entity categories**, **10 Directed Relation predicates**, **Event Frames**, and **4 linguistic edge cases** (ambiguity, nested spans, agglutinated Bangla suffixes, and event evidence spans). |
| [`docs/DISAGREEMENT_AND_PROVENANCE_REPORT.md`](docs/DISAGREEMENT_AND_PROVENANCE_REPORT.md) | Independent pre-adjudication counts for `Annotator 1` and `Annotator 2`, Adjudication Rules `A1–A4`, concrete Bengali disagreement examples, and programmatic anti-leakage verification (modeled on *Ali, Rabby et al., EMNLP 2023 Industry Track*). |
| [`data/gold_standard/`](data/gold_standard/) | `114` verified JSON files (`dev/`, `test/`, `annotator_1/`, `annotator_2/`, `annotator_1_test/`, `annotator_2_test/`) — **1,590 / 1,590** character-offset slices verified (`gold_text[char_start:char_end] == name`, `0` mismatches) + blind Label Studio tasks (`predictions: []`). |
| [`independent_audit/`](independent_audit/) | Stratified 10-page random reviewer audit worksheet ([`random_sample_10pages_audit.csv`](independent_audit/random_sample_10pages_audit.csv), `seed=42`, `26.3%` of corpus, `186` items) and automated scorer ([`score_independent_audit.py`](independent_audit/score_independent_audit.py)). |
| [`gold_v1_1_path_b/outputs/ocr/`](gold_v1_1_path_b/outputs/ocr/) | All **`189` genuine image-only Held-Out Test OCR JSON outputs** (`27 pages × 7 engines`: `gemini_raw`, `surya`, `marker_ocr`, `easyocr`, `tesseract_preproc`, `tesseract_raw`, `qwen_vl`), each with a unique cryptographic SHA-256 content fingerprint. |
| [`gold_v1_1_path_b/outputs/extractions/`](gold_v1_1_path_b/outputs/extractions/) | Frozen `v1.0` end-to-end LLM extractions (`T = 0.0`) and post-processed knowledge graphs on the 27 Held-Out Test pages across `gemini_raw` (Strong OCR) and `tesseract_raw` (Weaker OCR). |
| [`outputs/results/test/`](outputs/results/test/) & [`outputs/results/dev/`](outputs/results/dev/) | Machine-readable CSV/JSON statistical tables (`c2_ocr_test_v1_1.json`, `c3_error_propagation_test_v1_1.json`, `iaa_per_annotator_38pages.json`, and Dev `C2`/`C3`/`A1`–`A3` tables). |
| [`notebooks/test_colab_gpu_ocr_runner.ipynb`](notebooks/test_colab_gpu_ocr_runner.ipynb) | OOM-safe isolated-subprocess Google Colab Tesla T4 GPU runner for `easyocr`, `surya`, `marker_ocr`, and 4-bit `qwen_vl` (`zero` gold files bundled). |

---

## 3. Headline Empirical Findings (Gold Standard v1.1)

### 3.1 Independent Per-Annotator Agreement (`38` Verbatim Core Prose Pages)
- **Independent Counts (`Annotator 1 / Annotator 2 / Final Gold`):** `530 / 530 / 530` Entities (`192` Dev + `338` Test), `119 / 119 / 119` Directed Relations (`28` Dev + `91` Test), `38 / 38 / 38` Multi-Slot Event Frames (`11` Dev + `27` Test).
- **Symmetric Full-Corpus IAA:** Entity Exact-Span $F_1 = \mathbf{0.9002}$, Entity Relaxed-Span $F_1 = \mathbf{0.9484}$, Relation-Tuple $F_1 = \mathbf{0.9430}$, Event Atomic / Descriptive Slot $F_1 = \mathbf{1.0000 / 0.9737}$, and **Cohen's $\kappa = \mathbf{0.9552}$** across `520` aligned span pairs (`64` pre-adjudication discrepancies resolved deterministically via Rules `A1–A4`).

### 3.2 Core RQ1 (`C2`): Real Image-Only OCR on the 27 Held-Out Test Pages (95% Bootstrap CIs)

| Rank | OCR System | Execution Hardware | Mean CER (95% CI) | Median CER | Mean WER (95% CI) | Norm Target Acc (95% CI) | Composite | Role |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `gemini_raw` | Cloud Vision API | **4.30%** [1.44, 8.58] | **0.93%** | **9.38%** [5.22, 15.03] | 94.06% [89.99, 97.13] | **0.9002** | **Strong OCR** |
| 2 | `surya` | Colab T4 GPU | 7.86% [4.86, 11.00] | 4.53% | 23.22% [20.76, 25.82] | **94.22%** [91.50, 96.76] | 0.8681 | Ablation |
| 3 | `marker_ocr` | Colab T4 GPU | 5.91% [3.73, 8.25] | 3.80% | 11.90% [9.05, 15.05] | 92.03% [88.16, 95.59] | 0.8659 | Ablation |
| 4 | `easyocr` | Colab T4 GPU | 8.49% [5.98, 11.03] | 4.55% | 30.65% [28.31, 32.89] | 89.99% [87.25, 92.91] | 0.8235 | Ablation |
| 5 | `tesseract_preproc` | Local CPU + OpenCV | 12.46% [9.79, 15.35] | 11.11% | 30.13% [27.50, 32.68] | 86.31% [82.08, 90.11] | 0.7556 | Ablation |
| 6 | `tesseract_raw` | Local CPU | 12.99% [10.21, 16.23] | 11.51% | 30.33% [27.77, 32.86] | 84.37% [79.44, 89.32] | 0.7340 | **Weaker OCR** |
| 7 | `qwen_vl` | Colab T4 GPU (4-bit) | 35.40% [30.78, 39.70] | 36.32% | 43.71% [39.52, 47.94] | 57.70% [50.18, 65.10] | 0.3727 | Ablation |

### 3.3 Core RQ2 (`C3`): End-to-End Error Propagation & Three-Part Attribution (`27` Test Pages)
- **Strong OCR (`gemini_raw`):** Tier 1 $F_1 = \mathbf{0.3989}$ `[0.3355, 0.4629]`, Tier 2 $F_1 = \mathbf{0.4550}$ `[0.3801, 0.5259]`, Unsupported Evidence Rate = **`1.55%`** (`Total Cost = 0.6011 = 0.0561 Surface + 0.5450 Structural`).
- **Weaker OCR (`tesseract_raw`):** Tier 1 $F_1 = \mathbf{0.3522}$ `[0.3014, 0.4037]`, Tier 2 $F_1 = \mathbf{0.4259}$ `[0.3623, 0.4894]`, Unsupported Evidence Rate = **`20.09%`** (**`13.0x` surge in ungrounded extractions**; `Total Cost = 0.6478 = 0.0737 Surface + 0.5741 Structural`).
- **Pooled CER Bins ($N = 54$ `page–OCR-condition pairs` = $27 \times 2$):** Low (`<2%`): `18` pairs (`59.67%` drop); Moderate (`2–5%`): `10` pairs (`57.09%` drop); High (`>5%`): `26` pairs (`66.43%` drop).
- **Predictors & Paired Significance:** **Average Page CER** ($r = 0.2035$) is the stronger linear predictor of Tier 1 $F_1$ drop by magnitude ($|0.2035| > |-0.1747|$ for Target Entity Accuracy), and **McNemar's continuity-corrected paired test** confirms a statistically significant difference between Strong and Weaker OCR ($\chi^2 = 5.4382, p = \mathbf{0.0197} < 0.05$, discordant gold items $b = 56, c = 33$).

---

## 4. Reproducing Verification & Unified Report Compilation

```powershell
# 1. Verify all 7 distinct OCR fingerprints, recompute C2/C3 metrics, and compile the single unified XeLaTeX PDF
.\.venv\Scripts\python.exe gold_v1_1_path_b\scripts\import_colab_and_finalize_v1_1.py

# 2. Score a completed 10-page independent reviewer audit worksheet CSV
.\.venv\Scripts\python.exe independent_audit\score_independent_audit.py independent_audit\random_sample_10pages_audit.csv
```
