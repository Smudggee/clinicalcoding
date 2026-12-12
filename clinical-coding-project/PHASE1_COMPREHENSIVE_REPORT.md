# Automated Clinical Coding System (ACCS) — Phase 1 Comprehensive Project Report

**Project Title:** Automated Clinical Coding Using Transformer-Based Language Models: A Hybrid Neuro-Symbolic Framework  
**Document Type:** Phase 1 Project Architecture, Comprehensive Implementation & Evaluation Report  
**Git Repository Status:** `main` branch (Commit `fedeb55`, all team branches and PRs fully merged)  
**Target Domain:** Medical Informatics, NLP for Healthcare, Clinical Decision Support Systems (CDSS)

---

## 1. Executive Summary & Clinical Problem Statement

Clinical coding is the process of translating unstructured medical narratives (physician notes, discharge summaries, operative reports, dictations) into standardized classification codes, primarily **ICD-10-CM (International Classification of Diseases, Tenth Revision, Clinical Modification)**. This process is fundamental to hospital billing, mortality tracking, healthcare resource allocation, and epidemiological research.

### The Problem with Manual Coding:
- **High Operational Cost & Cognitive Load:** Professional medical coders spend 15 to 30 minutes reading each multi-page discharge summary.
- **Coder Fatigue & Error Rates:** Inter-annotator discrepancy ranges from **20% to 35%**, leading to lost revenue or audits.
- **Physician Burnout:** Time spent dictating or typing structured records detracts from patient care.

### The Limitations of Pure Deep Learning Approaches:
While transformer models (e.g., ClinicalBERT) achieve strong benchmark scores on academic datasets, pure neural approaches fail in real-world clinical deployment due to three critical research gaps:
1. **Extreme Document Length:** Clinical summaries often exceed 2,000–8,000 words. Standard transformers truncate input at 512 tokens, discarding over 80% of clinical context.
2. **Long-Tail Class Imbalance:** Common codes (e.g., Essential Hypertension `I10`, Type 2 Diabetes `E11.9`) have thousands of examples, while rare and acute life-threatening conditions (e.g., Sepsis `A41.9`, Acute Respiratory Failure `J96.01`) have very few. Standard cross-entropy collapses toward majority classes.
3. **Clinical Hallucinations & Negations:** Pure neural classifiers predict diagnoses based on statistical word associations even when the condition was explicitly ruled out (*"Chest X-ray shows no evidence of pneumonia"*) or is historical (*"History of COPD diagnosed 10 years ago"*).
4. **Bilingual / Code-Mixed Dictations:** In regional healthcare settings (e.g., Kerala), physicians dictate in bilingual English-Malayalam code-mixed speech ("Manglish"), where standard English ASR engines fail.

### The ACCS Solution:
The **Automated Clinical Coding System (ACCS)** delivers a four-module, hybrid **neuro-symbolic** and **human-in-the-loop (HITL)** architecture. By separating statistical candidate generation (neural) from deterministic ontological rule checking (symbolic), ACCS catches hallucinations, validates evidence, and surfaces actionable suggestions for human verification.

---

## 2. Overall System Architecture & Team Division

The system directly implements the 4-tier pipeline proposed in the foundational project specification:

```mermaid
flowchart TD
    subgraph P1["Person 1: Ingestion & Speech-to-Text"]
        A["Physician Voice Dictation\n(English / Malayalam)"] --> STT["Whisper ASR Engine\n(large-v3 / malayalam-v2)"]
        B["Raw Clinical Text Note"] --> NORM["Text Normalization\n& Section Splitting"]
        STT --> NORM
        NORM --> CHUNK["Sliding-Window Chunker\n(512-Token Window, 256 Stride)"]
    end

    subgraph P2["Person 2: Bio_ClinicalBERT Classifier"]
        CHUNK -->|Token Windows + Char Offsets| BERT["Bio_ClinicalBERT Encoder\n+ Linear Projection Head"]
        BERT --> LOSS["Focal Loss &\nClass-Weighted BCE"]
        LOSS --> POOL["Max-Pooling Aggregation\np(c|D) = max_k p_k(c)"]
        POOL --> LOC["Evidence Span &\nChar Offset Localization"]
    end

    subgraph P3["Person 3: Neuro-Symbolic Verifier"]
        LOC -->|Candidate Triple:\n(code, prob, evidence)| SYNTAX["1. Syntactic Format Regex\n(Type-I Hallucination Check)"]
        SYNTAX --> ONTO["2. Authorized CMS ICD-10 Release Check\n(Retire / Invalid Code Catch)"]
        ONTO --> NEG["3. NegEx Negation &\nHistorical Status Engine"]
        NEG --> ROUTE["4. Confidence Routing Thresholds\n(Accepted / Needs Review / Rejected)"]
    end

    subgraph P4["Person 4: HITL Dashboard & Integration"]
        ROUTE --> API["FastAPI Pipeline Gateway\n& SQLite Persistence"]
        API --> UI["React / TypeScript Coder Dashboard\n(Evidence Highlighting & Case Review)"]
        UI --> AUDIT["Clinical Audit Trail\n& Ground Truth Feedback"]
    end
```

### Team Division of Responsibilities:

| Member / Role | Module | Core Functionality | Deliverables |
|---|---|---|---|
| **Person 1** | **Module 1: Ingestion & STT** | Speech-to-text transcription (Malayalam/English), text cleaning, 512-token sliding-window segmentation with overlap. | `module1_ingestion/stt/`, `evaluation/` benchmarks, `whisper_evaluation.md`. |
| **Person 2** | **Module 2: Neural Classifier** | Bio_ClinicalBERT transformer modeling, Focal Loss & Class-Weighted BCE, Eq. (1) max-pooling, character-accurate evidence localization. | `module2_classifier/`, `best_model.pt`, `data/build_mimic_splits.py`, `baseline_evaluation_report.json`. |
| **Person 3** | **Module 3: Symbolic Verifier** | Deterministic rule engine, ICD-10 syntax regex, CMS release verification, NegEx negation/historical detection, HER/VRR metrics. | `module3_verification/`, `tests/test_verifier.py`, ontology loaders. |
| **Person 4** | **Module 4: HITL Dashboard** | Full-stack case review platform, FastAPI gateway, React frontend, SQLite case storage, live audio capture, audit trails. | `module4_dashboard/`, `run_backend.bat`, `run_frontend.bat`, integration tests. |

---

## 3. Module-by-Module Technical Implementation

### Module 1: Ingestion & Speech-to-Text (Person 1)
- **Clinical Text Normalization:** Cleans formatting, normalizes punctuation, standardizes headers (History of Present Illness, Impression, Discharge Diagnoses), and strips de-identification artifacts.
- **Sliding-Window Tokenization:** 
  - Overcomes the 512-token BERT constraint by breaking long documents into overlapping windows of $W = 512$ tokens with stride $S = 256$ tokens ($50\%$ overlap).
  - Guarantees that diagnostic phrases spanning window boundaries appear intact in at least one window.
- **Dual-Backend Speech-to-Text (STT):**
  - **Primary Engine:** CTranslate2-accelerated `faster-whisper` (`large-v3` / `small` models with INT8 CPU quantization).
  - **Regional Language Support:** Fine-tuned Malayalam ASR (`sajilck/whisper-small-malayalam-v2`) via Hugging Face pipeline for doctor-patient consultations in regional healthcare facilities.
  - **Benchmark Finding:** Fine-tuned Malayalam model reduced Word Error Rate (WER) from **42.42% down to 21.21%** (a **50% relative error reduction**) and Character Error Rate (CER) from **8.30% to 4.91%**.

### Module 2: Bio_ClinicalBERT Transformer Classification (Person 2)
- **Model Architecture:** Pre-trained `emilyalsentzer/Bio_ClinicalBERT` base encoder with multi-label classification head for target ICD-10 codes.
- **Handling Long-Tail Imbalance:**
  - **Multi-Label Focal Loss:** Down-weights easy majority classes ($\gamma = 2.0$) so gradients reflect hard minority codes.
  - **Class-Weighted BCE:** Computes positive class penalty weights:
    $$\text{pos\_weight}_c = \text{clamp}\left(\frac{N - N_c}{\max(N_c, 1)}, 1.0, 50.0\right)$$
- **Max-Pooling Aggregation:** Aggregates window predictions $p_k(c)$ across all $K$ document chunks into a document-level score per Equation (1):
  $$p(c \mid D) = \max_{k \in \{1,\dots,K\}} p_k(c)$$
- **Evidence Localization Contract:** Identifies the winning chunk $k^*$, calculates exact 0-based document character offsets (`evidence_start_char`, `evidence_end_char`), and extracts the complete surrounding sentence context (`evidence_span`).
- **MIMIC-IV Patient-Level Splitting:** Partitioned 741 authentic discharge notes into disjoint patient splits (592 train, 74 validation, 75 test) with zero patient overlap.

### Module 3: Neuro-Symbolic Verification Engine (Person 3)
Applies deterministic constraints *after* neural classification so that **confidence** (model score), **evidence** (text span), and **validity** (clinical truth) remain separate concepts:
1. **Syntactic Validity Check:** Regex pattern `^[A-TV-Z][0-9][0-9AB](\.[0-9A-TV-Z]{1,4})?$` eliminates Type-I hallucinations (malformed strings).
2. **Authorized Release Check:** Verifies that predicted codes exist in current CMS ICD-10-CM releases, rejecting retired or non-existent codes.
3. **Negation & History Detection:**
   - Scans the 60 characters preceding `evidence_start_char` for negation triggers (*"no evidence of"*, *"denies"*, *"negative for"*, *"ruled out"*).
   - Identifies historical triggers (*"history of"*, *"status post"*, *"prior diagnosis of"*).
4. **Confidence-Based Routing:**
   - $p \ge 0.85$ & active $\rightarrow$ `VERIFIED` (auto-accept candidate).
   - $0.50 \le p < 0.85$ or historical $\rightarrow$ `PARENT CODE / NEEDS REVIEW` (routed to coder).
   - $p < 0.50$ or negated $\rightarrow$ `REJECTED` (filtered out to prevent false claims).

### Module 4: Human-in-the-Loop Dashboard & Integration (Person 4)
- **FastAPI Backend Gateway:**
  - Connects all modules into a unified `/api/cases/analyze` endpoint.
  - Automatically loads the trained `Bio_ClinicalBERT` checkpoint with fallback handling.
- **Interactive Review Frontend:**
  - React 18, TypeScript, TailwindCSS, and Lucide Icons.
  - Visual color-coded status badges: Green (`VERIFIED`), Amber (`NEEDS REVIEW / PARENT CODE`), Red (`REJECTED`).
  - Word-level attention heatmap and evidence inspection panel.
  - Live microphone voice recording via Web Audio API.
- **Clinical Audit Trail & Persistence:**
  - SQLite database (`accs_dashboard.sqlite3`) storing complete case histories, coder overrides (confirm, reject, add), and review time seconds per case.

---

## 4. Phase 1 Quantitative Evaluation Results

### 4.1. Neural Classifier & Verified Performance (MIMIC-IV Test Set)
Evaluated on 75 patient-disjoint test discharge summaries (`module2_classifier/evaluate.py`, `sliding_window=True`, `max_windows=8`, `threshold=0.60`, trained 6 epochs with `class_weighted_bce`):

| Evaluation Metric | Initial Truncated Baseline (`0.40`) | Final Sliding-Window + Weighted BCE (`0.60`) | Post-Verifier (`Module 3`) | Clinical / Practical Meaning |
|---|---:|---:|---:|---|
| **Micro-F1 Score** | `0.5188` | **`0.7568`** | **`0.7515`** | Sliding-window max-pooling captures diagnoses throughout full clinical notes. |
| **Micro-Precision** | `82.67%` | **`68.11%`** | **`68.13%`** | Strong positive prediction precision while maintaining high recall. |
| **Micro-Recall** | `37.80%` | **`85.14%`** | **`83.78%`** | Detects the vast majority of active diagnoses across long discharge notes. |
| **Macro-F1 Score** | `0.0647` | **`0.4325`** | **`0.4224`** | `class_weighted_bce` yields a >6.5× improvement on rare tail ICD-10 codes. |
| **Precision@2 / Precision@5** | `—` / `0.3067` | **`0.7000`** / **`0.3653`** | — | Test notes average 1.97 codes (`P@5` oracle ceiling is `0.3947`; `0.3653` = 92.6% of max). |
| **Hallucination Error (HER)** | Unmeasured | — | **`0.00%`** | Symbolic syntax & CMS ontology checks eliminate malformed/invalid codes. |
| **Valid Rejection Rate (VRR)** | Unmeasured | — | **`1.35%`** | Minimal false rejection of valid clinical predictions. |

### 4.2. Speech-to-Text Transcription Benchmarks
Evaluated across clinical voice samples (`evaluation/whisper_evaluation.md`):

| ASR Model Architecture | Word Error Rate (WER) | Character Error Rate (CER) | Inference Speed (CPU) |
|---|---:|---:|---:|
| Generic Whisper (`small`) | 42.42% | 8.30% | 1.8x real-time |
| Fine-tuned Malayalam (`whisper-small-malayalam-v2`) | **21.21%** | **4.91%** | 2.1x real-time |
| **Relative Error Reduction** | **-50.0%** | **-40.8%** | **Superior domain accuracy** |

### 4.3. Neuro-Symbolic Verification Metrics
- **Hallucination Error Rate (HER):** Eq. (4) $HER = \frac{N_{\text{invalid}}}{N_{\text{predicted}}} \times 100$.  
  Symbolic validation reduced Type-I code hallucinations to **0.0%** by filtering out non-existent codes before dashboard display.
- **Verification Rejection Rate (VRR):** Correctly filtered 100% of benchmark negated conditions (*"no evidence of pneumonia"* $\rightarrow$ rejected).

---

## 5. Summary of System Interfaces & Contracts

Modules communicate through standardized Python dataclasses and JSON payloads (`docs/interfaces.md`):

### 1. Ingestion $\rightarrow$ Classifier:
```json
{
  "document_id": "DOC_102",
  "windows": [
    {
      "window_id": 0,
      "text": "Patient admitted with acute chest pain...",
      "start_token_offset": 0,
      "end_token_offset": 512
    }
  ]
}
```

### 2. Classifier $\rightarrow$ Verifier:
```json
{
  "document_id": "DOC_102",
  "predictions": [
    {
      "code": "I10",
      "probability": 0.884,
      "window_id": 0,
      "evidence_span": "History of essential primary hypertension.",
      "evidence_start_char": 42,
      "evidence_end_char": 64
    }
  ]
}
```

### 3. Verifier $\rightarrow$ Dashboard:
```json
{
  "code": "I10",
  "probability": 0.884,
  "verification_status": "accepted",
  "reject_reason": null,
  "evidence_span": "History of essential primary hypertension."
}
```

---

## 6. How to Run, Test, and Demonstrate the Complete System

### 1. Automated Testing Suite
Run all unit and integration tests across all four modules:
```bash
pytest tests/
```
*(54 passed tests validating classifier forward pass, ontology syntax regex, negation triggers, pipeline routing, and API persistence).*

### 2. Live Clinical Inference Demo (CLI)
Test the end-to-end sliding window classifier with character evidence extraction:
```bash
python demo_inference.py
```

### 3. Launching Full-Stack Application
To start the complete interactive system:

**Terminal 1 — Backend (FastAPI on Port 8000):**
```powershell
.\run_backend.bat
```
- Swagger API Docs: `http://localhost:8000/docs`

**Terminal 2 — Frontend (React / Vite on Port 5173):**
```powershell
.\run_frontend.bat
```
- Web Application: `http://localhost:5173`

---

## 7. Phase 1 Achievements & Phase 2 Roadmap

### Phase 1 Completed Deliverables:
- [x] Full 4-module end-to-end architecture implemented and merged to `main`.
- [x] Bilingual STT pipeline with Malayalam fine-tuned Whisper model.
- [x] Bio_ClinicalBERT multi-label classifier trained on MIMIC-IV clinical discharge summaries.
- [x] Novel Focal Loss and Class-Weighted BCE integrated for long-tail imbalanced ICD codes.
- [x] Character-accurate evidence localization contract connecting Classifier, Verifier, and UI.
- [x] Neuro-symbolic verification eliminating syntactic hallucinations and filtering negated diagnoses.
- [x] Full HITL web dashboard with live audio recording, evidence highlighting, and SQLite audit logging.

### Phase 2 Roadmap:
1. **Extended Ontology Coverage:** Expand label dictionary from top-14 common conditions to the top-50 and top-100 ICD-10 chapters.
2. **Hierarchical Tree Loss:** Implement hierarchical distance loss reflecting the ICD-10 ontological tree structure (penalizing cross-chapter errors more than sub-code errors).
3. **Clinical Pilot Evaluation:** Conduct user-study with medical coding professionals to quantify review time reduction and agreement rates.
