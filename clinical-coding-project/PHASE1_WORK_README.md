# Automated Clinical Coding System (ACCS) — Phase 1 Project Report & Implementation Guide

**Project Title:** Automated Clinical Coding Using Transformer-Based Language Models: A Hybrid Neuro-Symbolic Framework  
**Project Role:** Person 2 — Bio_ClinicalBERT Transformer Classification & Evidence Localization  
**Team Architecture:** 4-Module End-to-End Hybrid System (Ingestion, Classifier, Verifier, HITL Dashboard)  
**Repository Branch:** `main` (Merged PR #1, PR #2, PR #5, PR #6, PR #7, PR #8)

---

## 1. Executive Summary & Objective

The **Automated Clinical Coding System (ACCS)** is an artificial intelligence-assisted decision-support platform designed to automate and accelerate medical diagnosis coding (ICD-10-CM) from unstructured clinical text and physician dictations.

Clinical discharge summaries pose fundamental challenges for autonomous AI systems:
1. **Extreme Document Length:** Notes frequently exceed 2,000–8,000 words, far exceeding transformer context limits (512 tokens).
2. **Long-Tail Class Imbalance:** Common conditions (hypertension, diabetes) dominate datasets, whereas rare but critical diagnoses have minimal support.
3. **Clinical Hallucinations & Negations:** Pure neural models predict codes regardless of whether the condition was explicitly ruled out (*"no evidence of pneumonia"*) or historical (*"past history of COPD"*).

ACCS addresses these challenges through a **hybrid neuro-symbolic framework**:
- **Neural Component:** Bio_ClinicalBERT encoder fine-tuned with sliding-window chunking, max-pooling aggregation, and class-imbalance loss formulations.
- **Symbolic Component:** Rule-based verification engine enforcing syntactic schema checks, authorized ICD-10 ontology membership, and NegEx-style negation/historical trigger filtering.
- **Human-in-the-Loop (HITL):** Real-time web dashboard enabling medical coders to inspect localized evidence spans, override predictions, and maintain a verifiable clinical audit trail.

---

## 2. System Architecture & Module Division

The project adheres directly to the 4-module architecture:

```mermaid
flowchart LR
    A["Physician Note / Audio"] --> M1["Module 1: Ingestion & STT"]
    M1 -->|512-Token Windows with Offsets| M2["Module 2: Bio_ClinicalBERT Classifier"]
    M2 -->|ICD-10, Probabilities, Evidence Spans| M3["Module 3: Neuro-Symbolic Verifier"]
    M3 -->|Verified / Rejected / Parent Code| M4["Module 4: HITL Dashboard"]
    M4 -->|Confirmed Codes & Human Overrides| E["Evaluation & Audit Storage"]
```

### Module Breakdown & Ownership:

| Module | Core Responsibility | Key Files | Technologies |
|---|---|---|---|
| **Module 1: Ingestion & STT** *(Person 1)* | Clinical text normalization, 512-token chunking (stride 256), Whisper speech-to-text, Malayalam audio transcription | `module1_ingestion/` | HuggingFace Tokenizers, faster-whisper, PyAV |
| **Module 2: Neural Classifier** *(Person 2 — Your Work)* | Multi-label ICD-10 classification, Focal Loss, Class-Weighted BCE, Max-pooling aggregation (Eq. 1), character-accurate evidence localization | `module2_classifier/` | PyTorch, EmilyAlsentzer/Bio_ClinicalBERT, Pandas |
| **Module 3: Symbolic Verifier** *(Person 3)* | Syntactic code regex validation, ICD-10 CMS release checks, NegEx-style negation detector, historical condition router | `module3_verification/` | Python Regex, Rule Engine, ICD Ontology |
| **Module 4: HITL Dashboard & Integration** *(Person 4)* | Full-stack case review platform, FastAPI backend, React/Vite dashboard, SQLite persistence, live microphone recording | `module4_dashboard/` | FastAPI, React, TypeScript, TailwindCSS, SQLite3 |

---

## 3. Detailed Work: Person 2 (Classifier & Modeling)

As **Person 2**, the core deliverables focused on transforming windowed clinical text into calibrated ICD-10 predictions and localizing exact evidentiary character spans.

### 3.1. Model Architecture
- **Base Encoder:** `emilyalsentzer/Bio_ClinicalBERT` (768-dimensional contextual embeddings pre-trained on MIMIC-III clinical notes).
- **Classification Head:** Linear projection layer ($768 \rightarrow 14$ target ICD classes) wrapped in a multi-label sigmoid layer ($\sigma$).
- **Checkpoint Persistence:** Serialized state dicts containing model parameters, label dictionary mapping, and training hyperparameters (`best_model.pt`).

### 3.2. Long-Tail Rare-Code Loss Formulations
To prevent common conditions from overwhelming rare diagnoses, two non-standard loss objectives were implemented in `losses.py`:
1. **Multi-Label Focal Loss:**
   $$\mathcal{L}_{\text{focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
   Down-weights well-classified common examples ($\gamma = 2.0$), forcing gradient updates to focus on difficult tail codes.
2. **Class-Weighted BCE:**
   $$\text{pos\_weight}_c = \text{clamp}\left(\frac{N - N_c}{\max(N_c, 1)}, 1.0, 50.0\right)$$
   Computes positive class penalty weights directly from the training split label frequencies.

### 3.3. Document-Level Max-Pooling Aggregation
Clinical discharge notes are segmented into overlapping 512-token windows $w_1, w_2, \dots, w_K$ with a stride of 256 tokens. The document-level probability for code $c$ is computed per Equation (1):
$$p(c \mid D) = \max_{k \in \{1,\dots,K\}} p_k(c)$$
The winning window index $k^* = \arg\max_k p_k(c)$ is tracked to localize where the model identified the diagnosis.

### 3.4. Character-Accurate Evidence Localization Contract
To satisfy the integration contract with Person 3's Verifier and Person 4's Dashboard:
- `evidence_start_char` & `evidence_end_char`: Exactly index the start and end character positions of the diagnosis term in the original raw document string.
- `evidence_span`: Extracts the complete sentence context surrounding the diagnosis.
- **Negation Integration:** Pointing directly to the term enables Module 3's `classify_evidence()` to scan the preceding 60 characters to catch phrases such as `"no evidence of"`, `"denies"`, and `"history of"`.

### 3.5. MIMIC-IV Patient-Level Splitting
- Implemented `data/build_mimic_splits.py` using `evaluation.split_dataset.split_records` over 741 discharge summaries.
- Enforced zero patient overlap across splits:
  - **Train:** 592 clinical notes
  - **Validation:** 74 clinical notes
  - **Test:** 75 clinical notes
- Complied with PhysioNet Data Use Agreements (DUA) by keeping authentic MIMIC clinical text local in `data/mimic/` (gitignored), while maintaining lightweight synthetic samples in `data/` for CI unit testing.

---

## 4. Evaluation & Baseline Results

Model performance was evaluated on the disjoint 75-note test partition using `module2_classifier/evaluate.py` (`sliding_window=True`, `max_windows=8`, `threshold=0.60`, trained 6 epochs with `class_weighted_bce`):

| Metric | Value (Neural / Verified) | Significance |
|---|---|---|
| **Micro-F1 Score** | **`0.7568`** / **`0.7515`** | Strong multi-label transformer performance across full sliding-window notes |
| **Macro-F1 Score** | **`0.4325`** / **`0.4224`** | `class_weighted_bce` resolves rare-code collapse (up from `0.0647`) |
| **Micro-Precision** | **`68.11%`** / **`68.13%`** | Balanced precision across 14 ICD-10 categories |
| **Micro-Recall** | **`85.14%`** / **`83.78%`** | High sensitivity across full-length clinical summaries |
| **Precision@2 / Precision@5** | **`0.7000`** / **`0.3653`** | Top-ranked codes match ground truth (`92.6%` of the `0.3947` P@5 cap for 1.97 codes/note) |
| **Hallucination Error (HER)** | **`0.00%`** *(VRR: `1.35%`)* | Zero invalid/syntactically malformed codes after Module 3 verification |
| **Test Set Size** | `75` notes | Zero patient overlap with training and validation splits |

---

## 5. End-to-End System Integration

### Pipeline Dataflow (`module4_dashboard/backend/app/pipeline_service.py`):
1. **Input:** Physician enters clinical note or records audio dictation.
2. **Ingestion (Module 1):** Text is normalized, structured, and divided into 512-token overlapping windows.
3. **Inference (Module 2):** `ClinicalInferenceEngine` executes sliding-window forward passes on GPU/CPU, aggregates scores via max-pooling, and outputs `Prediction` objects.
4. **Verification (Module 3):** `NeuroSymbolicVerifier` executes fast-fail checks:
   - Validates code syntax against ICD-10 pattern `^[A-TV-Z][0-9][0-9AB](\.[0-9A-TV-Z]{1,4})?$`.
   - Checks presence in authorized CMS release.
   - Evaluates preceding text window for negation or historical context.
   - Sets status: `VERIFIED` (high confidence active), `PARENT CODE` (historical), or `UNVERIFIED / REJECTED` (negated or low confidence).
5. **Human Review (Module 4):** Medical coder confirms or overrides predictions, with all actions saved to `accs_dashboard.sqlite3`.

---

## 6. How to Run and Test the Project

### Prerequisites
- Python 3.10+
- Node.js 18+ (for frontend)
- PyTorch & Transformers

### 1. Run Unit and Integration Tests
From `clinical-coding-project/`:
```bash
# Run complete test suite (54+ passing tests)
pytest tests/
```

### 2. Run Module 2 Live Clinical Inference Demo
```bash
python demo_inference.py
```

### 3. Launch Full-Stack Application
**Terminal 1 — Backend (FastAPI):**
```powershell
.\run_backend.bat
# API docs available at: http://localhost:8000/docs
```

**Terminal 2 — Frontend (React / Vite):**
```powershell
.\run_frontend.bat
# Web interface available at: http://localhost:5173
```

---

## 7. Deliverables & Artifacts Summary

1. **Source Code:** Clean, modular repository on `main` branch with all 4 modules integrated.
2. **Model Weights:** `best_model.pt` (~413 MB Bio_ClinicalBERT checkpoint saved in `module2_classifier/checkpoints/` and shared via cloud drive).
3. **Dataset Validation:** Patient-level disjoint splits (`train.csv`, `val.csv`, `test.csv`) with zero patient leakage.
4. **Automated Verification:** 54 passing automated test cases across classifier, ontology, verifier, and API endpoints.
