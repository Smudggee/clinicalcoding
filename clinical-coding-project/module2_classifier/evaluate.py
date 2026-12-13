"""
Evaluation script for Person 2 (Transformer Model).
Computes Micro-F1, Macro-F1, Precision, Recall, Precision@K, and optional
Module 3 Neuro-Symbolic Verification metrics (HER, VRR, post-verifier F1)
using either single-window or full-note sliding-window max-pooling Eq. (1).
"""
import os
import sys
import re
import json
import argparse
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

# Ensure project root is in sys.path for direct script execution
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from .model import BioClinicalBERTClassifier
    from .dataset import ClinicalDataset
    from .train import forward_document_logits
    from .inference import ICD_EVIDENCE_MAP
except (ImportError, ValueError):
    from module2_classifier.model import BioClinicalBERTClassifier
    from module2_classifier.dataset import ClinicalDataset
    from module2_classifier.train import forward_document_logits
    from module2_classifier.inference import ICD_EVIDENCE_MAP

from evaluation.metrics import (
    micro_macro_f1,
    precision_at_k,
    hallucination_error_rate,
    valid_code_rejection_rate,
)
from module3_verification.icd_ontology import ICDOntology
from module3_verification.verifier import NeuroSymbolicVerifier


def _localize_evidence_in_text(code_str: str, raw_text: str):
    """Finds an exact substring slice in raw_text for NeuroSymbolicVerifier."""
    for term in ICD_EVIDENCE_MAP.get(code_str, [code_str.lower()]):
        m = re.search(rf"\b{re.escape(term)}\b", raw_text, re.IGNORECASE)
        if m:
            return raw_text[m.start():m.end()], m.start()

    snippet_match = re.search(r"\S(?:.{0,78}\S)?", raw_text)
    if snippet_match:
        return raw_text[snippet_match.start():snippet_match.end()], snippet_match.start()
    return raw_text[:min(len(raw_text), 30)], 0


def run_evaluation(
    checkpoint_path: str,
    test_data_path: str,
    threshold: float = 0.40,
    output_report_path: Optional[str] = None,
    sliding_window: bool = True,
    max_windows: int = 8,
    batch_size: int = 4,
    with_verifier: bool = True,
) -> Dict[str, float]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading checkpoint from: {checkpoint_path}")
    model, label_map = BioClinicalBERTClassifier.load_checkpoint(checkpoint_path, device=device)
    model_name = getattr(model, "model_name", "emilyalsentzer/Bio_ClinicalBERT")

    try:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    test_dataset = ClinicalDataset(
        data_source=test_data_path,
        tokenizer=tokenizer,
        label_map=label_map,
        sliding_window=sliding_window,
        max_windows=max_windows,
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for batch in test_loader:
            labels = batch["labels"].to(device)
            logits = forward_document_logits(model, batch, device)
            probs = torch.sigmoid(logits)

            preds = (probs >= threshold).long().cpu().numpy()
            targets = labels.long().cpu().numpy()

            all_preds.append(preds)
            all_targets.append(targets)
            all_probs.append(probs.cpu().numpy())

    y_pred = np.vstack(all_preds)
    y_true = np.vstack(all_targets)
    y_prob = np.vstack(all_probs)

    # 1. Micro and Macro metrics (Neural Classifier)
    metrics = micro_macro_f1(y_true, y_pred)

    # 2. Precision@5 and Precision@2
    id_to_label = {v: k for k, v in label_map.items()}
    p_at_5_scores = []
    p_at_2_scores = []
    for i in range(len(y_true)):
        ranked_indices = np.argsort(y_prob[i])[::-1]
        ranked_codes_5 = [id_to_label[idx] for idx in ranked_indices[:5]]
        ranked_codes_2 = [id_to_label[idx] for idx in ranked_indices[:2]]
        gold_indices = np.where(y_true[i] == 1.0)[0]
        gold_codes = {id_to_label[idx] for idx in gold_indices}
        p_at_5_scores.append(precision_at_k(ranked_codes_5, gold_codes, k=5))
        p_at_2_scores.append(precision_at_k(ranked_codes_2, gold_codes, k=2))

    metrics["precision_at_5"] = float(np.mean(p_at_5_scores)) if p_at_5_scores else 0.0
    metrics["precision_at_2"] = float(np.mean(p_at_2_scores)) if p_at_2_scores else 0.0
    metrics["test_samples"] = len(test_dataset)
    metrics["num_labels"] = len(label_map)
    metrics["decision_threshold"] = threshold
    metrics["sliding_window"] = sliding_window
    metrics["max_windows"] = max_windows if sliding_window else 1

    # 3. Module 3 Neuro-Symbolic Verification metrics (HER, VRR, post-verification F1)
    if with_verifier:
        ontology = ICDOntology(authoritative=True)
        verifier = NeuroSymbolicVerifier(
            ontology=ontology,
            review_threshold=threshold,
            auto_accept_threshold=max(threshold, 0.45),
        )
        y_pred_verified = np.zeros_like(y_pred)
        n_post_predicted = 0
        n_post_invalid = 0
        n_valid_reference = int(y_true.sum())
        n_valid_rejected = 0

        for doc_idx, record in enumerate(test_dataset.records):
            raw_text = record["text"]
            for c_idx in range(len(label_map)):
                if y_pred[doc_idx, c_idx] != 1:
                    continue
                code_str = id_to_label[c_idx]
                prob = float(y_prob[doc_idx, c_idx])
                span, start_char = _localize_evidence_in_text(code_str, raw_text)
                v_res = verifier.verify(
                    code=code_str,
                    probability=prob,
                    evidence_span=span,
                    full_document_text=raw_text,
                    evidence_start_char=start_char,
                )
                is_gold = y_true[doc_idx, c_idx] == 1
                if v_res.verification_status in ("accepted", "needs_review"):
                    y_pred_verified[doc_idx, c_idx] = 1
                    n_post_predicted += 1
                    if not (ontology.is_syntactically_valid(code_str) and ontology.is_in_current_release(code_str)):
                        n_post_invalid += 1
                elif is_gold:
                    n_valid_rejected += 1

        verified_f1 = micro_macro_f1(y_true, y_pred_verified)
        metrics["verified_f1_micro"] = verified_f1["f1_micro"]
        metrics["verified_f1_macro"] = verified_f1["f1_macro"]
        metrics["verified_precision_micro"] = verified_f1["precision_micro"]
        metrics["verified_recall_micro"] = verified_f1["recall_micro"]
        metrics["hallucination_error_rate"] = hallucination_error_rate(n_post_invalid, n_post_predicted)
        metrics["valid_code_rejection_rate"] = valid_code_rejection_rate(n_valid_rejected, n_valid_reference)

    # Print summary report
    print("\n" + "=" * 55)
    print("      EVALUATION REPORT (PERSON 2 + MODULE 3)      ")
    print("=" * 55)
    print(f"Test Samples:         {metrics['test_samples']}")
    print(f"Target Labels:        {metrics['num_labels']} ICD-10 codes")
    print(f"Sliding Window:       {sliding_window} (max_windows={metrics['max_windows']})")
    print(f"Decision Threshold:   {metrics['decision_threshold']}")
    print("-" * 55)
    print(f"Micro-F1 (Neural):    {metrics['f1_micro']:.4f}")
    print(f"Micro-Precision:      {metrics['precision_micro']:.4f}")
    print(f"Micro-Recall:         {metrics['recall_micro']:.4f}")
    print(f"Macro-F1 (Neural):    {metrics['f1_macro']:.4f}")
    print(f"Precision@5:          {metrics['precision_at_5']:.4f}")
    print(f"Precision@2:          {metrics['precision_at_2']:.4f}")
    if with_verifier:
        print("-" * 55)
        print(f"Micro-F1 (Verified):  {metrics['verified_f1_micro']:.4f}")
        print(f"Macro-F1 (Verified):  {metrics['verified_f1_macro']:.4f}")
        print(f"HER (Hallucination):  {metrics['hallucination_error_rate']:.2f}%")
        print(f"VRR (Valid Rejected): {metrics['valid_code_rejection_rate']:.2f}%")
    print("=" * 55)

    # Save to report file
    report_file = output_report_path or os.path.join(
        os.path.dirname(checkpoint_path), "baseline_evaluation_report.json"
    )
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Report saved to: {report_file}\n")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate BioClinicalBERT Classifier")
    parser.add_argument("--checkpoint", type=str, default="module2_classifier/checkpoints/best_model.pt", help="Path to best_model.pt")
    parser.add_argument("--test_data", type=str, default="data/test.csv", help="Path to test CSV/JSON")
    parser.add_argument("--threshold", type=float, default=0.40, help="Confidence threshold")
    parser.add_argument("--max_windows", type=int, default=8, help="Max sliding windows per note")
    parser.add_argument("--batch_size", type=int, default=4, help="Evaluation batch size")
    parser.add_argument("--no_sliding_window", action="store_true", help="Disable sliding-window max-pooling")
    parser.add_argument("--no_verifier", action="store_true", help="Skip Module 3 verification metrics")
    parser.add_argument("--output_report", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    run_evaluation(
        checkpoint_path=args.checkpoint,
        test_data_path=args.test_data,
        threshold=args.threshold,
        output_report_path=args.output_report,
        sliding_window=not args.no_sliding_window,
        max_windows=args.max_windows,
        batch_size=args.batch_size,
        with_verifier=not args.no_verifier,
    )


if __name__ == "__main__":
    main()
