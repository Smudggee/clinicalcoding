"""
Training and validation pipeline for the BioClinicalBERT multi-label classifier.
Implements BCEWithLogitsLoss / class_weighted_bce / FocalLoss, single-window or
sliding-window max-pooling training per Eq. (1), validation metrics computation,
and checkpoint saving.
"""
import os
import sys
import json
import argparse
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

# Ensure project root is in sys.path for direct script execution
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from .model import BioClinicalBERTClassifier
    from .dataset import ClinicalDataset
    from .losses import FocalLoss, class_weighted_bce
except (ImportError, ValueError):
    from module2_classifier.model import BioClinicalBERTClassifier
    from module2_classifier.dataset import ClinicalDataset
    from module2_classifier.losses import FocalLoss, class_weighted_bce

from evaluation.metrics import micro_macro_f1


def get_default_tokenizer(model_name: str = "emilyalsentzer/Bio_ClinicalBERT"):
    try:
        try:
            return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        except Exception:
            return AutoTokenizer.from_pretrained(model_name)
    except Exception:
        # Fallback to standard bert-base-uncased if offline or model name is specialized
        return AutoTokenizer.from_pretrained("bert-base-uncased")


def forward_document_logits(model: nn.Module, batch: Dict[str, torch.Tensor], device: str) -> torch.Tensor:
    """
    Computes document-level logits of shape (batch_size, num_labels).
    Supports both 2D single-window tensors (B, L) and 3D sliding-window tensors
    (B, K, L) using Eq. (1) max-pooling over active windows.
    """
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    if input_ids.dim() == 2:
        return model(input_ids, attention_mask=attention_mask)

    window_mask = batch["window_mask"].to(device)
    active_ids = input_ids[window_mask]
    active_mask = attention_mask[window_mask]
    active_logits = model(active_ids, attention_mask=active_mask)

    counts = window_mask.sum(dim=1).tolist()
    doc_logits = []
    offset = 0
    for c in counts:
        doc_slice = active_logits[offset:offset + c]
        doc_logits.append(doc_slice.max(dim=0).values)
        offset += c
    return torch.stack(doc_logits, dim=0)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: str,
    grad_accum_steps: int = 1,
) -> float:
    """Runs one training epoch and returns mean loss."""
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    num_batches = len(dataloader)
    for step, batch in enumerate(dataloader):
        labels = batch["labels"].to(device)
        logits = forward_document_logits(model, batch, device)
        loss = loss_fn(logits, labels)
        scaled_loss = loss / max(grad_accum_steps, 1)
        scaled_loss.backward()

        total_loss += loss.item()

        if (step + 1) % max(grad_accum_steps, 1) == 0 or (step + 1) == num_batches:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: str,
    threshold: float = 0.5
) -> Tuple[float, Dict[str, float]]:
    """Evaluates the model on validation/test data and returns loss and metrics."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for batch in dataloader:
        labels = batch["labels"].to(device)
        logits = forward_document_logits(model, batch, device)
        loss = loss_fn(logits, labels)
        total_loss += loss.item()

        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).long().cpu().numpy()
        targets = labels.long().cpu().numpy()

        all_preds.append(preds)
        all_targets.append(targets)

    mean_loss = total_loss / max(len(dataloader), 1)
    if all_preds:
        import numpy as np
        y_pred = np.vstack(all_preds)
        y_true = np.vstack(all_targets)
        metrics = micro_macro_f1(y_true, y_pred)
    else:
        metrics = {"f1_micro": 0.0, "f1_macro": 0.0, "precision_micro": 0.0, "recall_micro": 0.0}

    return mean_loss, metrics


def main():
    parser = argparse.ArgumentParser(description="Train BioClinicalBERT Multi-Label Classifier")
    parser.add_argument("--train_data", type=str, default="data/train.csv", help="Path to training CSV/JSON")
    parser.add_argument("--val_data", type=str, default="data/val.csv", help="Path to validation CSV/JSON")
    parser.add_argument("--label_map", type=str, default="data/label_map.json", help="Path to label_map.json")
    parser.add_argument("--save_dir", type=str, default="module2_classifier/checkpoints", help="Output directory")
    parser.add_argument("--model_name", type=str, default="emilyalsentzer/Bio_ClinicalBERT")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--sliding_window", action="store_true", help="Train with sliding-window max-pooling over full notes")
    parser.add_argument("--max_windows", type=int, default=8, help="Maximum windows per note when --sliding_window is enabled")
    parser.add_argument("--eval_threshold", type=float, default=0.5, help="Validation decision threshold")
    parser.add_argument("--use_focal_loss", action="store_true", help="Use Focal Loss instead of BCE")
    parser.add_argument("--use_weighted_bce", action="store_true", help="Use class_weighted_bce with pos_weight from training data")
    parser.add_argument("--loss_type", type=str, default=None, choices=["bce", "focal", "weighted_bce"],
                        help="Loss function: 'bce', 'focal', or 'weighted_bce'")
    parser.add_argument("--save_metric", type=str, default="f1_micro", choices=["f1_micro", "f1_macro", "combined"],
                        help="Validation metric used to select best checkpoint")
    parser.add_argument("--device", type=str, default=None, help="cpu or cuda")
    args = parser.parse_args()

    # Determine device
    if args.device:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load label map
    with open(args.label_map, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    num_labels = len(label_map)
    print(f"Loaded label map with {num_labels} ICD-10 codes.")

    # Initialize Tokenizer and Datasets
    tokenizer = get_default_tokenizer(args.model_name)
    train_dataset = ClinicalDataset(
        args.train_data,
        tokenizer=tokenizer,
        label_map=label_map,
        max_length=args.max_length,
        sliding_window=args.sliding_window,
        max_windows=args.max_windows,
    )
    val_dataset = ClinicalDataset(
        args.val_data,
        tokenizer=tokenizer,
        label_map=label_map,
        max_length=args.max_length,
        sliding_window=args.sliding_window,
        max_windows=args.max_windows,
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    print(
        f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)} "
        f"| Sliding window: {args.sliding_window} (max_windows={args.max_windows})"
    )

    # Initialize Model, Optimizer, Loss Function
    model = BioClinicalBERTClassifier(num_labels=num_labels, model_name=args.model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # Loss function selection
    if args.loss_type == "focal" or args.use_focal_loss:
        loss_fn = FocalLoss()
        loss_name = "FocalLoss"
    elif args.loss_type == "weighted_bce" or args.use_weighted_bce:
        pos_weight = train_dataset.get_pos_weights().to(device)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        loss_name = "class_weighted_bce"
        print(f"Using class_weighted_bce with pos_weight: [{pos_weight.min():.2f}, {pos_weight.max():.2f}]")
    else:
        loss_fn = torch.nn.BCEWithLogitsLoss()
        loss_name = "BCEWithLogitsLoss"

    print(f"Loss function: {loss_name}")

    best_score = -1.0
    os.makedirs(args.save_dir, exist_ok=True)
    best_checkpoint_path = os.path.join(args.save_dir, "best_model.pt")

    print("\n--- Starting Training ---")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device,
            grad_accum_steps=args.grad_accum,
        )
        val_loss, val_metrics = evaluate_dataset(
            model,
            val_loader,
            loss_fn,
            device,
            threshold=args.eval_threshold,
        )

        f1_micro = val_metrics.get("f1_micro", 0.0)
        f1_macro = val_metrics.get("f1_macro", 0.0)
        print(
            f"Epoch {epoch}/{args.epochs} | Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_loss:.4f} | Val Micro-F1: {f1_micro:.4f} | Val Macro-F1: {f1_macro:.4f}"
        )

        if args.save_metric == "f1_macro":
            score = f1_macro
        elif args.save_metric == "combined":
            score = 0.5 * (f1_micro + f1_macro)
        else:
            score = f1_micro

        # Save checkpoint on improvement
        if score >= best_score:
            best_score = score
            config_dict = {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "lr": args.lr,
                "model_name": args.model_name,
                "num_labels": num_labels,
                "loss_type": loss_name,
                "sliding_window": args.sliding_window,
                "max_windows": args.max_windows,
                "eval_threshold": args.eval_threshold,
                "best_val_f1_micro": f1_micro,
                "best_val_f1_macro": f1_macro,
                "best_val_loss": val_loss,
            }
            model.save_checkpoint(best_checkpoint_path, label_map=label_map, config=config_dict)

            # Also save training config
            config_path = os.path.join(args.save_dir, "training_config.json")
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config_dict, f, indent=2)

    print(f"\nTraining completed! Best checkpoint saved to: {best_checkpoint_path}")


if __name__ == "__main__":
    main()
