"""
PyTorch Dataset for clinical documents + multi-hot ICD-10 label vectors.
Supports loading from CSV, JSON, or in-memory lists, encoding ICD codes using
label_map.json, and generating single-window or sliding-window PyTorch tensors
for DataLoader.
"""
import os
import json
from typing import List, Dict, Union, Optional
import pandas as pd
import torch
from torch.utils.data import Dataset


class ClinicalDataset(Dataset):
    """
    Multi-label clinical text dataset.
    Loads clinical notes and produces tokenized tensors with multi-hot label targets.
    When sliding_window=True, chunks long documents into overlapping windows
    (up to max_windows) so long discharge summaries are not truncated at 512 tokens.
    """
    def __init__(
        self,
        data_source: Union[str, pd.DataFrame, List[Dict]],
        tokenizer,
        label_map: Union[str, Dict[str, int]],
        max_length: int = 512,
        sliding_window: bool = False,
        stride: int = 256,
        max_windows: int = 8,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.sliding_window = sliding_window
        self.stride = stride
        self.max_windows = max_windows

        # Load label map
        if isinstance(label_map, str):
            with open(label_map, "r", encoding="utf-8") as f:
                self.label_map: Dict[str, int] = json.load(f)
        else:
            self.label_map = label_map
        self.num_labels = len(self.label_map)
        self.id_to_label = {v: k for k, v in self.label_map.items()}

        # Load examples
        self.records: List[Dict] = []
        if isinstance(data_source, str):
            if data_source.endswith(".csv"):
                df = pd.read_csv(data_source)
                self.records = self._parse_dataframe(df)
            elif data_source.endswith(".json") or data_source.endswith(".jsonl"):
                with open(data_source, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.records = data if isinstance(data, list) else [data]
            else:
                raise ValueError(f"Unsupported file format: {data_source}")
        elif isinstance(data_source, pd.DataFrame):
            self.records = self._parse_dataframe(data_source)
        elif isinstance(data_source, list):
            self.records = data_source
        else:
            raise TypeError(f"Unsupported data_source type: {type(data_source)}")

    def _parse_dataframe(self, df: pd.DataFrame) -> List[Dict]:
        records = []
        for _, row in df.iterrows():
            text = str(row.get("text", ""))
            doc_id = str(row.get("document_id", f"doc_{len(records)}"))
            raw_codes = row.get("codes", "")
            if isinstance(raw_codes, str):
                # Supports semicolon, comma, or json array
                if raw_codes.startswith("[") and raw_codes.endswith("]"):
                    try:
                        codes = json.loads(raw_codes)
                    except Exception:
                        codes = [c.strip() for c in raw_codes.strip("[]").replace("'", "").split(",") if c.strip()]
                elif ";" in raw_codes:
                    codes = [c.strip() for c in raw_codes.split(";") if c.strip()]
                elif "," in raw_codes:
                    codes = [c.strip() for c in raw_codes.split(",") if c.strip()]
                else:
                    codes = [raw_codes.strip()] if raw_codes.strip() else []
            elif isinstance(raw_codes, (list, tuple)):
                codes = [str(c).strip() for c in raw_codes]
            else:
                codes = []

            records.append({
                "document_id": doc_id,
                "text": text,
                "codes": codes
            })
        return records

    def __len__(self) -> int:
        return len(self.records)

    def _encode_sliding_windows(self, text: str) -> Dict[str, torch.Tensor]:
        """Tokenizes text without truncation and splits into overlapping windows."""
        cls_id = getattr(self.tokenizer, "cls_token_id", 101)
        sep_id = getattr(self.tokenizer, "sep_token_id", 102)
        pad_id = getattr(self.tokenizer, "pad_token_id", 0)
        if cls_id is None:
            cls_id = 101
        if sep_id is None:
            sep_id = 102
        if pad_id is None:
            pad_id = 0

        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        content_len = max(1, self.max_length - 2)
        effective_stride = min(self.stride, content_len)

        win_ids = torch.full((self.max_windows, self.max_length), pad_id, dtype=torch.long)
        win_attn = torch.zeros((self.max_windows, self.max_length), dtype=torch.long)
        win_mask = torch.zeros(self.max_windows, dtype=torch.bool)

        if not token_ids:
            win_ids[0, 0] = cls_id
            win_ids[0, 1] = sep_id
            win_attn[0, :2] = 1
            win_mask[0] = True
            return {
                "input_ids": win_ids,
                "attention_mask": win_attn,
                "window_mask": win_mask,
            }

        w_idx = 0
        start = 0
        n = len(token_ids)
        while start < n and w_idx < self.max_windows:
            end = min(start + content_len, n)
            chunk = [cls_id] + token_ids[start:end] + [sep_id]
            seq_len = len(chunk)
            win_ids[w_idx, :seq_len] = torch.tensor(chunk, dtype=torch.long)
            win_attn[w_idx, :seq_len] = 1
            win_mask[w_idx] = True
            w_idx += 1
            if end == n:
                break
            start += effective_stride

        return {
            "input_ids": win_ids,
            "attention_mask": win_attn,
            "window_mask": win_mask,
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.records[idx]
        text = item["text"]
        codes = item.get("codes", [])

        # Multi-hot vector
        labels = torch.zeros(self.num_labels, dtype=torch.float32)
        for code in codes:
            if code in self.label_map:
                labels[self.label_map[code]] = 1.0

        if self.sliding_window:
            encoded = self._encode_sliding_windows(text)
            return {
                "document_id": item.get("document_id", f"doc_{idx}"),
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "window_mask": encoded["window_mask"],
                "labels": labels,
            }

        # Standard single-window tokenization
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "document_id": item.get("document_id", f"doc_{idx}"),
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": labels
        }

    def get_pos_weights(self, max_weight: float = 50.0) -> torch.Tensor:
        """
        Computes positive class weights pos_weight[c] = (N - pos) / max(pos, 1)
        for class_weighted_bce / BCEWithLogitsLoss to mitigate class imbalance.
        """
        pos_counts = torch.zeros(self.num_labels, dtype=torch.float32)
        total = len(self.records)
        for r in self.records:
            for code in r.get("codes", []):
                if code in self.label_map:
                    pos_counts[self.label_map[code]] += 1.0
        pos_weights = (total - pos_counts) / torch.clamp(pos_counts, min=1.0)
        return torch.clamp(pos_weights, min=1.0, max=max_weight)


# Backwards compatibility alias
ClinicalWindowDataset = ClinicalDataset
