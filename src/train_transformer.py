import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from src.config import (
    ARTIFACTS_DIR,
    LABEL_COLS,
    N_SPLITS,
    RANDOM_SEED,
    TEST_CLEAN_PATH,
    TRAIN_FOLDS_PATH,
)
from src.preprocessing import clean_text

os.environ["TOKENIZERS_PARALLELISM"] = "false"

TRANSFORMER_DIR = ARTIFACTS_DIR / "transformer"
MODEL_NAME = "roberta-base"
MAX_LEN = 256
TRAIN_BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1


def seed_everything(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ToxicTransformerDataset(Dataset):
    def __init__(self, texts: list[str], tokenizer, labels: np.ndarray | None = None):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=MAX_LEN,
            padding=False,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict:
        item = {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


def make_collate_fn(tokenizer):
    """Pads token sequences dynamically per batch and stacks multi-label tensors cleanly."""

    def collate_fn(features: list[dict]) -> dict[str, torch.Tensor]:
        labels = None
        if "labels" in features[0]:
            labels = torch.stack([f["labels"] for f in features])

        batch_inputs = [
            {"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]}
            for f in features
        ]
        batch = tokenizer.pad(batch_inputs, padding=True, return_tensors="pt")
        if labels is not None:
            batch["labels"] = labels
        return batch

    return collate_fn


def compute_mean_roc_auc(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, dict[str, float]]:
    per_label = {
        label: float(roc_auc_score(y_true[:, idx], y_pred[:, idx]))
        for idx, label in enumerate(LABEL_COLS)
    }
    return float(np.mean(list(per_label.values()))), per_label


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool) -> np.ndarray:
    model.eval()
    preds = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.sigmoid(outputs.logits)
        preds.append(probs.float().cpu().numpy())
    return np.vstack(preds)


def train_single_fold(
    fold: int,
    train_df: pd.DataFrame,
    test_loader: DataLoader,
    tokenizer,
    collate_fn,
    device: torch.device,
    use_amp: bool,
) -> None:
    t0 = time.perf_counter()
    trn_df = train_df[train_df["fold"] != fold].reset_index(drop=True)
    val_df = train_df[train_df["fold"] == fold].reset_index(drop=True)

    trn_texts = trn_df["comment_text"].fillna("").map(clean_text).tolist()
    val_texts = val_df["comment_text"].fillna("").map(clean_text).tolist()
    y_trn = trn_df[LABEL_COLS].values.astype(np.float32)
    y_val = val_df[LABEL_COLS].values.astype(np.float32)

    trn_loader = DataLoader(
        ToxicTransformerDataset(trn_texts, tokenizer, y_trn),
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(
        ToxicTransformerDataset(val_texts, tokenizer),
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=use_amp,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_COLS),
        problem_type="multi_label_classification",
    ).to(device)

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": WEIGHT_DECAY,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]

    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=LEARNING_RATE)
    total_steps = len(trn_loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_auc = 0.0
    best_val_probs = None
    fold_ckpt_dir = TRANSFORMER_DIR / f"checkpoint_fold{fold}"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        samples_seen = 0
        for step, batch in enumerate(trn_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item() * len(input_ids)
            samples_seen += len(input_ids)
            if step % 1000 == 0 or step == len(trn_loader):
                print(
                    f"Fold {fold} | Epoch {epoch}/{EPOCHS} | "
                    f"Step {step}/{len(trn_loader)} | Loss: {running_loss / samples_seen:.4f}"
                )

        val_probs = predict_loader(model, val_loader, device, use_amp)
        val_auc, _ = compute_mean_roc_auc(y_val, val_probs)
        print(f"--> Fold {fold} | Epoch {epoch}/{EPOCHS} | Val Mean ROC AUC: {val_auc:.5f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_val_probs = val_probs
            model.save_pretrained(fold_ckpt_dir)
            tokenizer.save_pretrained(fold_ckpt_dir)

    np.save(TRANSFORMER_DIR / f"oof_fold{fold}.npy", best_val_probs)

    best_model = AutoModelForSequenceClassification.from_pretrained(fold_ckpt_dir).to(device)
    fold_test_probs = predict_loader(best_model, test_loader, device, use_amp)
    np.save(TRANSFORMER_DIR / f"test_fold{fold}.npy", fold_test_probs)

    print(f"[SAVED] Fold {fold} Best Val ROC AUC: {best_val_auc:.5f} ({time.perf_counter() - t0:.1f}s)\n")


def aggregate_and_report(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    oof_files = [TRANSFORMER_DIR / f"oof_fold{f}.npy" for f in range(N_SPLITS)]
    if not all(p.exists() for p in oof_files):
        completed = [f for f in range(N_SPLITS) if (TRANSFORMER_DIR / f"oof_fold{f}.npy").exists()]
        print(f"[INFO] Completed folds so far: {completed}. Run remaining folds to compute full 5-fold OOF.")
        return

    oof_preds = np.zeros((len(train_df), len(LABEL_COLS)), dtype=np.float32)
    test_preds = np.zeros((len(test_df), len(LABEL_COLS)), dtype=np.float32)

    for fold in range(N_SPLITS):
        val_idx = train_df["fold"].values == fold
        oof_preds[val_idx] = np.load(TRANSFORMER_DIR / f"oof_fold{fold}.npy")
        test_preds += np.load(TRANSFORMER_DIR / f"test_fold{fold}.npy") / N_SPLITS

    y_train = train_df[LABEL_COLS].values
    y_test = test_df[LABEL_COLS].values

    oof_mean_auc, oof_per_label = compute_mean_roc_auc(y_train, oof_preds)
    test_mean_auc, test_per_label = compute_mean_roc_auc(y_test, test_preds)

    print("=== Phase 5 Transformer Out-of-Fold (OOF) & Test ROC AUC Summary ===")
    summary_df = pd.DataFrame({
        "OOF_ROC_AUC": pd.Series(oof_per_label).round(5),
        "Test_ROC_AUC": pd.Series(test_per_label).round(5),
    })
    print(summary_df.to_string())
    print(f"\n>>> Phase 5 OOF Mean Column-wise ROC AUC:  {oof_mean_auc:.5f} (vs Phase 3: 0.98631)")
    print(f">>> Phase 5 Test Mean Column-wise ROC AUC: {test_mean_auc:.5f} (vs Phase 3: 0.98063)")

    np.save(TRANSFORMER_DIR / "oof_preds.npy", oof_preds)
    np.save(TRANSFORMER_DIR / "test_preds.npy", test_preds)
    print(f"\n[OK] Full 5-fold Transformer OOF & Test predictions saved to {TRANSFORMER_DIR}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune RoBERTa-base on Jigsaw Multi-Label Toxicity")
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=list(range(N_SPLITS)),
        help="List of folds to train (e.g., --folds 0 1 2). Defaults to all 5 folds.",
    )
    args = parser.parse_args()

    seed_everything(RANDOM_SEED)
    TRANSFORMER_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Running Phase 5 Transformer ({MODEL_NAME}) on device: {device} | Folds: {args.folds}")

    train_df = pd.read_csv(TRAIN_FOLDS_PATH)
    test_df = pd.read_csv(TEST_CLEAN_PATH)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collate_fn = make_collate_fn(tokenizer)

    test_texts = test_df["comment_text"].fillna("").map(clean_text).tolist()
    test_loader = DataLoader(
        ToxicTransformerDataset(test_texts, tokenizer),
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=use_amp,
    )

    for fold in args.folds:
        train_single_fold(fold, train_df, test_loader, tokenizer, collate_fn, device, use_amp)

    aggregate_and_report(train_df, test_df)


if __name__ == "__main__":
    main()