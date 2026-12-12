# intent_eval.py
# Evaluate the issue_category (intent) model with metrics, plots, and CSV output.

import argparse
import os
import json
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import AutoTokenizer, AutoModelForSequenceClassification


def batched(iterable, batch_size):
    for i in range(0, len(iterable), batch_size):
        yield iterable[i : i + batch_size]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/full_customer_data.csv")
    parser.add_argument("--text_col", default="conversation")
    parser.add_argument("--label_col", default="issue_category")
    parser.add_argument("--model_dir", default="intent_issue_category_model")
    parser.add_argument("--outdir", default="reports/intent_eval")
    parser.add_argument("--test_frac", type=float, default=0.15)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--topk", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # ----------------------------
    # 1) Load data
    # ----------------------------
    df = pd.read_csv(args.data)
    df = df[[args.text_col, args.label_col]].dropna()
    df = df[df[args.text_col].astype(str).str.len() > 0].reset_index(drop=True)

    # Hold-out test split
    X_train, X_test, y_train, y_test = train_test_split(
        df[args.text_col],
        df[args.label_col],
        test_size=args.test_frac,
        random_state=args.seed,
        stratify=df[args.label_col]
    )
    test_df = pd.DataFrame({args.text_col: X_test, args.label_col: y_test}).reset_index(drop=True)

    # ----------------------------
    # 2) Load model/tokenizer + labels
    # ----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device).eval()

    # Prefer your saved mapping; fall back to config
    id2label_path = os.path.join(args.model_dir, "label_mapping.json")
    if os.path.exists(id2label_path):
        with open(id2label_path, "r", encoding="utf-8") as f:
            id2label = {int(k): v for k, v in json.load(f).items()}
    else:
        # model.config.id2label can have str keys in some saves; normalize to int-keyed dict
        id2label = {int(k): v for k, v in getattr(model.config, "id2label", {}).items()}

    # Build consistent label <-> id for the ground truth set
    labels_in_data = sorted(
        pd.concat([y_train, y_test], ignore_index=True)
          .astype("category")
          .cat.categories
          .tolist()
    )
    label2id_local = {lab: i for i, lab in enumerate(labels_in_data)}
    y_true_ids = y_test.map(label2id_local).to_numpy()

    # ----------------------------
    # 3) Predict (batched)
    # ----------------------------
    texts = test_df[args.text_col].astype(str).tolist()
    all_probs = []
    all_preds = []

    with torch.no_grad():
        for chunk in tqdm(list(batched(texts, args.batch_size)), desc="Predict"):
            enc = tok(
                chunk,
                padding=True,
                truncation=True,
                max_length=args.max_len,
                return_tensors="pt"
            ).to(device)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = probs.argmax(1)
            all_probs.append(probs)
            all_preds.append(preds)

    all_probs = np.vstack(all_probs)
    all_preds = np.concatenate(all_preds)

    # ----------------------------
    # 4) Metrics
    # ----------------------------
    # Map model indices -> label strings
    if len(id2label) == all_probs.shape[1]:
        model_id2label_list = [id2label[i] for i in range(len(id2label))]
    else:
        # fallback to a numeric range if mapping is missing/misaligned
        model_id2label_list = [id2label.get(i, str(i)) for i in range(all_probs.shape[1])]

    pred_labels = [model_id2label_list[i] for i in all_preds]

    # Align to the same label order used in y_true_ids (labels_in_data)
    pred_ids_local = np.array([label2id_local.get(lbl, -1) for lbl in pred_labels])

    # Remove any unknown predictions (shouldn't happen if trained properly)
    valid_mask = pred_ids_local >= 0
    y_true_ids_valid = y_true_ids[valid_mask]
    pred_ids_valid = pred_ids_local[valid_mask]

    report = classification_report(
        y_true_ids_valid,
        pred_ids_valid,
        target_names=labels_in_data,
        digits=3,
        zero_division=0
    )
    print(report)
    with open(os.path.join(args.outdir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_true_ids_valid, pred_ids_valid, labels=list(range(len(labels_in_data))))
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, annot=False, cmap="Blues",
        xticklabels=labels_in_data, yticklabels=labels_in_data
    )
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.title("Intent – Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "confusion_matrix.png"), dpi=200)
    plt.close()

    # Top-k accuracy
    topk = args.topk
    topk_idx = np.argsort(-all_probs, axis=1)[:, :topk]
    topk_local_ids = np.vectorize(lambda i: label2id_local.get(model_id2label_list[i], -1))(topk_idx)
    topk_hits = [y_true_ids[i] in topk_local_ids[i] for i in range(len(y_true_ids))]
    topk_acc = float(np.mean(topk_hits))
    with open(os.path.join(args.outdir, "topk.txt"), "w", encoding="utf-8") as f:
        f.write(f"top-{topk} accuracy: {topk_acc:.3f}\n")
    print(f"Top-{topk} accuracy:", round(topk_acc, 3))

    # ----------------------------
    # 5) Predictions CSV
    # ----------------------------
    topk_labels = []
    topk_probs = []
    for i in range(len(all_probs)):
        idxs = np.argsort(-all_probs[i])[:topk]
        labs = [model_id2label_list[j] for j in idxs]
        prbs = [float(all_probs[i][j]) for j in idxs]
        topk_labels.append("|".join(labs))
        topk_probs.append("|".join([f"{p:.4f}" for p in prbs]))

    preds_csv = pd.DataFrame({
        "text": test_df[args.text_col],
        "true_label": test_df[args.label_col],
        "pred_label": [model_id2label_list[i] for i in all_preds],
        "pred_conf": [float(all_probs[i][all_preds[i]]) for i in range(len(all_preds))],
        "topk_labels": topk_labels,
        "topk_probs": topk_probs
    })
    preds_csv.to_csv(os.path.join(args.outdir, "predictions.csv"), index=False, encoding="utf-8")
    print(f"Saved CSV → {os.path.join(args.outdir,'predictions.csv')}")


if __name__ == "__main__":
    main()
