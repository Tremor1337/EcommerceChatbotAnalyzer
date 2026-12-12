# sentiment_eval.py
# Evaluate the binary sentiment model with metrics, plots (CM/ROC/PR), and CSV output.

import argparse
import os
import json
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
)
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
    parser.add_argument("--label_col", default="customer_sentiment")
    parser.add_argument("--model_dir", default="sentiment_model_binary")
    parser.add_argument("--outdir", default="reports/sentiment_eval")
    parser.add_argument("--test_frac", type=float, default=0.15)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # ----------------------------
    # 1) Load & filter to binary (neutral/negative)
    # ----------------------------
    df = pd.read_csv(args.data)
    df = df[[args.text_col, args.label_col]].dropna()
    # If your binary model was trained on 'neutral' vs 'negative', filter accordingly:
    df = df[df[args.label_col].isin(["neutral", "negative"])].reset_index(drop=True)
    df = df[df[args.text_col].astype(str).str.len() > 0]

    X_train, X_test, y_train, y_test = train_test_split(
        df[args.text_col], df[args.label_col],
        test_size=args.test_frac, random_state=args.seed,
        stratify=df[args.label_col]
    )
    test_df = pd.DataFrame({args.text_col: X_test, args.label_col: y_test}).reset_index(drop=True)

    # ----------------------------
    # 2) Load model/tokenizer + labels
    # ----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device).eval()

    # Load mapping if present
    mapping_path = os.path.join(args.model_dir, "label_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path, "r") as f:
            id2label = {int(k): v for k, v in json.load(f).items()}
    else:
        id2label = {int(k): v for k, v in model.config.id2label.items()}

    # Decide which index is "negative" (positive class for ROC/PR)
    inv = {v:k for k,v in id2label.items()}
    if "negative" not in inv:
        raise ValueError(f"'negative' not found in id2label: {id2label}")
    neg_idx = inv["negative"]

    # ----------------------------
    # 3) Predict
    # ----------------------------
    texts = test_df[args.text_col].astype(str).tolist()
    all_probs, all_preds = [], []
    with torch.no_grad():
        for chunk in tqdm(list(batched(texts, args.batch_size)), desc="Predict"):
            enc = tok(
                chunk, padding=True, truncation=True,
                max_length=args.max_len, return_tensors="pt"
            ).to(device)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = probs.argmax(1)
            all_probs.append(probs); all_preds.append(preds)

    all_probs = np.vstack(all_probs)
    all_preds = np.concatenate(all_preds)
    pred_labels = [id2label[int(i)] for i in all_preds]

    # y_true as ids
    label_order = [id2label[i] for i in range(len(id2label))]
    lab2id_local = {lab:i for i,lab in enumerate(label_order)}
    y_true_ids = test_df[args.label_col].map(lab2id_local).to_numpy()

    # ----------------------------
    # 4) Metrics & plots
    # ----------------------------
    report = classification_report(
        y_true_ids, all_preds,
        target_names=label_order, digits=3, zero_division=0
    )
    print(report)
    with open(os.path.join(args.outdir, "classification_report.txt"), "w") as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_true_ids, all_preds, labels=list(range(len(label_order))))
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_order, yticklabels=label_order)
    plt.title("Sentiment – Confusion Matrix")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "confusion_matrix.png"), dpi=200)
    plt.close()

    # ROC (treat 'negative' as positive class)
    y_true_bin = (test_df[args.label_col] == "negative").astype(int).to_numpy()
    neg_probs = all_probs[:, neg_idx]
    fpr, tpr, _ = roc_curve(y_true_bin, neg_probs)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1],[0,1],"--", color="gray")
    plt.title("Sentiment – ROC (positive class: negative)")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "roc_curve.png"), dpi=200)
    plt.close()

    # Precision-Recall
    prec, rec, _ = precision_recall_curve(y_true_bin, neg_probs)
    pr_auc = auc(rec, prec)
    plt.figure(figsize=(6,5))
    plt.plot(rec, prec, label=f"AUC = {pr_auc:.3f}")
    plt.title("Sentiment – Precision-Recall (positive class: negative)")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "pr_curve.png"), dpi=200)
    plt.close()

    # ----------------------------
    # 5) Predictions CSV
    # ----------------------------
    preds_csv = pd.DataFrame({
        "text": test_df[args.text_col],
        "true_label": test_df[args.label_col],
        "pred_label": pred_labels,
        "neg_prob": neg_probs,
        "pred_conf": [float(all_probs[i][all_preds[i]]) for i in range(len(all_preds))]
    })
    preds_csv.to_csv(os.path.join(args.outdir, "predictions.csv"), index=False, encoding="utf-8")
    print(f"Saved CSV → {os.path.join(args.outdir,'predictions.csv')}")

if __name__ == "__main__":
    main()
