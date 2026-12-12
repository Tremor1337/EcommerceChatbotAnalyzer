# sentiment_train.py  (binary: negative vs neutral)

import pandas as pd
import numpy as np
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification, get_scheduler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report
from tqdm import tqdm
import re

CSV_PATH = "data/full_customer_data.csv"  # change if needed
MODEL_DIR = "sentiment_model_binary"

# --------------------------
# 1) Load + remap labels
# --------------------------
df = pd.read_csv(CSV_PATH)
# Use the correct columns
df = df[["conversation", "customer_sentiment"]].dropna()
df.columns = ["text", "sentiment"]

# Simple cleaning to reduce noise
def clean_text(t):
    t = re.sub(r"(Agent|Customer):", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t)
    return t.strip()

df["text"] = df["text"].astype(str).apply(clean_text)

# Merge to binary
merge_map = {
    "negative": "negative",
    "frustrated": "negative",
    "neutral": "neutral",
    "positive": "neutral",
}
df["sentiment"] = df["sentiment"].str.strip().str.lower().map(merge_map)

# Keep only the two classes
df = df[df["sentiment"].isin(["negative", "neutral"])].reset_index(drop=True)

label_to_id = {"negative": 0, "neutral": 1}
id_to_label = {v: k for k, v in label_to_id.items()}
df["label"] = df["sentiment"].map(label_to_id)

print("Class counts after merge:\n", df["sentiment"].value_counts(), "\n")

# --------------------------
# 2) Split
# --------------------------
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# --------------------------
# 3) Dataset
# --------------------------
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.texts = texts.reset_index(drop=True)
        self.labels = labels.reset_index(drop=True)
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(
            str(self.texts[i]),
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(int(self.labels[i]), dtype=torch.long),
        }

# --------------------------
# 4) Tokenizer + loaders
# --------------------------
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
train_ds = SentimentDataset(train_texts, train_labels, tokenizer)
val_ds   = SentimentDataset(val_texts,   val_labels,   tokenizer)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=16)

# --------------------------
# 5) Model + loss + opt
# --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2).to(device)

# Class weights to fight imbalance
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=train_labels.values
)
class_weights = torch.tensor(class_weights, dtype=torch.float, device=device)
loss_fn = CrossEntropyLoss(weight=class_weights)

optimizer = AdamW(model.parameters(), lr=2e-5)
num_epochs = 500
num_training_steps = num_epochs * len(train_loader)
scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)

# --------------------------
# 6) Train + early stop
# --------------------------
best_val_loss = float("inf")
patience = 10
stale = 0

for epoch in range(1, num_epochs + 1):
    model.train()
    total_train_loss = 0.0
    for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}"):
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        loss = loss_fn(out.logits, batch["labels"])

        total_train_loss += loss.item()
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    avg_train = total_train_loss / max(1, len(train_loader))

    # ----- validation -----
    model.eval()
    total_val_loss = 0.0
    preds, gold = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            loss = loss_fn(out.logits, batch["labels"])
            total_val_loss += loss.item()

            preds.extend(torch.argmax(out.logits, dim=1).cpu().numpy())
            gold.extend(batch["labels"].cpu().numpy())

    avg_val = total_val_loss / max(1, len(val_loader))
    print(f"\nEpoch {epoch} — Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

    # Simple report
    from sklearn.metrics import classification_report
    print(classification_report(gold, preds, target_names=["negative","neutral"], zero_division=0))

    if avg_val < best_val_loss:
        best_val_loss = avg_val
        stale = 0
        torch.save(model.state_dict(), "best_binary_sentiment.pt")
    else:
        stale += 1
        if stale >= patience:
            print("Early stopping.")
            break

# --------------------------
# 7) Save model + tokenizer + label map
# --------------------------
model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)
with open(f"{MODEL_DIR}/label_mapping.json", "w") as f:
    json.dump(id_to_label, f)

print("\n✅ Done. Saved to:", MODEL_DIR)
