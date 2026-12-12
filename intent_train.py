# intent_train_issue_category.py
# Train a single intent classifier using `issue_category` as labels

import os, re, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, accuracy_score, classification_report

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_scheduler
from tqdm import tqdm

# ============
# Config
# ============
CSV_PATH   = "data/full_customer_data.csv"       # <-- change if needed
TEXT_COL   = "conversation"
LABEL_COL  = "issue_category"
OUT_DIR    = "intent_issue_category_model"

BASE_MODEL = "distilbert-base-uncased"            # or "bert-base-uncased"
MAX_LEN    = 256
BATCH_SIZE = 16
LR         = 2e-5
EPOCHS     = 500
PATIENCE   = 10                                   # early stop if macro-F1 doesn't improve

# Collapse ultra-rare classes to "Other" (set 0 to disable)
RARE_MIN   = 5

# ============
# Helpers
# ============
def clean_text(t: str) -> str:
    t = re.sub(r"(Agent|Customer)\s*:", "", str(t), flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t)
    return t.strip()

class TxtDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self): return len(self.labels)

    def __getitem__(self, i):
        enc = self.tok(
            str(self.texts[i]),
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(int(self.labels[i]), dtype=torch.long)
        return item

# ============
# 1) Load & prep
# ============
df = pd.read_csv(CSV_PATH)
if TEXT_COL not in df.columns or LABEL_COL not in df.columns:
    raise ValueError(f"Missing columns. Found: {df.columns.tolist()}")

df = df[[TEXT_COL, LABEL_COL]].dropna().copy()
df[TEXT_COL] = df[TEXT_COL].astype(str).apply(clean_text)

# Collapse rare categories → "Other" (optional but recommended)
if RARE_MIN > 0:
    freq = df[LABEL_COL].value_counts()
    rare_labels = set(freq[freq < RARE_MIN].index)
    if rare_labels:
        df[LABEL_COL] = np.where(df[LABEL_COL].isin(rare_labels), "Other", df[LABEL_COL])

print("Top categories after collapsing rares:")
print(df[LABEL_COL].value_counts().head(20))
print("Total classes:", df[LABEL_COL].nunique(), "\n")

# Encode labels
le = LabelEncoder()
df["y"] = le.fit_transform(df[LABEL_COL])
id2label = {i: lab for i, lab in enumerate(le.classes_)}
label2id = {v: k for k, v in id2label.items()}

# Stratified split
train_df, val_df = train_test_split(
    df[[TEXT_COL, "y"]], test_size=0.2, random_state=42, stratify=df["y"]
)
print(f"Train size: {len(train_df)} | Val size: {len(val_df)} | Num classes: {len(le.classes_)}\n")

# ============
# 2) Tokenizer & datasets
# ============
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
train_ds = TxtDataset(train_df[TEXT_COL], train_df["y"], tokenizer, MAX_LEN)
val_ds   = TxtDataset(val_df[TEXT_COL],   val_df["y"],   tokenizer, MAX_LEN)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE)

# ============
# 3) Model & training setup
# ============
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=len(le.classes_),
    id2label=id2label,
    label2id=label2id
).to(device)

# Class weights to mitigate imbalance
class_counts = train_df["y"].value_counts().reindex(range(len(le.classes_)), fill_value=0).values
weights = (class_counts.sum() / (len(le.classes_) * (class_counts + 1e-6))).astype(np.float32)
weights = torch.tensor(weights, device=device)
criterion = CrossEntropyLoss(weight=weights)

optimizer = AdamW(model.parameters(), lr=LR)
num_steps = EPOCHS * len(train_loader)
scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_steps)

# ============
# 4) Train + early stopping (macro-F1)
# ============
best_f1 = -1.0
stale = 0
os.makedirs(OUT_DIR, exist_ok=True)

for epoch in range(1, EPOCHS + 1):
    # --- train ---
    model.train()
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
    for batch in pbar:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**{k: batch[k] for k in ("input_ids","attention_mask")})
        loss = criterion(out.logits, batch["labels"])
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        pbar.set_postfix(loss=float(loss.item()))

    # --- validate ---
    model.eval()
    all_y, all_p, val_loss = [], [], 0.0
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**{k: batch[k] for k in ("input_ids","attention_mask")})
            loss = criterion(out.logits, batch["labels"])
            val_loss += loss.item()
            preds = out.logits.argmax(-1)
            all_y.extend(batch["labels"].cpu().numpy())
            all_p.extend(preds.cpu().numpy())

    avg_val = val_loss / max(1, len(val_loader))
    macro_f1 = f1_score(all_y, all_p, average="macro")
    acc = accuracy_score(all_y, all_p)
    print(f"\nEpoch {epoch} — Val Loss: {avg_val:.4f} | Macro-F1: {macro_f1:.3f} | Acc: {acc:.3f}")
    # Optional: detailed report (comment out if noisy)
    # print(classification_report(all_y, all_p, target_names=[id2label[i] for i in range(len(id2label))], zero_division=0))

    # Save best on macro-F1
    if macro_f1 > best_f1:
        best_f1 = macro_f1
        stale = 0
        model.save_pretrained(OUT_DIR)
        tokenizer.save_pretrained(OUT_DIR)
        with open(os.path.join(OUT_DIR, "label_mapping.json"), "w") as f:
            json.dump(id2label, f, indent=2)
        print(f"✅ Saved best model (macro-F1={best_f1:.3f}) → {OUT_DIR}")
    else:
        stale += 1
        if stale >= PATIENCE:
            print("Early stopping (no macro-F1 improvement).")
            break

print("\nDone. Best macro-F1:", f"{best_f1:.3f}")
