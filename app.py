import json
import os
import re
import torch
import streamlit as st
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

# -----------------------
# Paths (relative to app.py)
# -----------------------
INTENT_DIR = "intent_issue_category_model"
SENTI_DIR  = "sentiment_model_binary"

# -----------------------
# Streamlit Page Config
# -----------------------
st.set_page_config(
    page_title="E-Commerce Chatbot Analyzer",
    page_icon="🛒",
    layout="centered",
)

st.title("🛒 E-Commerce Chatbot Analyzer")
st.caption("Predict **issue category (intent)** and **sentiment** from a customer query using fine-tuned Transformers.")

# -----------------------
# Utils
# -----------------------
def clean_text(t: str) -> str:
    t = re.sub(r"(?:^|\s)(Agent|Customer)\s*:", "", str(t), flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t)
    return t.strip()

@st.cache_resource(show_spinner=False)
def load_model_bundle(model_dir: str):
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Directory not found: {model_dir}")

    # label mapping
    lm_path = os.path.join(model_dir, "label_mapping.json")
    with open(lm_path, "r", encoding="utf-8") as f:
        id2label = {int(k): v for k, v in json.load(f).items()}
    label2id = {v: k for k, v in id2label.items()}

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    return {"tokenizer": tokenizer, "model": model, "id2label": id2label, "label2id": label2id, "device": device}

def softmax_conf(logits):
    probs = F.softmax(logits, dim=-1).detach().cpu().numpy()[0]
    return probs

def predict(text, bundle, max_length=256):
    tok, mdl, dev = bundle["tokenizer"], bundle["model"], bundle["device"]
    enc = tok(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    enc = {k: v.to(dev) for k, v in enc.items()}
    with torch.no_grad():
        out = mdl(**enc)
    probs = softmax_conf(out.logits)
    pred_id = int(np.argmax(probs))
    return pred_id, probs

def topk(probs, id2label, k=3):
    idxs = np.argsort(-probs)[:k]
    return [(id2label[i], float(probs[i])) for i in idxs]

# simple response templates (optional – extend as you like)
TEMPLATES = {
    "Order Delivery Issues": "I’m sorry about the delivery trouble. I can check the latest tracking information or escalate this to our logistics team immediately.",
    "Replacement and Return Process": "I can guide you through the return/replacement steps and share the timelines. Would you like me to start a return for you?",
    "Mobile Number and Email Verification": "I can resend the verification code or help verify manually. Please confirm the registered email/number.",
    "Invoice and Payment": "I can retrieve your invoice or check any billing discrepancies right away.",
    "Product Availability and Status": "I’ll check stock and availability for your location and suggest alternatives if needed.",
    "Other": "I’ll collect a few more details and route this to the best team for a quick resolution.",
}

def suggested_action(intent_label, senti_label):
    # sentiment_label is expected: "negative" or "neutral"
    if senti_label == "negative":
        return "🔴 Negative sentiment detected → consider **empathy + escalation** to a human agent."
    else:
        # sentiment neutral
        # intent-based suggestions
        msg = TEMPLATES.get(intent_label, "I’ll collect a few more details and route this to the best team.")
        return f"🟡 Neutral sentiment → proceed with standard flow.\n\n**Suggested response:** {msg}"

# -----------------------
# Load models
# -----------------------
with st.spinner("Loading models…"):
    intent_bundle = load_model_bundle(INTENT_DIR)
    senti_bundle  = load_model_bundle(SENTI_DIR)

st.success("Models loaded.")

# Show label spaces in the expander (for sanity)
with st.expander("See label spaces"):
    st.write("**Intent (issue_category) labels**:", list(intent_bundle["label2id"].keys()))
    st.write("**Sentiment labels**:", list(senti_bundle["label2id"].keys()))  # expected ['negative','neutral']

# -----------------------
# Text Input
# -----------------------
default_text = "My order shows delivered but I didn’t get it. Can you help?"
user_text = st.text_area(
    "Enter customer query:",
    value=default_text,
    height=140,
    placeholder="Type/paste the customer message here…",
)

if st.button("Analyze", use_container_width=True):
    text = clean_text(user_text)
    if not text:
        st.warning("Please enter some text.")
        st.stop()

    # Intent prediction
    intent_id, intent_probs = predict(text, intent_bundle, max_length=256)
    intent_label = intent_bundle["id2label"][intent_id]
    intent_top3  = topk(intent_probs, intent_bundle["id2label"], k=3)

    # Sentiment prediction
    senti_id, senti_probs = predict(text, senti_bundle, max_length=128)
    senti_label = senti_bundle["id2label"][senti_id]  # expected 'negative' or 'neutral'
    senti_conf  = float(senti_probs[senti_id])

    st.subheader("🔎 Prediction Results")

    # Intent
    st.markdown(f"**Intent (issue_category):** `{intent_label}`  \nConfidence: **{intent_probs[intent_id]:.3f}**")
    with st.expander("Top-3 intent probabilities"):
        rows = [(lab, f"{p:.3f}") for lab, p in intent_top3]
        st.table({"Label": [r[0] for r in rows], "Prob": [r[1] for r in rows]})

    # Sentiment
    st.markdown(f"**Sentiment:** `{senti_label}`  \nConfidence: **{senti_conf:.3f}**")

    # Suggested action / response
    st.subheader("💡 Suggested Action")
    st.info(suggested_action(intent_label, senti_label))

st.markdown("---")
st.caption("Tip: update `TEMPLATES` in app.py to customize responses per intent.")
