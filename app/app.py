"""Streamlit app: upload a transcribed episode CSV, get emotion predictions and 5-minute trends."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

MODEL_FILE = Path(__file__).parent / "model.pt"
REQUIRED = ["start_s", "transcript"]


@st.cache_resource(show_spinner="Loading model (first run only)...")
def load():
    ck = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
    tok = AutoTokenizer.from_pretrained(ck["encoder"])
    enc = AutoModel.from_pretrained(ck["encoder"]).eval()
    n, d = len(ck["classes"]), len(ck["mean"])
    if ck["kind"] == "mlp":
        net = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n))
        net.load_state_dict({k.replace("net.", ""): v for k, v in ck["state"].items()})
    else:
        net = nn.Linear(d, n)
        net.load_state_dict(ck["state"])
    return ck, tok, enc, net.eval()


@torch.no_grad()
def predict(texts, bar, batch=8):
    ck, tok, enc, net = load()
    out = []
    for i in range(0, len(texts), batch):
        b = tok(texts[i:i + batch], padding=True, truncation=True, max_length=256, return_tensors="pt")
        h = enc(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        x = (h * m).sum(1) / m.sum(1)
        out.append(net((x - ck["mean"]) / ck["scale"]).softmax(1))
        bar.progress(min(1.0, (i + batch) / len(texts)))
    return torch.cat(out).numpy(), ck["classes"]


st.title("Urdu Podcast Emotion Trends")
file = st.file_uploader("Episode CSV with columns start_s and transcript", type="csv")
if file:
    try:
        df = pd.read_csv(file, encoding="utf-8-sig")
    except Exception as exc:
        st.error(f"Could not read the CSV: {exc}")
        st.stop()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        st.error(f"Missing required column(s): {', '.join(missing)}")
        st.stop()
    df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    if df.empty or df["start_s"].isna().any():
        st.error("The file is empty or start_s has non-numeric values.")
        st.stop()
    df = df.sort_values("start_s").reset_index(drop=True)
    probs, classes = predict(df["transcript"].fillna("").astype(str).tolist(), st.progress(0.0))
    df["predicted_emotion"] = [classes[i] for i in probs.argmax(1)]
    df["model_score"] = probs.max(1).round(3)
    table = df[["start_s", "transcript", "predicted_emotion", "model_score"]]
    st.subheader("Predictions")
    st.dataframe(table)
    st.download_button("Download CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       "predictions.csv", "text/csv")
    st.subheader("Emotion share per 5-minute bin")
    share = pd.crosstab((df.start_s // 300).astype(int) * 5, df.predicted_emotion, normalize="index")
    share.index.name = "minute"
    st.line_chart(share)
    st.subheader("Per-clip emotion timeline")
    st.scatter_chart(df.assign(minute=df.start_s / 60), x="minute", y="predicted_emotion",
                     color="predicted_emotion")
