# %% [markdown]
# ## 1. Configuration and imports

# %%
import os, json, random, hashlib, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score, confusion_matrix, cohen_kappa_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from transformers import AutoTokenizer, AutoModel

DATA = Path(os.getenv("DATA_DIR", "data"))            # annotated CSVs
ORIG = Path(os.getenv("ORIG_DIR", "originals"))       # instructor CSVs holding the original `transcript`
OUT = Path(os.getenv("OUT_DIR", "outputs"))
CACHE, FIG, TAB = OUT / "cache", OUT / "figures", OUT / "tables"
for p in (CACHE, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

ENCODERS = {
    "xlmr": os.getenv("ENC_A", "xlm-roberta-base"),
    "minilm": os.getenv("ENC_B", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
}
SEEDS = [13, 42, 2026]
EMO12 = ["sad", "happy", "disgust", "surprise", "fear", "anger", "contempt", "sarcastic",
         "neutral", "excited", "sympathetic", "hopeful"]
EMO7 = ["neutral", "anger", "happy", "sad", "fear", "surprise", "disgust"]
# ASSUMPTION (state it in the report): how the 12 human labels collapse to 7.
TO7 = {**{e: e for e in EMO7}, "excited": "happy", "hopeful": "happy", "sympathetic": "sad",
       "contempt": "disgust", "sarcastic": "anger"}
ALIAS = {"happiness": "happy", "sadness": "sad", "angry": "anger", "fearful": "fear"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# %% [markdown]
# ## 2. Data loading and validation

# %%
def clean_label(x):
    if pd.isna(x) or not str(x).strip():
        return None
    x = str(x).strip().lower()
    return ALIAS.get(x, x)


def read_folder(folder):
    files = sorted(folder.glob("*.csv"))
    return [pd.read_csv(f, encoding="utf-8-sig").assign(_file=f.name) for f in files]


def load_data():
    frames = read_folder(DATA)
    if not frames:
        raise SystemExit(f"No CSV files in {DATA.resolve()}")
    df = pd.concat(frames, ignore_index=True)
    for c in ["episode", "segment_id", "start_s", "llm_label"]:
        if c not in df:
            raise SystemExit(f"Missing required column: {c}")
    if df.duplicated(["episode", "segment_id"]).any():
        raise SystemExit("Duplicate (episode, segment_id). Keep only ONE CSV per episode in data/.")
    for c in ["transcript", "human_transcript", "human_label", "genre", "llm_genre", "reviewed", "audio_file"]:
        if c not in df:
            df[c] = np.nan
    originals = read_folder(ORIG) if ORIG.exists() else []
    if originals:
        o = pd.concat(originals, ignore_index=True)
        o = o[["episode", "segment_id", "transcript"]].drop_duplicates(["episode", "segment_id"])
        df = df.merge(o.rename(columns={"transcript": "_orig"}), on=["episode", "segment_id"], how="left")
        df["transcript"] = df["transcript"].fillna(df.pop("_orig"))
    df["text_orig"] = df["transcript"]
    df["text_corr"] = df["human_transcript"].fillna(df["transcript"])
    if df["text_corr"].isna().any():
        raise SystemExit("Some rows have no transcript at all.")
    df["human"] = df["human_label"].map(clean_label)
    not_reviewed = df["reviewed"].astype(str).str.upper() != "TRUE"
    df.loc[not_reviewed, "human"] = None
    df["qwen"] = df["llm_label"].map(clean_label)
    for col in ["human", "qwen"]:
        bad = sorted(set(df[col].dropna()) - set(EMO12))
        if bad:
            raise SystemExit(f"Unknown {col} labels: {bad}")
    for col in ["genre", "llm_genre"]:
        df[col] = df[col].astype("object").where(df[col].notna(), None)
        if (df.groupby("episode")[col].nunique() > 1).any():
            raise SystemExit(f"{col} differs between rows of one episode")
    df = df.sort_values(["episode", "start_s"]).reset_index(drop=True)
    summary = df.groupby("episode").agg(clips=("segment_id", "size"), human=("human", "count"),
                                        qwen=("qwen", "count"), original=("text_orig", "count"),
                                        genre=("genre", "first"))
    print(summary.to_string()); summary.to_csv(TAB / "data_summary.csv")
    for col in ["human", "qwen"]:
        print(f"\n{col} distribution:\n{df[col].value_counts().to_string()}")
    if df.loc[df.human.notna(), "episode"].nunique() < 3:
        raise SystemExit("Need human-labelled CSVs from at least 3 episodes for a train/val/test split.")
    return df

# %% [markdown]
# ## 3. Task 1: text embeddings (cached, mean and CLS pooling)

# %%
@torch.no_grad()
def encode(name, texts, batch=16):
    key = hashlib.md5((name + "\x1f".join(texts)).encode()).hexdigest()[:12]
    path = CACHE / f"{key}.npz"
    if path.exists():
        z = np.load(path)
        return {"mean": z["mean"], "cls": z["cls"]}
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(DEVICE).eval()
    if DEVICE == "cuda":
        model = model.half()
    out = {"mean": [], "cls": []}
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=256,
                  return_tensors="pt").to(DEVICE)
        h = model(**enc).last_hidden_state.float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        out["mean"].append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
        out["cls"].append(h[:, 0].cpu().numpy())
    out = {k: np.concatenate(v) for k, v in out.items()}
    np.savez_compressed(path, **out)
    del model
    torch.cuda.empty_cache()
    return out


def build_embeddings(df):
    emb = {}
    has = df.text_orig.notna().values
    for e, name in ENCODERS.items():
        print("encoding with", name)
        emb[(e, "corr")] = encode(name, df.text_corr.tolist())
        if has.any():
            o = encode(name, df.text_orig.fillna(df.text_corr).tolist())
            emb[(e, "orig")] = o
    return emb


def embedding_change(df, emb):
    has = df.text_orig.notna().values
    if not has.any():
        print("No original transcripts: put instructor CSVs in originals/. Original-vs-corrected SKIPPED.")
        return
    changed = has & (df.text_orig.fillna("").str.strip() != df.text_corr.str.strip()).values
    rows = []
    for e in ENCODERS:
        a, b = emb[(e, "orig")]["mean"], emb[(e, "corr")]["mean"]
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
        rows.append(dict(encoder=e, clips_with_original=int(has.sum()), clips_changed=int(changed.sum()),
                         mean_cosine_distance_changed=float((1 - cos[changed]).mean()) if changed.any() else 0.0,
                         max_cosine_distance=float((1 - cos[has]).max())))
    show(pd.DataFrame(rows), "task1_embedding_change")


def show(table, name):
    table.to_csv(TAB / f"{name}.csv", index=False)
    print(f"\n== {name} ==\n{table.to_string(index=False)}")


class AutoEncoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 2))
        self.dec = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, d))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def visualise(df, emb):
    for e in ENCODERS:
        set_seed(SEEDS[0])
        x = torch.tensor(StandardScaler().fit_transform(emb[(e, "corr")]["mean"]), dtype=torch.float32)
        ae = AutoEncoder(x.shape[1]); opt = torch.optim.Adam(ae.parameters(), 1e-3)
        for _ in range(300):
            opt.zero_grad(); F.mse_loss(ae(x)[0], x).backward(); opt.step()
        with torch.no_grad():
            z = ae(x)[1].numpy()
        for col, tag in [("human", "emotion"), ("genre", "genre")]:
            plt.figure(figsize=(8, 6))
            for i, c in enumerate(sorted(df[col].dropna().unique())):
                m = (df[col] == c).values
                plt.scatter(z[m, 0], z[m, 1], s=12, alpha=.7, label=c, color=plt.cm.tab20(i % 20))
            plt.legend(fontsize=7); plt.title(f"Autoencoder 2D: {e}, coloured by {tag}")
            plt.tight_layout(); plt.savefig(FIG / f"ae_{e}_{tag}.png", dpi=150); plt.show()

# %% [markdown]
# ## 4. Classifiers, episode-independent splits and metrics

# %%
class MLP(nn.Module):
    def __init__(self, d, n, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, n))

    def forward(self, x):
        return self.net(x)


def make_folds(df, label_col, stratify=False):
    """Folds over human-labelled episodes. Each fold: (train_eps, val_eps, test_eps)."""
    sub = df[df[label_col].notna()]
    eps = np.array(sorted(sub.episode.unique()))
    if len(eps) <= 8:
        tests = [[x] for x in eps]
    else:
        y = sub.groupby("episode")[label_col].agg(lambda s: s.mode()[0]).loc[eps].values
        sp = StratifiedGroupKFold(5, shuffle=True, random_state=0) if stratify else GroupKFold(5)
        tests = [list(eps[te]) for _, te in sp.split(eps, y, eps)]
    folds = []
    for i, te in enumerate(tests):
        rest = [x for x in eps if x not in te]
        n_val = max(1, len(rest) // 5)
        va = [rest[(i + k) % len(rest)] for k in range(n_val)]
        tr = [x for x in df.episode.unique() if x not in te and x not in va]
        folds.append((tr, va, list(te)))
    return folds


def macro(y, p):
    labels = np.unique(y)
    return (f1_score(y, p, labels=labels, average="macro", zero_division=0),
            recall_score(y, p, labels=labels, average="macro", zero_division=0))


def class_weights(y, n):
    c = np.bincount(y, minlength=n).astype(float)
    w = np.where(c > 0, len(y) / (np.maximum(c, 1) * (c > 0).sum()), 0.0)
    return torch.tensor(w, dtype=torch.float32)


def fit_logreg(xtr, ytr, xva, yva, n, weighted, seed):
    classes = np.unique(ytr)
    if len(classes) == 1:                      # e.g. Qwen labelled every training clip neutral
        def constant(x):
            p = np.zeros((len(x), n)); p[:, classes[0]] = 1
            return p
        return constant, (None, None), 0.0
    best = None
    for C in [0.01, 0.1, 1, 10]:
        clf = LogisticRegression(C=C, max_iter=3000, random_state=seed,
                                 class_weight="balanced" if weighted else None).fit(xtr, ytr)
        score = macro(yva, clf.predict(xva))[0]
        if best is None or score > best[0]:
            best = (score, clf)
    score, clf = best

    def proba(x):
        p = np.zeros((len(x), n)); p[:, clf.classes_] = clf.predict_proba(x)
        return p
    coef, bias = clf.coef_, clf.intercept_
    if len(clf.classes_) == 2:
        coef, bias = np.vstack([0 * coef[0], coef[0]]), np.array([0, bias[0]])
    W = np.zeros((n, xtr.shape[1])); b = np.full(n, -1e9)
    W[clf.classes_] = coef; b[clf.classes_] = bias
    return proba, (W, b), score


def fit_mlp(xtr, ytr, xva, yva, n, weighted, seed, T=None):
    """T (n x n, rows=true, cols=noisy) switches on forward loss correction."""
    set_seed(seed)
    model = MLP(xtr.shape[1], n).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    xt = torch.tensor(xtr, dtype=torch.float32, device=DEVICE); yt = torch.tensor(ytr, device=DEVICE)
    xv = torch.tensor(xva, dtype=torch.float32, device=DEVICE)
    w = class_weights(ytr, n).to(DEVICE) if weighted else None
    Tm = None if T is None else torch.tensor(T, dtype=torch.float32, device=DEVICE)
    best, state, wait = -1.0, None, 0
    for _ in range(80):
        model.train()
        for idx in torch.randperm(len(xt), device=DEVICE).split(32):
            logits = model(xt[idx])
            if Tm is None:
                loss = F.cross_entropy(logits, yt[idx], weight=w)
            else:
                noisy = (logits.softmax(1) @ Tm).clamp_min(1e-8).log()
                loss = F.nll_loss(noisy, yt[idx], weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            p = model(xv).softmax(1)
            if Tm is not None:
                p = p @ Tm
        score = macro(yva, p.argmax(1).cpu().numpy())[0]
        if score > best:
            best, wait = score, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 12:
                break
    model.load_state_dict(state); model.eval()

    @torch.no_grad()
    def proba(x):
        return model(torch.tensor(x, dtype=torch.float32, device=DEVICE)).softmax(1).cpu().numpy()
    return proba, state, best


def transition_noise(human_ids, qwen_ids, n):
    """T[i, j] = P(Qwen says j | human says i), smoothed towards the identity."""
    counts = np.eye(n) + 0.1
    np.add.at(counts, (human_ids, qwen_ids), 1)
    return counts / counts.sum(1, keepdims=True)


def run_experiment(df, X, folds, train_col, true_col, classes, model="mlp", weighted=True,
                   corrected=False, mask=None):
    """Out-of-fold evaluation on human ground truth, repeated over seeds."""
    idx = {c: i for i, c in enumerate(classes)}
    mask = np.ones(len(df), bool) if mask is None else mask
    f1s, uars, vals, runs = [], [], [], []
    for seed in SEEDS:
        rows, probs = [], []
        for tr_eps, va_eps, te_eps in folds:
            tr = np.where(df.episode.isin(tr_eps) & df[train_col].isin(classes) & mask)[0]
            va = np.where(df.episode.isin(va_eps) & df[train_col].isin(classes) & mask)[0]
            te = np.where(df.episode.isin(te_eps) & df[true_col].isin(classes) & mask)[0]
            if not (len(tr) and len(va) and len(te)):
                continue
            sc = StandardScaler().fit(X[tr])
            ytr = df[train_col].iloc[tr].map(idx).values.astype(int)
            yva = df[train_col].iloc[va].map(idx).values.astype(int)
            a = (sc.transform(X[tr]), ytr, sc.transform(X[va]), yva, len(classes), weighted, seed)
            if corrected:
                both = tr[(df.human.iloc[tr].isin(classes) & df.qwen.iloc[tr].isin(classes)).values]
                T = transition_noise(df.human.iloc[both].map(idx).values.astype(int),
                                     df.qwen.iloc[both].map(idx).values.astype(int), len(classes))
                proba, _, v = fit_mlp(*a, T=T)
            else:
                proba, _, v = (fit_mlp if model == "mlp" else fit_logreg)(*a)
            rows.extend(te); probs.append(proba(sc.transform(X[te]))); vals.append(v)
        if not rows:
            return None
        rows, probs = np.array(rows), np.concatenate(probs)
        y = df[true_col].iloc[rows].map(idx).values.astype(int)
        f1, uar = macro(y, probs.argmax(1))
        f1s.append(f1); uars.append(uar); runs.append((rows, y, probs))
    return dict(f1=f"{np.mean(f1s):.3f} ± {np.std(f1s):.3f}", uar=f"{np.mean(uars):.3f} ± {np.std(uars):.3f}",
                f1_mean=np.mean(f1s), val=np.mean(vals), run=runs[0])


def majority(df, folds, train_col, true_col, classes):
    y, p = [], []
    for tr, _, te in folds:
        top = df[df.episode.isin(tr) & df[train_col].isin(classes)][train_col].mode()
        t = df[df.episode.isin(te) & df[true_col].isin(classes)][true_col]
        if len(top) and len(t):
            y += t.tolist(); p += [top[0]] * len(t)
    f1, uar = macro(np.array(y), np.array(p))
    return dict(f1=f"{f1:.3f} ± 0.000", uar=f"{uar:.3f} ± 0.000", f1_mean=f1)


def pair_row(tag, q, h):
    get = lambda r, k: "n/a" if r is None else r[k]
    return dict(experiment=tag, qwen_macroF1=get(q, "f1"), human_macroF1=get(h, "f1"),
                qwen_UAR=get(q, "uar"), human_UAR=get(h, "uar"))


def confusion_outputs(y, p, classes, name):
    present = sorted(set(y) | set(p))
    names = [classes[i] for i in present]
    cm = confusion_matrix(y, p, labels=present)
    plt.figure(figsize=(7, 6)); plt.imshow(cm, cmap="Blues"); plt.colorbar()
    plt.xticks(range(len(names)), names, rotation=60, ha="right"); plt.yticks(range(len(names)), names)
    for i, j in itertools.product(range(len(names)), repeat=2):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xlabel("predicted"); plt.ylabel("true (human)"); plt.title(name); plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=150); plt.show()
    f = f1_score(y, p, labels=present, average=None, zero_division=0)
    show(pd.DataFrame(dict(label=names, F1=f.round(3), support=cm.sum(1))), f"{name}_per_class")

# %% [markdown]
# ## 5. Task 2: emotion classification, agreement analysis, ablations, noisy-label learning

# %%
def agreement(df):
    d = df[df.human.notna() & df.qwen.notna()]
    show(pd.DataFrame([
        dict(setting="12-class space", clips=len(d), agreement=(d.human == d.qwen).mean(),
             cohen_kappa=cohen_kappa_score(d.human, d.qwen)),
        dict(setting="collapsed to 7", clips=len(d), agreement=(d.human.map(TO7) == d.qwen.map(TO7)).mean(),
             cohen_kappa=cohen_kappa_score(d.human.map(TO7), d.qwen.map(TO7)))]), "task2_agreement")
    idx = {c: i for i, c in enumerate(EMO12)}
    confusion_outputs(d.human.map(idx).values, d.qwen.map(idx).values, EMO12, "qwen_vs_human")
    miss = d.assign(hit=d.human == d.qwen).groupby("human").hit.agg(["size", "mean"]).reset_index()
    miss.columns = ["human_emotion", "clips", "qwen_recall"]
    show(miss.sort_values("qwen_recall"), "task2_qwen_misses")


def emotion_tasks(df, emb):
    d = df.assign(human7=df.human.map(TO7), qwen7=df.qwen.map(TO7))
    folds = make_folds(d, "human")
    main, candidates = [], []
    settings = [("12", "human", "qwen", EMO12), ("7", "human7", "qwen7", EMO7)]
    for tag, h, q, classes in settings:
        main.append(pair_row(f"majority baseline | {tag}-class", majority(d, folds, q, h, classes),
                             majority(d, folds, h, h, classes)))
        for e, model in itertools.product(ENCODERS, ["logreg", "mlp"]):
            X = emb[(e, "corr")]["mean"]
            rq = run_experiment(d, X, folds, q, h, classes, model)
            rh = run_experiment(d, X, folds, h, h, classes, model)
            main.append(pair_row(f"{e} | {model} | {tag}-class", rq, rh))
            if tag == "12":
                candidates.append((rh["val"], e, model, rh))
    show(pd.DataFrame(main), "task2_main")
    # best model is chosen on VALIDATION score, never on test score
    _, e, model, best = max(candidates, key=lambda c: c[0])
    print("best emotion model (by validation):", e, model)
    X = emb[(e, "corr")]["mean"]
    abl = []
    for tag, kw, Xa in [("full: MLP, mean pooling, class weights", {}, X),
                        ("ablation 1: no class weights", dict(weighted=False), X),
                        ("ablation 2: CLS pooling", {}, emb[(e, "corr")]["cls"])]:
        abl.append(pair_row(tag, run_experiment(d, Xa, folds, "qwen", "human", EMO12, **kw),
                            run_experiment(d, Xa, folds, "human", "human", EMO12, **kw)))
    show(pd.DataFrame(abl), "task2_ablations")
    has = d.text_orig.notna().values
    if d[has & d.human.notna().values].episode.nunique() >= 3:
        sub = d[has].reset_index(drop=True); sf = make_folds(sub, "human"); rows = []
        for enc, m, text in itertools.product(ENCODERS, ["logreg", "mlp"], ["orig", "corr"]):
            Xs = emb[(enc, text)]["mean"][has]
            rows.append(pair_row(f"{enc} | {m} | {text}", run_experiment(sub, Xs, sf, "qwen", "human", EMO12, m),
                                 run_experiment(sub, Xs, sf, "human", "human", EMO12, m)))
        show(pd.DataFrame(rows), "task1_original_vs_corrected")
    # Advanced component: learning from noisy labels (forward loss correction)
    plain = run_experiment(d, X, folds, "qwen", "human", EMO12)
    fixed = run_experiment(d, X, folds, "qwen", "human", EMO12, corrected=True)
    clean = run_experiment(d, X, folds, "human", "human", EMO12)
    show(pd.DataFrame([dict(method=n, macroF1=r["f1"], UAR=r["uar"]) for n, r in
                       [("Qwen labels, plain", plain), ("Qwen labels, forward-corrected", fixed),
                        ("human labels (reference)", clean)]]), "advanced_noisy_labels")
    both = d[d.human.notna() & d.qwen.notna()]
    idx = {c: i for i, c in enumerate(EMO12)}
    T = transition_noise(both.human.map(idx).values.astype(int), both.qwen.map(idx).values.astype(int), 12)
    pd.DataFrame(T, index=EMO12, columns=EMO12).to_csv(TAB / "advanced_T_all_data_descriptive.csv")
    per = {}
    for n, r in [("plain", plain), ("corrected", fixed), ("human", clean)]:
        _, y, p = r["run"]
        per[n] = f1_score(y, p.argmax(1), labels=range(12), average=None, zero_division=0)
    show(pd.DataFrame(per, index=EMO12).round(3).rename_axis("emotion").reset_index(), "advanced_per_class_f1")
    rows, y, p = best["run"]; pred = p.argmax(1)
    confusion_outputs(y, pred, EMO12, "best_emotion_model")
    wrong = np.where(y != pred)[0]
    wrong = wrong[np.argsort(-p[wrong].max(1))][:20]
    err = d.iloc[rows[wrong]][["episode", "segment_id", "audio_file", "text_corr", "human", "qwen"]].copy()
    err["predicted"] = [EMO12[i] for i in pred[wrong]]
    err["confidence"] = p[wrong].max(1).round(3)
    err["my_explanation"] = ""
    err.to_csv(TAB / "error_analysis.csv", index=False, encoding="utf-8-sig")
    print(f"\n{len(err)} confident errors saved to error_analysis.csv (fill my_explanation after listening)")
    return dict(encoder=e, model=model)

# %% [markdown]
# ## 6. Task 3: genre classification (clip and episode level)

# %%
def genre_tasks(df, emb):
    d = df[df.genre.notna()]
    if d.episode.nunique() < 3 or d.genre.nunique() < 2:
        print("Genre task needs >=3 episodes and >=2 genres. SKIPPED."); return
    per_genre = d.groupby("genre").episode.nunique()
    print("episodes per genre:\n", per_genre.to_string())
    if (per_genre < 2).any():
        print("WARNING: a genre with a single episode cannot be predicted when that episode is held out.",
              "Add the instructor's full labelled release for meaningful genre results.")
    classes = sorted(set(df.genre.dropna()) | set(df.llm_genre.dropna()))
    keep = df.genre.notna().values
    d = df[keep].reset_index(drop=True)
    folds = make_folds(d, "genre", stratify=True)
    rows, cands = [], []
    for e, model in itertools.product(ENCODERS, ["logreg", "mlp"]):
        X = emb[(e, "corr")]["mean"][keep]
        res = {"human": run_experiment(d, X, folds, "genre", "genre", classes, model),
               "qwen": run_experiment(d, X, folds, "llm_genre", "genre", classes, model)
               if d.llm_genre.notna().any() else None}
        for level in ["clip", "episode-avgprob", "episode-vote"]:
            scored = {k: None if r is None else r if level == "clip"
                      else episode_over_seeds(d, folds, X, k, classes, model, level)
                      for k, r in res.items()}
            rows.append(pair_row(f"{e} | {model} | {level}", scored["qwen"], scored["human"]))
        cands.append((res["human"]["val"], e, model, res["human"]))
    show(pd.DataFrame(rows), "task3_genre")
    _, e, model, best = max(cands, key=lambda c: c[0])
    ri, y, p = best["run"]
    confusion_outputs(y, p.argmax(1), classes, "best_genre_model")
    t, pr = episode_predictions(d, ri, y, p, "episode-avgprob", len(classes))
    eps = d.episode.iloc[ri].drop_duplicates().values
    show(pd.DataFrame(dict(episode=sorted(eps), true=[classes[i] for i in t],
                           predicted=[classes[i] for i in pr])), "task3_episode_predictions")


def episode_predictions(d, rows, y, p, level, n):
    t, pr = [], []
    ep = d.episode.iloc[rows].values
    for name in sorted(set(ep)):
        m = ep == name
        t.append(y[m][0])
        pr.append(p[m].mean(0).argmax() if level == "episode-avgprob"
                  else np.bincount(p[m].argmax(1), minlength=n).argmax())
    return np.array(t), np.array(pr)


_seed_cache = {}


def episode_over_seeds(d, folds, X, which, classes, model, level):
    global SEEDS
    key = (hashlib.md5(X.tobytes()).hexdigest(), which, model)
    if key not in _seed_cache:
        original, runs = SEEDS, []
        for s in original:
            SEEDS = [s]
            col = "genre" if which == "human" else "llm_genre"
            runs.append(run_experiment(d, X, folds, col, "genre", classes, model)["run"])
        SEEDS = original
        _seed_cache[key] = runs
    scores = [macro(*episode_predictions(d, r, y, p, level, len(classes))) for r, y, p in _seed_cache[key]]
    f, u = zip(*scores)
    return dict(f1=f"{np.mean(f):.3f} ± {np.std(f):.3f}", uar=f"{np.mean(u):.3f} ± {np.std(u):.3f}")

# %% [markdown]
# ## 7. Task 4: emotion trends over time by genre

# %%
def episode_shares(d, col):
    d = d[d[col].notna()].assign(bin=lambda x: (x.start_s // 300).astype(int))
    t = pd.crosstab([d.genre, d.episode, d["bin"]], d[col], normalize="index")
    return t.reindex(columns=EMO12, fill_value=0.0)


def trends(df):
    d = df[df.genre.notna()]
    if d.empty:
        print("No genre column: trends skipped"); return
    for col in ["qwen", "human"]:
        t = episode_shares(d, col)
        if t.empty:
            continue
        t.to_csv(TAB / f"task4_shares_{col}.csv")
        for genre, g in t.groupby(level=0):
            by = g.groupby(level=2)
            mean, n = by.mean(), by.size()
            half = by.std(ddof=1).div(np.sqrt(n), axis=0).mul(stats.t.ppf(0.975, np.maximum(n - 1, 1)), axis=0)
            plt.figure(figsize=(10, 4))
            for i, emo in enumerate(EMO12):
                if mean[emo].sum() == 0:
                    continue
                x = mean.index * 5
                plt.plot(x, mean[emo], marker="o", label=emo, color=plt.cm.tab20(i))
                if (n > 1).any():
                    plt.fill_between(x, (mean[emo] - half[emo]).clip(0), (mean[emo] + half[emo]).clip(upper=1),
                                     alpha=.15, color=plt.cm.tab20(i))
            k = g.index.get_level_values(1).nunique()
            plt.title(f"{genre} | {col} labels | {k} episode(s)" + ("" if k > 1 else " (no CI possible)"))
            plt.xlabel("minutes"); plt.ylabel("share"); plt.legend(fontsize=7, ncol=3); plt.tight_layout()
            plt.savefig(FIG / f"trend_{col}_{genre.replace(' ', '_')}.png", dpi=150); plt.show()
        for genre, g in d[d[col].notna()].groupby("genre"):
            m = pd.DataFrame(0.0, index=EMO12, columns=EMO12)
            for _, ep in g.sort_values("start_s").groupby("episode"):
                s = ep[col].tolist()
                for a, b in zip(s, s[1:]):
                    m.loc[a, b] += 1
            m = m.div(m.sum(axis=1).replace(0, 1), axis=0)
            m.to_csv(TAB / f"transition_{col}_{genre.replace(' ', '_')}.csv")
            used = [e for e in EMO12 if m.loc[e].sum() or m[e].sum()]
            plt.figure(figsize=(5, 4)); plt.imshow(m.loc[used, used], vmin=0, vmax=1, cmap="viridis")
            plt.xticks(range(len(used)), used, rotation=60, ha="right"); plt.yticks(range(len(used)), used)
            plt.colorbar(); plt.title(f"Transitions: {genre} ({col})"); plt.tight_layout()
            plt.savefig(FIG / f"transition_{col}_{genre.replace(' ', '_')}.png", dpi=150); plt.show()
        permutation_tests(t, col)
    both = d[d.human.notna() & d.qwen.notna()]
    rows = []
    for genre, g in both.groupby("genre"):
        diff = g.human.value_counts(normalize=True).sub(g.qwen.value_counts(normalize=True), fill_value=0)
        rows += [dict(genre=genre, emotion=k, human_minus_qwen_share=round(v, 3)) for k, v in diff.items()
                 if abs(v) >= 0.02]
    if rows:
        show(pd.DataFrame(rows), "task4_qwen_vs_human_disagreement")


def permutation_tests(t, col, n_perm=5000):
    rng = np.random.default_rng(0); rows = []
    genres = sorted(t.index.get_level_values(0).unique())
    for a, b in itertools.combinations(genres, 2):
        ga, gb = t.loc[a], t.loc[b]
        # time bins that every episode of both genres reaches
        common = sorted(set.intersection(*[set(g.loc[e].index) for g in (ga, gb)
                                           for e in g.index.get_level_values(0).unique()]))
        if not common:
            continue
        ea, eb = ga.index.get_level_values(0).unique(), gb.index.get_level_values(0).unique()
        if len(ea) > 1 and len(eb) > 1:     # valid test: shuffle whole episodes between genres
            kind = "episode-level"
            pool = pd.concat([ga, gb])
            units = [pool.loc[e].reindex(common).values for e in list(ea) + list(eb)]
            X = np.stack(units); k = len(ea)
            def stat(order):
                return np.linalg.norm(X[order[:k]].mean(0) - X[order[k:]].mean(0))
            obs = stat(np.arange(len(X)))
            null = [stat(rng.permutation(len(X))) for _ in range(n_perm)]
        else:                               # exploratory only: compares these episodes, not genres
            kind = "EXPLORATORY bin-level (these episodes only, not a genre claim)"
            X = np.concatenate([ga.values, gb.values]); k = len(ga)
            def stat(order):
                return np.linalg.norm(X[order[:k]].mean(0) - X[order[k:]].mean(0))
            obs = stat(np.arange(len(X)))
            null = [stat(rng.permutation(len(X))) for _ in range(n_perm)]
        p = (1 + sum(v >= obs - 1e-12 for v in null)) / (1 + n_perm)
        rows.append(dict(genre_a=a, genre_b=b, test=kind, statistic=round(float(obs), 4), p=p))
    if not rows:
        print("Permutation test needs two genres."); return
    r = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    r["p_holm"] = np.minimum(np.maximum.accumulate(r.p * (len(r) - r.index)), 1)
    show(r, f"task4_permutation_{col}")

# %% [markdown]
# ## 8. Export the app model (one episode held out for the app screenshot)

# %%
def export_model(df, emb, best):
    eps = sorted(df[df.human.notna()].episode.unique())
    holdout = os.getenv("HOLDOUT_EPISODE", eps[-1])
    rest = [e for e in eps if e != holdout]
    X = emb[(best["encoder"], "corr")]["mean"]
    idx = {c: i for i, c in enumerate(EMO12)}
    tr = np.where(df.episode.isin(rest[:-1]) & df.human.notna())[0]
    va = np.where((df.episode == rest[-1]) & df.human.notna())[0]
    sc = StandardScaler().fit(X[tr])
    y = df.human.map(idx)
    fit = fit_mlp if best["model"] == "mlp" else fit_logreg
    _, params, _ = fit(sc.transform(X[tr]), y.iloc[tr].values.astype(int), sc.transform(X[va]),
                       y.iloc[va].values.astype(int), 12, True, SEEDS[1])
    if best["model"] == "mlp":
        state = params
    else:
        W, b = params
        state = {"weight": torch.tensor(W, dtype=torch.float32), "bias": torch.tensor(b, dtype=torch.float32)}
    torch.save(dict(kind=best["model"], encoder=ENCODERS[best["encoder"]], classes=EMO12,
                    mean=torch.tensor(sc.mean_, dtype=torch.float32),
                    scale=torch.tensor(sc.scale_, dtype=torch.float32), state=state), OUT / "model.pt")
    (OUT / "holdout.txt").write_text(holdout, encoding="utf-8")
    print("saved model.pt | held-out episode for the app screenshot:", holdout)

# %% [markdown]
# ## 9. Run everything

# %%
if __name__ == "__main__":
    set_seed(SEEDS[0])
    df = load_data()
    emb = build_embeddings(df)
    embedding_change(df, emb)
    visualise(df, emb)
    agreement(df)
    best = emotion_tasks(df, emb)
    genre_tasks(df, emb)
    trends(df)
    export_model(df, emb, best)
    (OUT / "run_info.json").write_text(json.dumps(dict(seeds=SEEDS, encoders=ENCODERS, device=DEVICE,
                                                       best=best, clips=len(df),
                                                       episodes=int(df.episode.nunique())), indent=2))
    print("\nDONE. Results are in", OUT.resolve())
