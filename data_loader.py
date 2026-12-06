"""Unified data acquisition and dynamic splitting for AG News, Clickbait, and HuffPost."""

from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
from datasets import load_dataset

CACHE_DIR = Path(__file__).parent / "data_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

AG_TRAIN_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv"
AG_TEST_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv"

AG_CLASSES = ["World", "Sports", "Business", "Sci/Tech"]
CLICKBAIT_CLASSES = ["Non-Clickbait", "Clickbait"]


def _load_raw_agnews() -> tuple[pd.DataFrame, pd.DataFrame]:
    tr_path = CACHE_DIR / "ag_raw_train.csv"
    te_path = CACHE_DIR / "ag_raw_test.csv"
    if not tr_path.exists():
        urllib.request.urlretrieve(AG_TRAIN_URL, tr_path)
    if not te_path.exists():
        urllib.request.urlretrieve(AG_TEST_URL, te_path)
    tr = pd.read_csv(tr_path, header=None, names=["label", "text", "description"])
    te = pd.read_csv(te_path, header=None, names=["label", "text", "description"])
    for df in (tr, te):
        df["label"] = df["label"].astype(int) - 1
        df["text"] = df["text"].astype(str).str.strip()
        df["description"] = df["description"].astype(str).str.strip()
    return tr, te


def _load_raw_clickbait() -> pd.DataFrame:
    pq_path = CACHE_DIR / "clickbait_raw.parquet"
    if pq_path.exists():
        return pd.read_parquet(pq_path)
    ds = load_dataset("marksverdhei/clickbait_title_classification", split="train")
    df = ds.to_pandas().rename(columns={"title": "text", "clickbait": "label"})
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    df.to_parquet(pq_path, index=False)
    return df


def _load_raw_huffpost() -> pd.DataFrame:
    pq_path = CACHE_DIR / "huffpost_raw.parquet"
    if pq_path.exists():
        return pd.read_parquet(pq_path)
    ds = load_dataset("heegyu/news-category-dataset", split="train")
    df = ds.to_pandas()[["headline", "category", "short_description"]].rename(
        columns={"headline": "text", "short_description": "description"}
    )
    df["text"] = df["text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df["description"] = df["description"].fillna("").astype(str).str.strip()
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    df.to_parquet(pq_path, index=False)
    return df


def _stratified_take(df: pd.DataFrame, per_class: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    chosen = []
    for c in sorted(df["label"].unique()):
        idx = df.index[df["label"] == c].to_numpy()
        take = min(per_class, len(idx))
        chosen.extend(rng.choice(idx, size=take, replace=False).tolist())
    chosen_df = df.loc[chosen].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    rest_df = df.drop(index=chosen).reset_index(drop=True)
    return chosen_df, rest_df


def _proportional_sample(df: pd.DataFrame, n_total: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if n_total >= len(df):
        shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        return shuffled, df.iloc[0:0].copy()
    rng = np.random.default_rng(seed)
    counts = df["label"].value_counts().sort_index()
    props = counts / counts.sum()
    alloc = np.floor(props.to_numpy() * n_total).astype(int)
    alloc = np.maximum(alloc, 1)
    # Adjust rounding difference on largest class
    diff = n_total - int(alloc.sum())
    if diff != 0:
        alloc[int(np.argmax(alloc))] += diff
    chosen = []
    for c, take in zip(counts.index.tolist(), alloc.tolist()):
        idx = df.index[df["label"] == c].to_numpy()
        take = min(max(1, take), len(idx))
        chosen.extend(rng.choice(idx, size=take, replace=False).tolist())
    chosen_df = df.loc[chosen].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    rest_df = df.drop(index=chosen).reset_index(drop=True)
    return chosen_df, rest_df


def load_dataset_splits(
    dataset_name: str,
    train_scale: str = "Large",
    huff_num_classes: int = 10,
    dev_per_class: int | None = None,
    seed: int = 42,
) -> dict:
    """
    Build Dev, KB, Train, Valid, and Test splits dynamically.
    Returns dict with DataFrames ('dev', 'kb', 'train', 'valid', 'test') and 'class_names'.
    """
    if dataset_name == "AG News (Base Paper)":
        raw_tr, raw_te = _load_raw_agnews()
        d_pc = dev_per_class if dev_per_class is not None else 25  # 100 total (Table 3)
        dev_df, rem_tr = _stratified_take(raw_tr, d_pc, seed=seed)

        n_train = {"Small (2,000)": 2000, "Medium (15,000)": 15000, "Large (Paper / Full)": 60000}[train_scale]
        train_df, rem_tr = _stratified_take(rem_tr, n_train // 4, seed=seed + 1)
        # Disjoint KB corpus from remaining unused AG News train articles + Dev
        kb_extra, _ = _stratified_take(rem_tr, 2500, seed=seed + 2)
        kb_df = pd.concat([dev_df[["text", "label", "description"]], kb_extra[["text", "label", "description"]]], ignore_index=True)

        valid_df, rem_te = _stratified_take(raw_te, 250, seed=seed + 3)  # 1,000 (Table 3)
        test_df, _ = _stratified_take(rem_te, 450, seed=seed + 4)       # 1,800 (Table 3)
        return {
            "dev": dev_df,
            "kb": kb_df,
            "train": train_df,
            "valid": valid_df,
            "test": test_df,
            "class_names": AG_CLASSES,
            "is_imbalanced": False,
        }

    if dataset_name == "Clickbait":
        raw = _load_raw_clickbait()
        d_pc = dev_per_class if dev_per_class is not None else 50  # 100 total
        dev_df, rem = _stratified_take(raw, d_pc, seed=seed)
        valid_df, rem = _stratified_take(rem, 500, seed=seed + 1)   # 1,000
        test_df, rem = _stratified_take(rem, 3200, seed=seed + 2)   # 6,400

        max_train = len(rem)
        n_train = {"Small (2,000)": 2000, "Medium (15,000)": min(15000, max_train), "Large (Paper / Full)": max_train}[train_scale]
        train_df, _ = _stratified_take(rem, n_train // 2, seed=seed + 3)
        # Proposal Sec 3.2.1: Dev acts as KB for DSC
        kb_df = dev_df.copy()
        return {
            "dev": dev_df,
            "kb": kb_df,
            "train": train_df,
            "valid": valid_df,
            "test": test_df,
            "class_names": CLICKBAIT_CLASSES,
            "is_imbalanced": False,
        }

    if dataset_name == "HuffPost (Dynamic)":
        raw = _load_raw_huffpost()
        top_cats = raw["category"].value_counts().head(huff_num_classes).index.tolist()
        sub = raw[raw["category"].isin(top_cats)].copy().reset_index(drop=True)
        cat_to_id = {c: i for i, c in enumerate(top_cats)}
        sub["label"] = sub["category"].map(cat_to_id).astype(int)

        # Stratified Dev so every class (including minority classes) has representation
        d_pc = dev_per_class if dev_per_class is not None else 40
        dev_df, rem = _stratified_take(sub, d_pc, seed=seed)

        # Natural imbalanced Valid (~2,000) & Test (20% capped at 24,000)
        n_test = min(24000, max(2000, int(0.20 * len(rem))))
        test_df, rem = _proportional_sample(rem, n_test, seed=seed + 1)
        valid_df, rem = _proportional_sample(rem, min(2000, max(500, int(0.05 * len(rem)))), seed=seed + 2)

        max_train = len(rem)
        n_train = {"Small (2,000)": min(2000, max_train), "Medium (15,000)": min(15000, max_train), "Large (Paper / Full)": max_train}[train_scale]
        train_df, _ = _proportional_sample(rem, n_train, seed=seed + 3)

        # Proposal Sec 3.2.1: Dev acts as KB (can use headline + short_description if available)
        kb_df = dev_df.copy()
        return {
            "dev": dev_df,
            "kb": kb_df,
            "train": train_df,
            "valid": valid_df,
            "test": test_df,
            "class_names": top_cats,
            "is_imbalanced": True,
        }

    raise ValueError(f"Unknown dataset: {dataset_name}")
