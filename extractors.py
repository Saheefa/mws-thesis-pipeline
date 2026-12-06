"""Step 1: Knowledge Extraction (LDA, TF-IDF, TextRank) + Regex Builder + DSC Threshold."""

import re
from collections import defaultdict
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

ABSTAIN = -1

EXTRA_NEWS_STOPWORDS = {
    "say", "says", "said", "new", "gets", "get", "make", "makes", "take", "takes",
    "day", "days", "week", "weeks", "year", "years", "today", "news", "report",
    "reports", "video", "photo", "photos", "watch", "just", "like", "know", "want",
    "need", "thing", "things", "good", "best", "way", "time", "look", "looks",
    "posted", "ago", "minutes", "reuters", "ap", "afp", "com", "update", "brief",
}
ALL_STOPWORDS = ENGLISH_STOP_WORDS | EXTRA_NEWS_STOPWORDS


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-\$\.%&']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenize_clean(text: str) -> list[str]:
    tokens = re.findall(r"\b[a-z]{3,}\b", normalize_text(text))
    return [t for t in tokens if t not in ALL_STOPWORDS]


def _extract_lda_scores(texts: list[str], labels: np.ndarray, n_classes: int, vocab: np.ndarray, X_all, seed: int) -> np.ndarray:
    """Per-class LDA topic weights weighted by class purity."""
    class_counts = np.zeros((n_classes, len(vocab)), dtype=np.float64)
    for c in range(n_classes):
        class_counts[c] = np.asarray(X_all[labels == c].sum(axis=0)).ravel()

    scores = np.zeros((n_classes, len(vocab)), dtype=np.float64)
    for c in range(n_classes):
        X_c = X_all[labels == c]
        if X_c.shape[0] == 0:
            continue
        lda = LatentDirichletAllocation(
            n_components=min(2, max(1, X_c.shape[0] // 5)),
            random_state=seed + c,
            learning_method="batch",
            max_iter=40,
        )
        lda.fit(X_c)
        topic_w = lda.components_.max(axis=0)
        in_c = class_counts[c]
        out_c = class_counts.sum(axis=0) - in_c
        purity = (in_c + 0.1) / (in_c + out_c + 0.5)
        scores[c] = topic_w * (purity ** 2)
    return scores


def _extract_tfidf_scores(texts: list[str], labels: np.ndarray, n_classes: int, vocab: np.ndarray, X_all) -> np.ndarray:
    """Class-level TF-IDF score weighted by class purity (discriminative term weighting)."""
    tf_vec = TfidfVectorizer(vocabulary=vocab, sublinear_tf=True, token_pattern=r"(?u)\b[a-z]{3,}\b")
    X_tf = tf_vec.fit_transform(texts)
    class_counts = np.zeros((n_classes, len(vocab)), dtype=np.float64)
    for c in range(n_classes):
        class_counts[c] = np.asarray(X_all[labels == c].sum(axis=0)).ravel()

    scores = np.zeros((n_classes, len(vocab)), dtype=np.float64)
    for c in range(n_classes):
        mean_tf = np.asarray(X_tf[labels == c].mean(axis=0)).ravel()
        in_c = class_counts[c]
        out_c = class_counts.sum(axis=0) - in_c
        purity = (in_c + 0.1) / (in_c + out_c + 0.5)
        scores[c] = mean_tf * (purity ** 2)
    return scores


def _extract_textrank_scores(
    texts: list[str], labels: np.ndarray, n_classes: int, vocab: np.ndarray, X_all, window: int = 3
) -> np.ndarray:
    """TextRank (PageRank over per-class word co-occurrence graph) weighted by class purity."""
    word_to_idx = {str(w): i for i, w in enumerate(vocab)}
    class_counts = np.zeros((n_classes, len(vocab)), dtype=np.float64)
    for c in range(n_classes):
        class_counts[c] = np.asarray(X_all[labels == c].sum(axis=0)).ravel()

    scores = np.zeros((n_classes, len(vocab)), dtype=np.float64)
    for c in range(n_classes):
        G = nx.Graph()
        for i, text in enumerate(texts):
            if labels[i] != c:
                continue
            toks = [t for t in _tokenize_clean(text) if t in word_to_idx]
            for t in toks:
                G.add_node(t)
            for pos in range(len(toks)):
                for nxt in range(pos + 1, min(len(toks), pos + window + 1)):
                    if toks[pos] != toks[nxt]:
                        w_prev = G[toks[pos]][toks[nxt]]["weight"] if G.has_edge(toks[pos], toks[nxt]) else 0.0
                        G.add_edge(toks[pos], toks[nxt], weight=w_prev + 1.0)
        if G.number_of_nodes() == 0:
            continue
        pr = nx.pagerank(G, weight="weight", max_iter=100) if G.number_of_edges() > 0 else {n: 1.0 / G.number_of_nodes() for n in G.nodes()}
        tr_vec = np.zeros(len(vocab), dtype=np.float64)
        for w, val in pr.items():
            if w in word_to_idx:
                tr_vec[word_to_idx[w]] = val
        in_c = class_counts[c]
        out_c = class_counts.sum(axis=0) - in_c
        purity = (in_c + 0.1) / (in_c + out_c + 0.5)
        scores[c] = tr_vec * (purity ** 2)
    return scores


def extract_knowledge(
    dev_df: pd.DataFrame,
    kb_df: pd.DataFrame,
    n_classes: int,
    extractor_name: str = "LDA",
    top_k_words: int = 15,
    seed: int = 42,
    use_kb_description: bool = True,
) -> dict:
    """
    Step 1: Knowledge Extraction.
    Extracts class-exclusive keywords using LDA, TF-IDF, or TextRank, builds
    strict-boundary regex rules, and computes Dev-KB cosine similarity stats for DSC.
    """
    texts = [normalize_text(t) for t in dev_df["text"]]
    labels = dev_df["label"].to_numpy()

    vec = CountVectorizer(
        stop_words=list(ALL_STOPWORDS),
        min_df=1,
        max_df=0.8,
        token_pattern=r"(?u)\b[a-z]{3,}\b",
    )
    X_all = vec.fit_transform(texts)
    vocab = np.array(vec.get_feature_names_out())

    if extractor_name == "LDA":
        score_mat = _extract_lda_scores(texts, labels, n_classes, vocab, X_all, seed)
    elif extractor_name == "TF-IDF":
        score_mat = _extract_tfidf_scores(texts, labels, n_classes, vocab, X_all)
    elif extractor_name == "TextRank":
        score_mat = _extract_textrank_scores(texts, labels, n_classes, vocab, X_all)
    else:
        raise ValueError(f"Unsupported extractor: {extractor_name}")

    # Enforce strict global exclusivity: each keyword assigned to at most ONE class
    class_counts = np.zeros((n_classes, len(vocab)), dtype=np.float64)
    for c in range(n_classes):
        class_counts[c] = np.asarray(X_all[labels == c].sum(axis=0)).ravel()

    keywords_by_class: dict[int, list[str]] = {c: [] for c in range(n_classes)}
    best_class_for_word = np.argmax(score_mat, axis=0)

    for c in range(n_classes):
        order = np.argsort(-score_mat[c])
        for idx in order:
            if best_class_for_word[idx] != c:
                continue
            in_c = class_counts[c, idx]
            out_c = class_counts[:, idx].sum() - in_c
            if in_c >= 1 and in_c > out_c:
                keywords_by_class[c].append(str(vocab[idx]))
            if len(keywords_by_class[c]) >= top_k_words:
                break

    # Build strict-boundary Regex stem rules (avoid short-stem false positives like open -> opens)
    regex_patterns_by_class: dict[int, list[str]] = {c: [] for c in range(n_classes)}
    for c, kws in keywords_by_class.items():
        for kw in kws:
            if len(kw) >= 6:
                root = kw[:-2] if kw.endswith(("ed", "es", "er", "ly")) else kw[:-1]
                root = root if len(root) >= 5 else kw
                regex_patterns_by_class[c].append(rf"\b{re.escape(root)}[a-z]{{0,4}}\b")
            else:
                # Short words: allow only standard plural/past suffix rather than arbitrary suffix
                regex_patterns_by_class[c].append(rf"\b{re.escape(kw)}(?:s|es|ed|ing)?\b")

    # Also add exclusive bigrams discovered in Dev for Regex source
    bi_vec = CountVectorizer(stop_words=list(ALL_STOPWORDS), ngram_range=(2, 2), min_df=1, token_pattern=r"(?u)\b[a-z]{3,}\b")
    try:
        X_bi = bi_vec.fit_transform(texts)
        bi_vocab = np.array(bi_vec.get_feature_names_out())
        bi_counts = np.zeros((n_classes, len(bi_vocab)), dtype=np.int32)
        for c in range(n_classes):
            bi_counts[c] = np.asarray(X_bi[labels == c].sum(axis=0)).ravel()
        for c in range(n_classes):
            excl = np.where((bi_counts[c] >= 2) & (bi_counts.sum(axis=0) == bi_counts[c]))[0]
            for idx in excl[:5]:
                w1, w2 = str(bi_vocab[idx]).split(" ", 1)
                regex_patterns_by_class[c].append(rf"\b{re.escape(w1)}\b(?:\s+\w+){{0,2}}\s+\b{re.escape(w2)}\b")
    except ValueError:
        pass

    # Compute Dev vs KB cosine similarity stats (Algorithm 1 Step 1)
    has_desc = "description" in kb_df.columns and use_kb_description
    kb_texts = (kb_df["text"] + " " + kb_df["description"]).tolist() if has_desc else kb_df["text"].tolist()
    kb_norm = [normalize_text(t) for t in kb_texts]
    kb_labels = kb_df["label"].to_numpy()

    sim_vec = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 1),
        min_df=1,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_kb = sim_vec.fit_transform(kb_norm)
    X_dev = sim_vec.transform(texts)
    dev_kb_sims = (X_dev @ X_kb.T).toarray()

    same_sims = []
    for i in range(len(dev_df)):
        mask = kb_labels == labels[i]
        row = dev_kb_sims[i][mask]
        non_self = row[row < 0.999]
        if len(non_self) > 0:
            same_sims.append(float(non_self.max()))
    q25 = float(np.percentile(same_sims, 25)) if same_sims else 0.12
    alpha_suggested = round(float(np.clip(q25 * 0.75, 0.06, 0.25)), 3)

    return {
        "extractor": extractor_name,
        "keywords": keywords_by_class,
        "regex_patterns": regex_patterns_by_class,
        "alpha_suggested": alpha_suggested,
        "alpha_stats": {
            "q25_dev_kb_sim": round(q25, 4),
            "median_dev_kb_sim": round(float(np.median(same_sims)), 4) if same_sims else 0.0,
            "mean_dev_kb_sim": round(float(np.mean(same_sims)), 4) if same_sims else 0.0,
            "max_dev_kb_sim": round(float(np.max(same_sims)), 4) if same_sims else 0.0,
        },
        "sim_vectorizer": sim_vec,
        "X_kb": X_kb,
        "kb_labels": kb_labels,
    }
