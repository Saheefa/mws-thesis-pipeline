"""Steps 2-5 of the MWS Pipeline: Labeling (L_nxm), Integration (L_nxk), DLR Training, Evaluation."""

import copy
import re
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from extractors import ABSTAIN, normalize_text


def _compile_class_patterns(keywords_by_class: dict[int, list[str]], regex_by_class: dict[int, list[str]]) -> dict:
    km_full = {}
    re_full = {}
    for c, kws in keywords_by_class.items():
        km_full[c] = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in kws) + r")\b") if kws else None
        pats = regex_by_class.get(c, [])
        re_full[c] = re.compile("|".join(f"(?:{p})" for p in pats)) if pats else None
    return {"km_full": km_full, "re_full": re_full}


def _apply_pattern_dict(norm_texts: list[str], pat_dict: dict[int, re.Pattern | None], n_classes: int) -> np.ndarray:
    """Assign class vote if matched (tie-broken by match count; abstain on 0 or exact tie)."""
    n = len(norm_texts)
    counts = np.zeros((n, n_classes), dtype=np.int32)
    for c, pat in pat_dict.items():
        if pat is None:
            continue
        counts[:, c] = [len(pat.findall(t)) for t in norm_texts]
    max_cnt = counts.max(axis=1)
    n_max = (counts == max_cnt[:, None]).sum(axis=1)
    votes = np.where((max_cnt > 0) & (n_max == 1), np.argmax(counts, axis=1), ABSTAIN)
    return votes.astype(np.int64)


def compute_imbalance_ratio(probs_or_onehot: np.ndarray) -> float:
    """Paper Section 4 Imbalance Ratio (IR = max class mass / min class mass)."""
    col_sums = probs_or_onehot.sum(axis=0)
    min_s = max(float(col_sums.min()), 1e-6)
    return round(float(col_sums.max() / min_s), 3)


def run_step2_labeling(
    texts: list[str],
    knowledge: dict,
    n_classes: int,
    alpha: float,
    batch_size: int = 2000,
) -> dict:
    """
    Step 2: Data Labeling -> Discrete Labels Matrix L_{n x 3}.
    Exact 3 weak supervision sources matching Proposal Eq. (2) & Chen et al. (2022):
      1. Keyword Matching (KM)
      2. Regular Expressions (RE)
      3. Distant Supervision Clustering (DSC, Algorithm 1: max cos(x_i, KB_j) >= alpha)
    """
    t0 = time.time()
    norm_texts = [normalize_text(t) for t in texts]
    compiled = _compile_class_patterns(knowledge["keywords"], knowledge["regex_patterns"])

    col_km = _apply_pattern_dict(norm_texts, compiled["km_full"], n_classes)
    col_re = _apply_pattern_dict(norm_texts, compiled["re_full"], n_classes)

    # Vectorized sparse TF-IDF cosine similarity for DSC (Algorithm 1 Steps 2-3)
    X_q = knowledge["sim_vectorizer"].transform(norm_texts)
    X_kb = knowledge["X_kb"]
    kb_labels = knowledge["kb_labels"]

    n = len(norm_texts)
    col_dsc = np.full(n, ABSTAIN, dtype=np.int64)
    best_sims = np.zeros(n, dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sim_block = (X_q[start:end] @ X_kb.T).toarray()
        idx_max = np.argmax(sim_block, axis=1)
        r_idx = np.arange(end - start)
        max_s = sim_block[r_idx, idx_max]
        best_sims[start:end] = max_s
        col_dsc[start:end] = np.where(max_s >= alpha, kb_labels[idx_max], ABSTAIN)

    source_names = ["Keyword (KM)", "Regex (RE)", f"Distant (DSC, α={alpha:.2f})"]
    L = np.column_stack([col_km, col_re, col_dsc])

    # Summary stats per source
    source_stats = []
    for j, sname in enumerate(source_names):
        cov = float((L[:, j] != ABSTAIN).mean())
        source_stats.append({"Source": sname, "Coverage (%)": round(cov * 100, 2), "Labeled Count": int((L[:, j] != ABSTAIN).sum())})

    overall_cov = float((L != ABSTAIN).any(axis=1).mean())
    return {
        "L": L,
        "source_names": source_names,
        "source_stats": source_stats,
        "overall_coverage": round(overall_cov, 4),
        "compiled": compiled,
        "best_sims": best_sims,
        "elapsed": round(time.time() - t0, 2),
    }


class ConditionalIndependentLabelModel(nn.Module):
    """Section 4 / Snorkel-family Conditional Independent Generative Label Model."""

    def __init__(self, n_lfs: int, n_classes: int, l2_reg: float = 1e-3):
        super().__init__()
        self.n_lfs = n_lfs
        self.n_classes = n_classes
        self.l2_reg = l2_reg
        self.w_acc = nn.Parameter(torch.full((n_lfs,), 1.0))
        self.w_prop = nn.Parameter(torch.zeros(n_lfs))
        self.class_logits = nn.Parameter(torch.zeros(n_classes))

    def _log_joint(self, L_t: torch.Tensor) -> torch.Tensor:
        non_abstain = (L_t != ABSTAIN).float()
        prop_score = (non_abstain @ self.w_prop).unsqueeze(1)
        classes = torch.arange(self.n_classes, device=L_t.device).view(1, self.n_classes, 1)
        L_exp = L_t.unsqueeze(1)
        agree = (L_exp == classes).float()
        disagree = ((L_exp != ABSTAIN) & (L_exp != classes)).float()
        acc_feat = agree - disagree / max(1, self.n_classes - 1)
        acc_score = torch.einsum("bkm,m->bk", acc_feat, self.w_acc)
        return self.class_logits.unsqueeze(0) + prop_score + acc_score

    def fit(self, L: np.ndarray, epochs: int = 50, lr: float = 0.08, batch_size: int = 16384, seed: int = 42) -> "ConditionalIndependentLabelModel":
        torch.manual_seed(seed)
        covered = (L != ABSTAIN).any(axis=1)
        L_cov = torch.tensor(L[covered], dtype=torch.long)
        if len(L_cov) == 0:
            return self
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        n = len(L_cov)
        for _ in range(epochs):
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                batch = L_cov[perm[start : start + batch_size]]
                lj = self._log_joint(batch)
                nll = -torch.logsumexp(lj, dim=1).mean()
                reg = self.l2_reg * (self.w_acc.pow(2).sum() + self.w_prop.pow(2).sum() + 0.1 * self.class_logits.pow(2).sum())
                loss = nll + reg
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    self.w_acc.clamp_(min=-2.0, max=6.0)
        return self

    @torch.no_grad()
    def predict_proba(self, L: np.ndarray, batch_size: int = 16384) -> tuple[np.ndarray, np.ndarray]:
        n = len(L)
        covered = (L != ABSTAIN).any(axis=1)
        probs = np.full((n, self.n_classes), 1.0 / self.n_classes, dtype=np.float64)
        L_t = torch.tensor(L, dtype=torch.long)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            mask = covered[start:end]
            if not np.any(mask):
                continue
            lj = self._log_joint(L_t[start:end][mask])
            probs[start:end][mask] = torch.softmax(lj, dim=1).cpu().numpy()
        return probs, covered


def run_step3_integration(
    L: np.ndarray,
    source_names: list[str],
    n_classes: int,
    seed: int = 42,
) -> dict:
    """Step 3: Labels Integrating -> Probabilistic Labels Matrix L_{n x k}."""
    t0 = time.time()
    lm = ConditionalIndependentLabelModel(n_lfs=L.shape[1], n_classes=n_classes, l2_reg=1e-3)
    lm.fit(L, epochs=50, lr=0.08, seed=seed)
    probs, covered = lm.predict_proba(L)

    # Compare Imbalance Ratio (Discrete argmax vs Probabilistic labels, Section 4)
    cov_probs = probs[covered] if np.any(covered) else probs
    disc_onehot = np.zeros_like(cov_probs)
    disc_onehot[np.arange(len(cov_probs)), np.argmax(cov_probs, axis=1)] = 1.0
    ir_discrete = compute_imbalance_ratio(disc_onehot)
    ir_prob = compute_imbalance_ratio(cov_probs)

    w_acc = lm.w_acc.detach().cpu().numpy()
    w_prop = lm.w_prop.detach().cpu().numpy()
    weights_table = [
        {"Source": sname, "Reliability Weight (w_acc)": round(float(wa), 3), "Propensity (w_prop)": round(float(wp), 3)}
        for sname, wa, wp in zip(source_names, w_acc, w_prop)
    ]

    return {
        "probs": probs,
        "covered": covered,
        "weights_table": weights_table,
        "ir_discrete": ir_discrete,
        "ir_probabilistic": ir_prob,
        "mean_soft_prior": cov_probs.mean(axis=0),
        "elapsed": round(time.time() - t0, 2),
    }


class DeepLogisticRegression(nn.Module):
    """BoW/N-gram fully connected neural network with softmax & soft cross-entropy (DLR, Sec 6.1)."""

    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        if hidden_dim > 0:
            self.emb = nn.EmbeddingBag(input_dim, hidden_dim, mode="sum")
            self.bias1 = nn.Parameter(torch.zeros(hidden_dim))
            self.act = nn.ReLU()
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden_dim, num_classes)
        else:
            self.emb = nn.EmbeddingBag(input_dim, num_classes, mode="sum")
            self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, indices: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        if self.hidden_dim > 0:
            return self.head(self.drop(self.act(self.emb(indices, offsets) + self.bias1)))
        return self.emb(indices, offsets) + self.bias


def _csr_to_bag(csr_mat) -> tuple[torch.Tensor, torch.Tensor]:
    csr = csr_mat.tocsr()
    return torch.tensor(csr.indices, dtype=torch.long), torch.tensor(csr.indptr[:-1], dtype=torch.long)


def run_step4_training(
    train_texts: list[str],
    probs: np.ndarray,
    covered: np.ndarray,
    valid_texts: list[str],
    valid_labels: np.ndarray,
    n_classes: int,
    hidden_dim: int = 64,
    epochs: int = 20,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 512,
    seed: int = 42,
) -> dict:
    """Step 4: Model Training (DLR classifier c on probabilistic labels)."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cov_titles = [train_texts[i] for i in range(len(train_texts)) if covered[i]]
    cov_targets = probs[covered]

    vec = CountVectorizer(
        preprocessor=normalize_text,
        ngram_range=(1, 2),
        min_df=2 if len(cov_titles) >= 1000 else 1,
        max_features=25000,
        binary=True,
    )
    X_train = vec.fit_transform(cov_titles).tocsr()
    X_val = vec.transform(valid_texts).tocsr()

    n_train, d = X_train.shape
    model = DeepLogisticRegression(input_dim=d, num_classes=n_classes, hidden_dim=hidden_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    y_tensor = torch.tensor(cov_targets, dtype=torch.float32)
    val_idx, val_off = _csr_to_bag(X_val)

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n_train)
        ep_losses = []
        for start in range(0, n_train, batch_size):
            b_idx = perm[start : start + batch_size]
            xb_i, xb_o = _csr_to_bag(X_train[b_idx])
            yb = y_tensor[b_idx]
            logits = model(xb_i, xb_o)
            log_probs = torch.log_softmax(logits, dim=1)
            loss = -(yb * log_probs).sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_preds = model(val_idx, val_off).argmax(dim=1).numpy()
        _, _, val_f1, _ = precision_recall_fscore_support(valid_labels, val_preds, average="macro", zero_division=0)
        history.append({"epoch": ep, "loss": round(float(np.mean(ep_losses)), 4), "valid_macro_f1": round(float(val_f1), 4)})
        if val_f1 > best_val_f1:
            best_val_f1 = float(val_f1)
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "vectorizer": vec,
        "history": history,
        "best_valid_f1": round(best_val_f1, 4),
        "vocab_size": d,
        "n_train_covered": n_train,
        "elapsed": round(time.time() - t0, 2),
    }


def run_step5_evaluation(
    model_bundle: dict,
    test_texts: list[str],
    test_labels: np.ndarray,
    class_names: list[str],
    prior_adjust: np.ndarray | None = None,
) -> dict:
    """Step 5: Model Evaluation -> Confusion Matrix M1, overall & per-class metrics."""
    vec = model_bundle["vectorizer"]
    model = model_bundle["model"]
    X_test = vec.transform(test_texts).tocsr()
    t_idx, t_off = _csr_to_bag(X_test)
    with torch.no_grad():
        probs = torch.softmax(model(t_idx, t_off), dim=1).numpy()
    if prior_adjust is not None:
        probs = probs / np.clip(prior_adjust[None, :], 1e-4, 1.0)
        probs = probs / probs.sum(axis=1, keepdims=True)

    preds = np.argmax(probs, axis=1)
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(test_labels, preds, average="macro", zero_division=0)
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(test_labels, preds, average="weighted", zero_division=0)
    acc = accuracy_score(test_labels, preds)

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(test_labels, preds, average=None, zero_division=0)
    per_class = [
        {
            "Class": cname,
            "Precision": round(float(p_cls[i]), 4),
            "Recall": round(float(r_cls[i]), 4),
            "F1-Score": round(float(f1_cls[i]), 4),
            "Support": int(sup_cls[i]),
        }
        for i, cname in enumerate(class_names)
    ]

    cm = confusion_matrix(test_labels, preds, labels=list(range(len(class_names))))
    return {
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(p_mac), 4),
        "macro_recall": round(float(r_mac), 4),
        "macro_f1": round(float(f1_mac), 4),
        "weighted_f1": round(float(f1_wt), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "preds": preds,
    }


def run_hand_baselines(
    dev_texts: list[str],
    dev_labels: np.ndarray,
    test_texts: list[str],
    test_labels: np.ndarray,
) -> list[dict]:
    """Paper HAND baseline (LR, NB, SVM trained only on small hand-labeled Dev)."""
    vec = CountVectorizer(preprocessor=normalize_text, ngram_range=(1, 2), min_df=1, binary=True)
    X_dev = vec.fit_transform(dev_texts)
    X_te = vec.transform(test_texts)
    rows = []
    for name, clf in [
        ("HAND - Logistic Regression (LR)", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ("HAND - Naive Bayes (NB)", MultinomialNB(alpha=1.0)),
        ("HAND - Support Vector Machine (SVM)", LinearSVC(C=0.5, max_iter=2000, random_state=42)),
    ]:
        clf.fit(X_dev, dev_labels)
        preds = clf.predict(X_te)
        p, r, f1, _ = precision_recall_fscore_support(test_labels, preds, average="macro", zero_division=0)
        acc = accuracy_score(test_labels, preds)
        rows.append({
            "Model": name,
            "Precision": round(float(p), 4),
            "Recall": round(float(r), 4),
            "Macro-F1": round(float(f1), 4),
            "Accuracy": round(float(acc), 4),
        })
    return rows


def explain_single_headline(
    headline: str,
    knowledge: dict,
    step2_bundle: dict,
    model_bundle: dict,
    class_names: list[str],
    alpha: float,
    prior_adjust: np.ndarray | None = None,
) -> dict:
    """Predict & explain a single short text across Step 1-4 (including token contributions)."""
    norm = normalize_text(headline)
    n_classes = len(class_names)
    compiled = step2_bundle["compiled"]

    km_vote = int(_apply_pattern_dict([norm], compiled["km_full"], n_classes)[0])
    re_vote = int(_apply_pattern_dict([norm], compiled["re_full"], n_classes)[0])

    # DSC vote
    X_q = knowledge["sim_vectorizer"].transform([norm])
    sims = (X_q @ knowledge["X_kb"].T).toarray().ravel()
    best_idx = int(np.argmax(sims))
    best_sim = float(sims[best_idx])
    dsc_vote = int(knowledge["kb_labels"][best_idx]) if best_sim >= alpha else ABSTAIN

    # Matched keywords
    matched_kws = {}
    for c, kws in knowledge["keywords"].items():
        hits = [kw for kw in kws if re.search(rf"\b{re.escape(kw)}\b", norm)]
        if hits:
            matched_kws[class_names[c]] = hits

    # Classifier prediction
    vec = model_bundle["vectorizer"]
    model = model_bundle["model"]
    X_h = vec.transform([headline]).tocsr()
    h_idx, h_off = _csr_to_bag(X_h)
    with torch.no_grad():
        base_logits = model(h_idx, h_off)
        probs = torch.softmax(base_logits, dim=1).numpy().ravel()
        if prior_adjust is not None:
            probs = probs / np.clip(prior_adjust, 1e-4, 1.0)
            probs = probs / probs.sum()
    pred_cls = int(np.argmax(probs))

    # Leave-one-out token contribution for predicted class (works for both linear & hidden MLP!)
    vocab = vec.get_feature_names_out()
    present_indices = X_h.indices.tolist()
    token_contribs = []
    if present_indices:
        base_prob_pred = float(probs[pred_cls])
        for tok_idx in present_indices:
            rem = [j for j in present_indices if j != tok_idx]
            if rem:
                ri = torch.tensor(rem, dtype=torch.long)
                ro = torch.tensor([0], dtype=torch.long)
                with torch.no_grad():
                    p_without = torch.softmax(model(ri, ro), dim=1).numpy().ravel()
            else:
                with torch.no_grad():
                    # Empty input -> bias only
                    if model.hidden_dim > 0:
                        p_without = torch.softmax(model.head(model.act(model.bias1.unsqueeze(0))), dim=1).numpy().ravel()
                    else:
                        p_without = torch.softmax(model.bias.unsqueeze(0), dim=1).numpy().ravel()
            if prior_adjust is not None:
                p_without = p_without / np.clip(prior_adjust, 1e-4, 1.0)
                p_without = p_without / p_without.sum()
            delta = base_prob_pred - float(p_without[pred_cls])
            token_contribs.append({"token": str(vocab[tok_idx]), "contribution": round(delta, 4)})
        token_contribs.sort(key=lambda x: abs(x["contribution"]), reverse=True)

    return {
        "pred_class": class_names[pred_cls],
        "probs": {class_names[i]: round(float(probs[i]), 4) for i in range(n_classes)},
        "votes": {
            "Keyword Matching (KM)": class_names[km_vote] if km_vote != ABSTAIN else "Abstain",
            "Regular Expressions (RE)": class_names[re_vote] if re_vote != ABSTAIN else "Abstain",
            f"Distant Supervision (DSC, sim={best_sim:.3f})": class_names[dsc_vote] if dsc_vote != ABSTAIN else "Abstain",
        },
        "matched_keywords": matched_kws,
        "token_contributions": token_contribs[:12],
    }
