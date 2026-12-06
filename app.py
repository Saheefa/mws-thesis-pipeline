"""Interactive 5-Step Multiple Weak Supervision (MWS) Streamlit App matching Chen et al. (2022) Fig. 3."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_loader import load_dataset_splits
from diagram import render_pipeline_diagram
from extractors import ABSTAIN, extract_knowledge
from mws_pipeline import (
    explain_single_headline,
    run_hand_baselines,
    run_step2_labeling,
    run_step3_integration,
    run_step4_training,
    run_step5_evaluation,
)

st.set_page_config(
    page_title="MWS Pipeline — Short Text Classification",
    layout="wide",
)

st.markdown(
    """
<style>
  .block-container { padding-top: 1.8rem; padding-bottom: 2rem; }
  h1, h2, h3 { color: #0f172a; font-weight: 700; letter-spacing: -0.01em; }
  [data-testid="stMetric"] {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 10px 14px;
  }
  [data-testid="stSidebar"] {
    background-color: #f8fafc;
    border-right: 1px solid #e2e8f0;
  }
</style>
""",
    unsafe_allow_html=True,
)

PRESET_HEADLINES = {
    "AG News (Base Paper)": [
        "(type your own)",
        "Oil prices surge past $50 a barrel amid Middle East supply fears",
        "Yankees defeat Red Sox in dramatic extra-inning playoff clash",
        "Microsoft launches next-generation security patch for Windows servers",
        "United Nations Security Council debates new sanctions after summit",
    ],
    "Clickbait": [
        "(type your own)",
        "17 Shocking Secrets Doctors Do Not Want You To Know",
        "You Won't Believe What This Golden Retriever Did Next",
        "Central bank raises benchmark interest rate by 25 basis points",
        "Senate passes annual infrastructure budget after marathon debate",
    ],
    "HuffPost (Dynamic)": [
        "(type your own)",
        "Obama signs new healthcare bill after Senate vote",
        "Apple shares fall after new product launch",
        "Spring break trip ends in arrest",
        "Chef opens new restaurant after lawsuit",
        "Mom shares workout routine after baby",
    ],
}

DEFAULT_M0 = {
    "AG News (Base Paper)": 0.70,
    "Clickbait": 0.80,
    "HuffPost (Dynamic)": 0.33,
}


@st.cache_data(show_spinner=False)
def cached_load_splits(dataset_name: str, train_scale: str, huff_k: int, dev_pc: int | None, seed: int) -> dict:
    return load_dataset_splits(
        dataset_name=dataset_name,
        train_scale=train_scale,
        huff_num_classes=huff_k,
        dev_per_class=dev_pc,
        seed=seed,
    )


@st.cache_data(show_spinner=False)
def cached_step1(dataset_name: str, train_scale: str, huff_k: int, dev_pc: int | None, seed: int, extractor: str, top_k: int) -> dict:
    bundle = cached_load_splits(dataset_name, train_scale, huff_k, dev_pc, seed)
    return extract_knowledge(
        bundle["dev"],
        bundle["kb"],
        n_classes=len(bundle["class_names"]),
        extractor_name=extractor,
        top_k_words=top_k,
        seed=seed,
    )


@st.cache_data(show_spinner=False)
def cached_step2_step3(
    dataset_name: str, train_scale: str, huff_k: int, dev_pc: int | None, seed: int, extractor: str, top_k: int, alpha: float, _m_voters: int = 3
) -> tuple[dict, dict]:
    bundle = cached_load_splits(dataset_name, train_scale, huff_k, dev_pc, seed)
    know = cached_step1(dataset_name, train_scale, huff_k, dev_pc, seed, extractor, top_k)
    n_classes = len(bundle["class_names"])
    s2 = run_step2_labeling(bundle["train"]["text"].tolist(), know, n_classes=n_classes, alpha=alpha)
    s3 = run_step3_integration(s2["L"], s2["source_names"], n_classes=n_classes, seed=seed)
    return s2, s3


@st.cache_resource(show_spinner=False)
def cached_step4_step5(
    dataset_name: str,
    train_scale: str,
    huff_k: int,
    dev_pc: int | None,
    seed: int,
    extractor: str,
    top_k: int,
    alpha: float,
    epochs: int,
    _m_voters: int = 3,
) -> tuple[dict, dict]:
    bundle = cached_load_splits(dataset_name, train_scale, huff_k, dev_pc, seed)
    s2, s3 = cached_step2_step3(dataset_name, train_scale, huff_k, dev_pc, seed, extractor, top_k, alpha)
    n_classes = len(bundle["class_names"])
    s4 = run_step4_training(
        bundle["train"]["text"].tolist(),
        s3["probs"],
        s3["covered"],
        bundle["valid"]["text"].tolist(),
        bundle["valid"]["label"].to_numpy(),
        n_classes=n_classes,
        epochs=epochs,
        seed=seed,
    )
    s5 = run_step5_evaluation(
        s4,
        bundle["test"]["text"].tolist(),
        bundle["test"]["label"].to_numpy(),
        bundle["class_names"],
    )
    return s4, s5


@st.cache_data(show_spinner=False)
def cached_hand_baselines(dataset_name: str, train_scale: str, huff_k: int, dev_pc: int | None, seed: int) -> list[dict]:
    bundle = cached_load_splits(dataset_name, train_scale, huff_k, dev_pc, seed)
    return run_hand_baselines(
        bundle["dev"]["text"].tolist(),
        bundle["dev"]["label"].to_numpy(),
        bundle["test"]["text"].tolist(),
        bundle["test"]["label"].to_numpy(),
    )


def main() -> None:
    if "run_history" not in st.session_state:
        st.session_state["run_history"] = []

    st.title("Multiple Weak Supervision (MWS) — Interactive Pipeline")
    st.caption(
        "Faithful 5-step implementation of Chen, Xiu & Ding (2022) across AG News, Clickbait, and dynamic HuffPost "
        "with selectable knowledge extractors (LDA, TF-IDF, TextRank)."
    )

    # ---------------- Sidebar Configuration ----------------
    with st.sidebar:
        st.header("Pipeline Controls")
        dataset_name = st.selectbox(
            "1. Select Dataset",
            ["AG News (Base Paper)", "Clickbait", "HuffPost (Dynamic)"],
            index=2,
        )
        train_scale = st.selectbox(
            "2. Unlabeled Train Scale",
            ["Small (2,000)", "Medium (15,000)", "Large (Paper / Full)"],
            index=1,
        )

        huff_k = 10
        dev_pc = None
        if dataset_name == "HuffPost (Dynamic)":
            huff_k = st.slider("HuffPost Categories (K)", min_value=2, max_value=15, value=10, step=1)
            dev_pc = st.slider("Dev Samples per Class", min_value=20, max_value=80, value=40, step=10)
        elif dataset_name == "AG News (Base Paper)":
            dev_pc = st.slider("Dev Samples per Class (Paper=25 -> 100)", min_value=15, max_value=50, value=25, step=5)
        else:
            dev_pc = st.slider("Dev Samples per Class", min_value=25, max_value=100, value=50, step=25)

        extractor_name = st.selectbox(
            "3. Knowledge Extractor (Step 1)",
            ["LDA", "TF-IDF", "TextRank"],
            index=0,
        )
        top_k = st.slider("Top-K Keywords per Class", min_value=8, max_value=25, value=15, step=1)
        seed = st.selectbox("Random Seed", [42, 43, 44, 45, 46], index=0)

        # Load splits & Step 1 immediately so suggested alpha is known before Step 2-5
        with st.spinner("Preparing dataset & Step 1 knowledge..."):
            bundle = cached_load_splits(dataset_name, train_scale, huff_k, dev_pc, seed)
            know = cached_step1(dataset_name, train_scale, huff_k, dev_pc, seed, extractor_name, top_k)

        st.divider()
        st.subheader("DSC Threshold & Eval Gate")
        use_suggested_alpha = st.checkbox("Use Dev-KB Reference α", value=True)
        if use_suggested_alpha:
            alpha = know["alpha_suggested"]
            st.info(f"Reference α = **{alpha:.3f}** (from Dev-KB cosine)")
        else:
            alpha = st.slider("Manual Threshold (α)", min_value=0.05, max_value=0.35, value=float(know["alpha_suggested"]), step=0.01)

        m0_target = st.slider(
            "Target M0 (Macro-F1 Gate)",
            min_value=0.20,
            max_value=0.95,
            value=float(DEFAULT_M0[dataset_name]),
            step=0.01,
        )
        epochs = st.slider("DLR Training Epochs (Step 4)", min_value=10, max_value=30, value=20, step=5)
        include_hand = st.checkbox("Compute HAND Baselines (LR / NB / SVM)", value=True)
        run_btn = st.button("▶ Run Pipeline (Steps 1 → 5)", type="primary", use_container_width=True)

    # ---------------- Execute Pipeline ----------------
    with st.spinner("Running Steps 2 → 5 (Data Labeling, Integration, DLR Training, Evaluation)..."):
        s2, s3 = cached_step2_step3(dataset_name, train_scale, huff_k, dev_pc, seed, extractor_name, top_k, alpha)
        s4, s5 = cached_step4_step5(dataset_name, train_scale, huff_k, dev_pc, seed, extractor_name, top_k, alpha, epochs)
        hand_rows = cached_hand_baselines(dataset_name, train_scale, huff_k, dev_pc, seed) if include_hand else []

    class_names = bundle["class_names"]
    n_classes = len(class_names)

    # Record run in Iteration History when user explicitly clicks Run or on first load
    run_sig = (dataset_name, train_scale, huff_k, dev_pc, extractor_name, top_k, round(alpha, 3), seed, epochs)
    if run_btn or st.session_state.get("last_sig") != run_sig:
        st.session_state["last_sig"] = run_sig
        st.session_state["run_history"].append({
            "Iter": len(st.session_state["run_history"]) + 1,
            "Dataset": dataset_name,
            "Scale": f"{len(bundle['train']):,}",
            "Classes": n_classes,
            "Extractor": extractor_name,
            "α": round(alpha, 3),
            "Coverage": f"{s2['overall_coverage']*100:.1f}%",
            "M1 (Macro-F1)": s5["macro_f1"],
            "Accuracy": s5["accuracy"],
            "Status": "Optimal C (M1 >= M0)" if s5["macro_f1"] >= m0_target else "Back to Step 1 (M1 < M0)",
        })

    # ---------------- Top Live Fig. 3 Pipeline Diagram ----------------
    total_kws = sum(len(v) for v in know["keywords"].values())
    total_rx = sum(len(v) for v in know["regex_patterns"].values())
    badges = {
        "dev": f"{len(bundle['dev']):,} labeled titles ({n_classes} classes)",
        "kb": f"{len(bundle['kb']):,} reference docs",
        "step1": f"Extractor: {extractor_name} | {top_k} kw/class",
        "out1": f"{total_kws} keywords, {total_rx} regexes, α = {alpha:.3f}",
        "step2": f"Labeled {len(bundle['train']):,} unlabeled Train titles ({s2['elapsed']}s)",
        "out2": f"Shape ({len(bundle['train']):,} × {s2['L'].shape[1]}), Coverage = {s2['overall_coverage']*100:.1f}%",
        "step3": f"Conditional Independent Model ({s3['elapsed']}s)",
        "out3": f"Shape ({len(bundle['train']):,} × {n_classes}), Imbalance Ratio: {s3['ir_discrete']} → {s3['ir_probabilistic']}",
        "step4": f"DLR trained on {s4['n_train_covered']:,} samples ({s4['elapsed']}s)",
        "out4": f"Vocab {s4['vocab_size']:,} | Best Valid Macro-F1 = {s4['best_valid_f1']:.4f}",
        "step5": f"Evaluated on {len(bundle['test']):,} Test titles | Accuracy = {s5['accuracy']:.4f}",
    }
    st.html(
        render_pipeline_diagram(active_step=5, m1_score=s5["macro_f1"], m0_target=m0_target, step_badges=badges)
    )

    # ---------------- Main Tabs ----------------
    tab_steps, tab_live, tab_compare = st.tabs([
        "1. Pipeline Steps (Dev → Step 5)",
        "2. Live Classifier Tester (Optimal Model C)",
        "3. Extractor Comparison (LDA vs TF-IDF vs TextRank)",
    ])

    # ==================== TAB 1: ALL 5 STEPS VISIBLE ====================
    with tab_steps:
        # Inputs: Dev & KB
        with st.expander(f"Inputs — Small-Scale Hand-Labeled Dev ({len(bundle['dev']):,}) & Knowledge Base KB ({len(bundle['kb']):,})", expanded=False):
            c1, c2, c3 = st.columns([1.2, 1.2, 1.6])
            with c1:
                st.metric("Dev Size (Labeled)", f"{len(bundle['dev']):,}")
                st.metric("Train Size (Unlabeled)", f"{len(bundle['train']):,}")
            with c2:
                st.metric("KB Reference Size", f"{len(bundle['kb']):,}")
                st.metric("Test Size (Held-out)", f"{len(bundle['test']):,}")
            with c3:
                tr_counts = bundle["train"]["label"].value_counts().sort_index()
                dist_df = pd.DataFrame({
                    "Category": [class_names[i] for i in tr_counts.index],
                    "Train Samples": tr_counts.values,
                })
                fig_dist = px.bar(dist_df, x="Train Samples", y="Category", orientation="h", height=240, title="Train Class Distribution", template="plotly_white")
                fig_dist.update_layout(margin=dict(l=10, r=10, t=36, b=10), yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig_dist, use_container_width=True)
            st.dataframe(
                bundle["dev"][["text", "label"]].assign(Category=lambda d: d["label"].map(lambda x: class_names[x])).head(8)[["text", "Category"]],
                use_container_width=True,
                hide_index=True,
            )

        # Step 1: Knowledge Extraction
        with st.expander(f"Step 1: Knowledge Extraction ({extractor_name}) — {total_kws} Keywords, {total_rx} Regexes, α = {alpha:.3f}", expanded=True):
            kw_rows = [
                {
                    "Class": class_names[c],
                    "Count": len(know["keywords"][c]),
                    "Extracted Keywords": ", ".join(know["keywords"][c]),
                    "Sample Regex Rules": " | ".join(know["regex_patterns"][c][:3]),
                }
                for c in range(n_classes)
            ]
            st.dataframe(pd.DataFrame(kw_rows), use_container_width=True, hide_index=True)
            st.caption(f"Dev–KB Similarity Stats: {know['alpha_stats']} | Active Similarity Threshold α = {alpha:.3f}")

        # Step 2: Data Labeling -> Discrete Matrix L_{n x m}
        with st.expander(f"Step 2: Data Labeling — Discrete Labels Matrix L_({len(bundle['train']):,} × {s2['L'].shape[1]}) | Coverage = {s2['overall_coverage']*100:.1f}%", expanded=True):
            col_a, col_b = st.columns([1.1, 1.9])
            with col_a:
                st.markdown("**Per-Source Weak Supervision Coverage**")
                st.dataframe(pd.DataFrame(s2["source_stats"]), use_container_width=True, hide_index=True)
            with col_b:
                st.markdown("**Sample Rows of Discrete Labels Matrix $L_{n \\times m}$** (first 12 Train titles)")
                L_preview = s2["L"][:12]
                preview_dict = {"Short Text (Train)": bundle["train"]["text"].iloc[:12].tolist()}
                for j, sname in enumerate(s2["source_names"]):
                    preview_dict[sname] = [class_names[v] if v != ABSTAIN else "Abstain" for v in L_preview[:, j]]
                st.dataframe(pd.DataFrame(preview_dict), use_container_width=True, hide_index=True)

        # Step 3: Labels Integrating -> Probabilistic Matrix L_{n x k}
        with st.expander(f"Step 3: Labels Integrating — Probabilistic Labels Matrix L_({len(bundle['train']):,} × {n_classes}) | IR: {s3['ir_discrete']} → {s3['ir_probabilistic']}", expanded=True):
            m1, m2, m3 = st.columns(3)
            m1.metric("Discrete Imbalance Ratio (IR)", f"{s3['ir_discrete']}")
            m2.metric("Probabilistic Imbalance Ratio (IR)", f"{s3['ir_probabilistic']}", delta=f"{s3['ir_probabilistic'] - s3['ir_discrete']:+.3f}")
            m3.metric("Covered Train Samples", f"{int(s3['covered'].sum()):,} / {len(bundle['train']):,}")

            c_left, c_right = st.columns([1.0, 1.8])
            with c_left:
                st.markdown("**Learned Conditional Independent Weights**")
                st.dataframe(pd.DataFrame(s3["weights_table"]), use_container_width=True, hide_index=True)
            with c_right:
                st.markdown("**Sample Rows of Probabilistic Labels Matrix $L_{n \\times k}$**")
                p_df = pd.DataFrame(np.round(s3["probs"][:12], 3), columns=class_names)
                p_df.insert(0, "Short Text (Train)", bundle["train"]["text"].iloc[:12].tolist())
                st.dataframe(p_df, use_container_width=True, hide_index=True)

        # Step 4: Model Training -> Classifier c
        with st.expander(f"Step 4: Model Training (DLR) — Vocab {s4['vocab_size']:,} | Best Valid Macro-F1 = {s4['best_valid_f1']:.4f}", expanded=True):
            hist_df = pd.DataFrame(s4["history"])
            c_loss, c_f1 = st.columns(2)
            with c_loss:
                fig_l = px.line(hist_df, x="epoch", y="loss", title="Training Soft Cross-Entropy Loss", height=250, template="plotly_white")
                st.plotly_chart(fig_l, use_container_width=True)
            with c_f1:
                fig_f = px.line(hist_df, x="epoch", y="valid_macro_f1", title="Validation Macro-F1 by Epoch", height=250, template="plotly_white")
                st.plotly_chart(fig_f, use_container_width=True)

        # Step 5: Model Evaluation -> Confusion Matrix M1 & Feedback Gate
        st.subheader("Step 5: Model Evaluation (Confusion Matrix M1 & Decision Gate)")
        k1, k2, k3 = st.columns(3)
        k1.metric("Macro-F1 (M1)", f"{s5['macro_f1']:.4f}")
        k2.metric("Macro Precision", f"{s5['macro_precision']:.4f}")
        k3.metric("Macro Recall", f"{s5['macro_recall']:.4f}")
        k4, k5, _ = st.columns(3)
        k4.metric("Accuracy", f"{s5['accuracy']:.4f}")
        k5.metric("Weighted-F1", f"{s5['weighted_f1']:.4f}")

        if s5["macro_f1"] >= m0_target:
            st.success(f"**M1 ({s5['macro_f1']:.4f}) ≥ M0 ({m0_target:.2f})** — Condition satisfied! Classifier *c* is promoted to **Optimal Model (Classifier C)**.")
        else:
            st.warning(
                f"**M1 ({s5['macro_f1']:.4f}) < M0 ({m0_target:.2f})** — **Back to Step 1**: Try switching the Knowledge Extractor (`LDA` / `TF-IDF` / `TextRank`), "
                "adjusting Top-K Keywords, increasing Dev samples, or tuning Similarity Threshold α in the sidebar, then click **Run Pipeline**."
            )

        cm = s5["confusion_matrix"]
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fig_cm = px.imshow(
            np.round(cm_norm * 100, 1),
            x=class_names,
            y=class_names,
            text_auto=True,
            color_continuous_scale="Blues",
            title="Confusion Matrix M1 (%)",
            labels=dict(x="Predicted", y="True", color="%"),
        )
        fig_cm.update_layout(height=460, margin=dict(l=10, r=10, t=48, b=10), template="plotly_white")
        st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

        st.markdown("**Per-Class Test Metrics**")
        st.table(pd.DataFrame(s5["per_class"]).set_index("Class"))
        if hand_rows:
            st.markdown("**Paper HAND Baselines (Trained on Dev Only)**")
            st.table(pd.DataFrame(hand_rows).set_index("Model"))

        if st.session_state["run_history"]:
            st.markdown("**Step 5 → Step 1 Iteration History**")
            st.dataframe(pd.DataFrame(st.session_state["run_history"]), use_container_width=True, hide_index=True)

    # ==================== TAB 2: LIVE TESTER ====================
    with tab_live:
        st.subheader(f"Live Inference using Optimal Model (Dataset: {dataset_name} | Extractor: {extractor_name})")
        preset = st.selectbox("Pick an example headline (or choose '(type your own)')", PRESET_HEADLINES[dataset_name])
        default_txt = "" if preset == "(type your own)" else preset
        user_headline = st.text_input("Enter short text / headline", value=default_txt, placeholder="Type a news headline here...")

        if user_headline.strip():
            exp = explain_single_headline(
                user_headline.strip(),
                know,
                s2,
                s4,
                class_names,
                alpha=alpha,
            )
            st.success(f"**Predicted Class:** `{exp['pred_class']}`")

            p_col, v_col = st.columns([1.05, 1.15])
            with p_col:
                prob_df = pd.DataFrame({
                    "Class": list(exp["probs"].keys()),
                    "Probability": list(exp["probs"].values()),
                }).sort_values("Probability", ascending=True)
                fig_p = px.bar(prob_df, x="Probability", y="Class", orientation="h", title="Predicted Class Probabilities", height=320, template="plotly_white")
                fig_p.update_layout(xaxis=dict(range=[0, 1]))
                st.plotly_chart(fig_p, use_container_width=True)

            with v_col:
                st.markdown("**Weak Labeler Votes (Steps 1–2)**")
                vote_df = pd.DataFrame([{"Weak Source": k, "Vote": v} for k, v in exp["votes"].items()])
                st.table(vote_df)

                if exp["matched_keywords"]:
                    st.markdown("**Matched Dev Keywords:**")
                    for cname, hits in exp["matched_keywords"].items():
                        st.write(f"- **{cname}**: `{', '.join(hits)}`")
                else:
                    st.caption("No exact Dev keyword appeared in this headline.")

            if exp["token_contributions"]:
                st.markdown(f"**Step 4 Classifier Feature Contributions (Tokens pushing `{exp['pred_class']}`)**")
                tok_df = pd.DataFrame(exp["token_contributions"]).sort_values("contribution", ascending=True)
                tok_df["Direction"] = np.where(tok_df["contribution"] >= 0, "Supports prediction", "Opposes prediction")
                fig_tok = px.bar(
                    tok_df,
                    x="contribution",
                    y="token",
                    color="Direction",
                    orientation="h",
                    color_discrete_map={"Supports prediction": "#16a34a", "Opposes prediction": "#dc2626"},
                    labels={"contribution": "Probability Δ (Leave-One-Out)", "token": "Token / N-gram"},
                    height=320,
                    template="plotly_white",
                )
                fig_tok.update_yaxes(type="category", tickfont=dict(size=12))
                st.plotly_chart(fig_tok, use_container_width=True)

    # ==================== TAB 3: EXTRACTOR COMPARISON ====================
    with tab_compare:
        st.subheader(f"Compare Knowledge Extractors on {dataset_name} ({train_scale}, Seed={seed})")
        st.caption("Runs Step 1 → Step 5 identically for LDA, TF-IDF, and TextRank on the current dataset split.")
        if st.button("▶ Run All 3 Extractors Comparison", type="primary"):
            comp_rows = []
            with st.spinner("Benchmarking LDA, TF-IDF, and TextRank..."):
                for ext in ["LDA", "TF-IDF", "TextRank"]:
                    k_ext = cached_step1(dataset_name, train_scale, huff_k, dev_pc, seed, ext, top_k)
                    s2_e, s3_e = cached_step2_step3(dataset_name, train_scale, huff_k, dev_pc, seed, ext, top_k, alpha)
                    s4_e, s5_e = cached_step4_step5(dataset_name, train_scale, huff_k, dev_pc, seed, ext, top_k, alpha, epochs)
                    comp_rows.append({
                        "Extractor": ext,
                        "Coverage (%)": round(s2_e["overall_coverage"] * 100, 2),
                        "IR (Discrete → Prob)": f"{s3_e['ir_discrete']} → {s3_e['ir_probabilistic']}",
                        "Macro Precision": s5_e["macro_precision"],
                        "Macro Recall": s5_e["macro_recall"],
                        "Macro-F1": s5_e["macro_f1"],
                        "Weighted-F1": s5_e["weighted_f1"],
                        "Accuracy": s5_e["accuracy"],
                    })
            comp_df = pd.DataFrame(comp_rows)
            st.session_state["last_comp_df"] = comp_df

        if "last_comp_df" in st.session_state:
            cdf = st.session_state["last_comp_df"]
            st.dataframe(cdf, use_container_width=True, hide_index=True)
            melt_df = cdf.melt(id_vars="Extractor", value_vars=["Macro Precision", "Macro Recall", "Macro-F1", "Accuracy"], var_name="Metric", value_name="Score")
            fig_c = px.bar(melt_df, x="Extractor", y="Score", color="Metric", barmode="group", title="Downstream Test Performance by Knowledge Extractor", height=360, template="plotly_white")
            fig_c.update_layout(yaxis=dict(range=[0, 1]))
            st.plotly_chart(fig_c, use_container_width=True)


if __name__ == "__main__":
    main()
