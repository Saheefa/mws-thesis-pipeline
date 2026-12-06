"""Quick end-to-end benchmark of data_loader, extractors, and mws_pipeline across all 3 datasets."""

import time
from data_loader import load_dataset_splits
from extractors import extract_knowledge
from mws_pipeline import (
    run_hand_baselines,
    run_step2_labeling,
    run_step3_integration,
    run_step4_training,
    run_step5_evaluation,
)


def test_one(ds_name: str, scale: str, extractor: str = "LDA", huff_k: int = 10) -> None:
    t0 = time.time()
    bundle = load_dataset_splits(ds_name, train_scale=scale, huff_num_classes=huff_k, seed=42)
    n_classes = len(bundle["class_names"])
    know = extract_knowledge(bundle["dev"], bundle["kb"], n_classes=n_classes, extractor_name=extractor, seed=42)
    alpha = know["alpha_suggested"]
    s2 = run_step2_labeling(bundle["train"]["text"].tolist(), know, n_classes=n_classes, alpha=alpha)
    s3 = run_step3_integration(s2["L"], s2["source_names"], n_classes=n_classes, seed=42)
    s4 = run_step4_training(
        bundle["train"]["text"].tolist(),
        s3["probs"],
        s3["covered"],
        bundle["valid"]["text"].tolist(),
        bundle["valid"]["label"].to_numpy(),
        n_classes=n_classes,
        seed=42,
    )
    s5_plain = run_step5_evaluation(s4, bundle["test"]["text"].tolist(), bundle["test"]["label"].to_numpy(), bundle["class_names"])
    s5_prior = run_step5_evaluation(
        s4, bundle["test"]["text"].tolist(), bundle["test"]["label"].to_numpy(), bundle["class_names"],
        prior_adjust=s3["mean_soft_prior"],
    )
    dt = time.time() - t0
    print(
        f"[{ds_name:22s} | {scale:20s} | {extractor:8s}] ({dt:.1f}s) "
        f"Cov={s2['overall_coverage']:.3f} IR: {s3['ir_discrete']}->{s3['ir_probabilistic']} | "
        f"Plain MacF1={s5_plain['macro_f1']:.4f} Acc={s5_plain['accuracy']:.4f} | "
        f"PriorAdj MacF1={s5_prior['macro_f1']:.4f} Acc={s5_prior['accuracy']:.4f}"
    )


if __name__ == "__main__":
    test_one("AG News (Base Paper)", "Medium (15,000)", "LDA")
    test_one("Clickbait", "Large (Paper / Full)", "TF-IDF")
    test_one("HuffPost (Dynamic)", "Medium (15,000)", "LDA", huff_k=10)
    test_one("HuffPost (Dynamic)", "Medium (15,000)", "TF-IDF", huff_k=10)
    test_one("HuffPost (Dynamic)", "Medium (15,000)", "TextRank", huff_k=10)
