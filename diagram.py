"""Live HTML pipeline diagram matching Figure 3 of Chen et al. (2022)."""

import html


def render_pipeline_diagram(
    active_step: int = 0,
    m1_score: float | None = None,
    m0_target: float = 0.70,
    step_badges: dict[str, str] | None = None,
) -> str:
    """
    Returns clean, unindented HTML matching Fig. 3:
    Dev + KB -> Step 1 -> Rules & alpha -> Step 2 -> L_nxm -> Step 3 -> L_nxk
    -> Step 4 -> Classifier c -> Step 5 -> M1 -> (M1 >= M0 Optimal C | M1 < M0 Back to Step 1).
    """
    badges = step_badges or {}

    def _b(key: str, default: str = "") -> str:
        val = badges.get(key, default)
        return html.escape(val) if val else ""

    def _box_style(step_num: int) -> tuple[str, str]:
        if active_step >= step_num:
            return "#eef6ff", "#1d4ed8"
        return "#ffffff", "#64748b"

    s1_bg, s1_bd = _box_style(1)
    s2_bg, s2_bd = _box_style(2)
    s3_bg, s3_bd = _box_style(3)
    s4_bg, s4_bd = _box_style(4)
    s5_bg, s5_bd = _box_style(5)

    passed = m1_score is not None and m1_score >= m0_target
    failed = m1_score is not None and m1_score < m0_target

    pass_bg = "#dcfce7" if passed else "#f8fafc"
    pass_bd = "#15803d" if passed else "#94a3b8"
    fail_bg = "#fef2f2" if failed else "#f8fafc"
    fail_bd = "#dc2626" if failed else "#94a3b8"
    loop_stroke = "#dc2626" if failed else "#94a3b8"

    m1_label = f"M1 = {m1_score:.4f}" if m1_score is not None else "M1 = pending"
    m0_label = f"Target M0 = {m0_target:.2f}"

    raw_html = f"""
<div style="font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px; margin-bottom: 12px; box-sizing: border-box; width: 100%;">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; flex-wrap:wrap; gap:8px;">
<span style="font-size:13px; font-weight:700; color:#1e293b; letter-spacing:0.3px;">MWS PIPELINE ARCHITECTURE (Fig. 3 — Live Execution State)</span>
<span style="font-size:12px; color:#0f172a; background:#e2e8f0; padding:4px 12px; border-radius:999px; font-weight:600;">{m1_label} | {m0_label}</span>
</div>
<div style="display:grid; grid-template-columns: 3fr 1.15fr; gap:14px; align-items:stretch;">
<div style="display:flex; flex-direction:column; align-items:center; gap:6px;">
<div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; width:100%;">
<div style="background:#e2e8f0; border:1px solid #cbd5e1; border-radius:8px; padding:8px 10px; text-align:center;">
<div style="font-size:12px; font-weight:700; color:#0f172a;">Small-Scale Hand-Labeled Data (<i>Dev</i>)</div>
<div style="font-size:11px; color:#334155;">{_b("dev", "Waiting...")}</div>
</div>
<div style="background:#e2e8f0; border:1px solid #cbd5e1; border-radius:8px; padding:8px 10px; text-align:center;">
<div style="font-size:12px; font-weight:700; color:#0f172a;">Knowledge Base (<i>KB</i>)</div>
<div style="font-size:11px; color:#334155;">{_b("kb", "Waiting...")}</div>
</div>
</div>
<div style="color:#64748b; font-size:13px; line-height:1;">&#9660;</div>
<div style="width:100%; background:{s1_bg}; border:2px dashed {s1_bd}; border-radius:8px; padding:8px 12px; text-align:center; box-sizing:border-box;">
<div style="font-size:13px; font-weight:700; color:#0f172a;">Step 1: Knowledge Extraction</div>
<div style="font-size:11px; color:#334155;">{_b("step1", "LDA / TF-IDF / TextRank + α")}</div>
</div>
<div style="width:94%; background:#f1f5f9; border:1px solid #cbd5e1; border-radius:999px; padding:5px 12px; text-align:center; font-size:11.5px; color:#1e293b; box-sizing:border-box;">
<b>Heuristic Rules (keywords &amp; regex) &amp; Similarity Threshold (α)</b> &mdash; {_b("out1", "pending")}
</div>
<div style="color:#64748b; font-size:13px; line-height:1;">&#9660;</div>
<div style="width:100%; background:{s2_bg}; border:2px dashed {s2_bd}; border-radius:8px; padding:8px 12px; text-align:center; box-sizing:border-box;">
<div style="font-size:13px; font-weight:700; color:#0f172a;">Step 2: Data Labeling</div>
<div style="font-size:11px; color:#334155;">{_b("step2", "KM + RE + DSC applied to Train")}</div>
</div>
<div style="width:94%; background:#f1f5f9; border:1px solid #cbd5e1; border-radius:999px; padding:5px 12px; text-align:center; font-size:11.5px; color:#1e293b; box-sizing:border-box;">
<b>Discrete Labels Matrix <i>L<sub>n&times;m</sub></i></b> &mdash; {_b("out2", "pending")}
</div>
<div style="color:#64748b; font-size:13px; line-height:1;">&#9660;</div>
<div style="width:100%; background:{s3_bg}; border:2px dashed {s3_bd}; border-radius:8px; padding:8px 12px; text-align:center; box-sizing:border-box;">
<div style="font-size:13px; font-weight:700; color:#0f172a;">Step 3: Labels Integrating</div>
<div style="font-size:11px; color:#334155;">{_b("step3", "Conditional Independent Model")}</div>
</div>
<div style="width:94%; background:#f1f5f9; border:1px solid #cbd5e1; border-radius:999px; padding:5px 12px; text-align:center; font-size:11.5px; color:#1e293b; box-sizing:border-box;">
<b>Probabilistic Labels Matrix <i>L<sub>n&times;k</sub></i></b> &mdash; {_b("out3", "pending")}
</div>
<div style="color:#64748b; font-size:13px; line-height:1;">&#9660;</div>
<div style="width:100%; background:{s4_bg}; border:2px dashed {s4_bd}; border-radius:8px; padding:8px 12px; text-align:center; box-sizing:border-box;">
<div style="font-size:13px; font-weight:700; color:#0f172a;">Step 4: Model Training</div>
<div style="font-size:11px; color:#334155;">{_b("step4", "BoW + Deep Logistic Regression (DLR)")}</div>
</div>
<div style="width:94%; background:#f1f5f9; border:1px solid #cbd5e1; border-radius:999px; padding:5px 12px; text-align:center; font-size:11.5px; color:#1e293b; box-sizing:border-box;">
<b>Discriminative Model (Classifier <i>c</i>)</b> &mdash; {_b("out4", "pending")}
</div>
<div style="color:#64748b; font-size:13px; line-height:1;">&#9660;</div>
<div style="width:100%; background:{s5_bg}; border:2px dashed {s5_bd}; border-radius:8px; padding:8px 12px; text-align:center; box-sizing:border-box;">
<div style="font-size:13px; font-weight:700; color:#0f172a;">Step 5: Model Evaluation</div>
<div style="font-size:11px; color:#334155;">{_b("step5", "Confusion Matrix M1 on Test")}</div>
</div>
<div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; width:100%; margin-top:4px;">
<div style="background:{pass_bg}; border:2px solid {pass_bd}; border-radius:8px; padding:8px 10px; text-align:center;">
<div style="font-size:12px; font-weight:700; color:#0f172a;"><i>M1 &ge; M0</i> &rarr; Optimal Model (<i>C</i>)</div>
<div style="font-size:11px; color:#334155;">{"ACTIVE: Ready for Inference" if passed else "Meets target performance"}</div>
</div>
<div style="background:{fail_bg}; border:2px dashed {fail_bd}; border-radius:8px; padding:8px 10px; text-align:center;">
<div style="font-size:12px; font-weight:700; color:#0f172a;"><i>M1 &lt; M0</i> &rarr; Back to Step 1</div>
<div style="font-size:11px; color:#334155;">{"TRIGGERED: Refine extractor / α" if failed else "Optimize keywords / threshold"}</div>
</div>
</div>
</div>
<div style="display:flex; flex-direction:column; justify-content:space-between; border-left:2px dashed {loop_stroke}; padding-left:12px;">
<div style="background:{fail_bg}; border:1px solid {fail_bd}; border-radius:8px; padding:10px; text-align:center; margin-top:44px;">
<div style="font-size:12px; font-weight:700; color:#0f172a;">&larr; Back to Step 1</div>
<div style="font-size:11px; color:#475569; margin-top:4px;">Adjust Extractor (LDA / TF-IDF / TextRank), Top-K Keywords, or Threshold α</div>
</div>
<div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:8px; padding:10px; font-size:11px; color:#334155; line-height:1.45;">
<div style="font-weight:700; color:#0f172a; margin-bottom:4px;">Iterative Feedback Loop</div>
<div>1. Inspect <b>Confusion Matrix M1</b> in Step 5.</div>
<div>2. Compare <b>M1</b> vs target <b>M0</b>.</div>
<div>3. If <b>M1 &lt; M0</b>, refine Step 1 rules/threshold &amp; re-run.</div>
<div>4. If <b>M1 &ge; M0</b>, lock <b>Optimal Classifier C</b>.</div>
</div>
<div style="background:{fail_bg}; border:2px dashed {fail_bd}; border-radius:8px; padding:10px; text-align:center; margin-bottom:16px;">
<div style="font-size:12px; font-weight:700; color:#0f172a;"><i>M1 &lt; M0</i> &uarr;</div>
<div style="font-size:11px; color:#475569;">{"Macro-F1 below target M0" if failed else "Feedback gate"}</div>
</div>
</div>
</div>
</div>
"""
    return "\n".join(line.strip() for line in raw_html.strip().splitlines())
