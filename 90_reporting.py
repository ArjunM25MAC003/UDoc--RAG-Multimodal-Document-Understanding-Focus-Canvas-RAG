if "df_logs" not in globals() or df_logs.empty:
    raise RuntimeError("Track 2 predictions are missing. Run the Track 2 evaluation cell first.")
if "df_t1" not in globals():
    summary_path = Path(WORK_DIR) / "track1_ablation_summary.csv"
    df_t1 = pd.read_csv(summary_path) if summary_path.exists() else None

summary_rows = []
for source in sorted(df_logs["source"].unique()):
    for mode in MODES:
        subset = df_logs[(df_logs["source"] == source) & (df_logs["mode"] == mode)]
        if subset.empty:
            continue
        text_subset = subset[subset["needs_vision"] == 0]
        visual_subset = subset[subset["needs_vision"] == 1]
        cross_page_subset = subset[subset["is_cross_page"] == 1]
        summary_rows.append({
            "Source": source, "Mode": mode, "N": len(subset),
            "Overall_ANLS": round(subset["anls"].mean(), 4),
            "Text_ANLS": round(text_subset["anls"].mean(), 4) if len(text_subset) else None,
            "Visual_ANLS": round(visual_subset["anls"].mean(), 4) if len(visual_subset) else None,
            "CrossPage_ANLS": round(cross_page_subset["anls"].mean(), 4) if len(cross_page_subset) else None,
            "Page_Recall": round(subset["page_recall"].mean(), 4) if subset["page_recall"].notna().any() else None,
            "Avg_Visual_Pages": round(subset["vis_pages"].mean(), 2),
            "Latency_s": round(subset["latency_s"].mean(), 2),
            "NLI_Retry_Rate": round(subset["retried"].mean(), 3),
        })
df_t2 = pd.DataFrame(summary_rows)
if df_t2.empty:
    raise RuntimeError("No Track 2 result groups were available to summarize.")
df_t2.to_csv(Path(WORK_DIR) / "track2_summary.csv", index=False)
display(df_t2)
if df_t1 is not None:
    df_t1.to_latex(Path(WORK_DIR) / "table1_track1.tex", index=False, float_format="%.4f")
df_t2.to_latex(Path(WORK_DIR) / "table2_track2.tex", index=False, float_format="%.4f")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for source in df_t2["Source"].unique():
    source_rows = df_t2[df_t2["Source"] == source]
    axes[0].scatter(source_rows["Avg_Visual_Pages"], source_rows["Overall_ANLS"], s=90, label=source)
    for _, row in source_rows.iterrows():
        axes[0].annotate(row["Mode"], (row["Avg_Visual_Pages"], row["Overall_ANLS"]), fontsize=7)
axes[0].set_xlabel("Mean visual pages sent to VLM")
axes[0].set_ylabel("ANLS")
axes[0].set_title("Accuracy and visual-page use")
axes[0].grid(True, linestyle="--", alpha=0.4)
axes[0].legend(fontsize=8)

gate_frame = pd.DataFrame(gate_audit)
text_gate = gate_frame.loc[gate_frame["needs_vision"] == 0, "mean_alpha_v"] if len(gate_frame) else pd.Series(dtype=float)
visual_gate = gate_frame.loc[gate_frame["needs_vision"] == 1, "mean_alpha_v"] if len(gate_frame) else pd.Series(dtype=float)
if len(text_gate) and len(visual_gate):
    axes[1].boxplot([text_gate, visual_gate], labels=["Text evidence", "Visual evidence"])
    axes[1].set_ylabel("Mean visual-gate weight")
    axes[1].set_title("Query-conditioned modality gate")
    axes[1].grid(True, linestyle="--", alpha=0.4)
else:
    axes[1].text(0.5, 0.5, "Both query groups are required for gate comparison", ha="center", va="center")
    axes[1].set_axis_off()
fig.tight_layout()
fig.savefig(Path(WORK_DIR) / "figures" / "track2_accuracy_efficiency_gate.png", dpi=220)
plt.show()

def _package_version_or_none(package):
    try:
        return version(package)
    except Exception:
        return None


run_record = {
    "device": str(DEVICE), "gpu_name": GPU_NAME, "vram_gib": VRAM_GB,
    "fast_check": FAST_CHECK, "seed": 42, "configuration": CFG, "vlm_id": VLM_ID,
    "software_versions": {name: _package_version_or_none(package) for name, package in {
        "torch": "torch", "torchvision": "torchvision", "transformers": "transformers",
        "datasets": "datasets", "peft": "peft", "easyocr": "easyocr", "pymupdf": "pymupdf"}.items()},
    "track1_datasets": TRACK1_DATASETS,
    "track1_counts": TRACK1_COUNTS,
    "track2_train_document_ids": sorted({qa["doc_id"] for qa in train_qas}),
    "track2_eval_document_ids": sorted({qa["doc_id"] for qa in eval_qas}),
    "track2_document_count": len(PARSED_DOCS), "track2_qa_counts": {
        source: {"train": sum(qa["source"] == source for qa in train_qas),
                 "evaluation": sum(qa["source"] == source for qa in eval_qas)}
        for source in sorted({qa["source"] for qa in train_qas + eval_qas})},
    "output_root": WORK_DIR,
}
(Path(WORK_DIR) / "run_metadata.json").write_text(json.dumps(run_record, indent=2), encoding="utf-8")
print(f"Tables, metrics, figures, and run metadata saved under {WORK_DIR}")


# Thesis summary for the results currently recorded by Track 2.
# Run after the evaluation cell has created df_logs.

import numpy as np
import pandas as pd
from pathlib import Path

if "df_logs" not in globals() or df_logs.empty:
    raise RuntimeError("Track 2 results are missing. Run the evaluation cell first.")

required_columns = {
    "mode",
    "source",
    "anls",
    "page_recall",
    "vis_pages",
    "latency_s",
    "retried",
    "needs_vision",
    "is_cross_page",
}
missing_columns = required_columns - set(df_logs.columns)
if missing_columns:
    raise ValueError(f"Track 2 results are missing columns: {sorted(missing_columns)}")

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 42
rng = np.random.default_rng(BOOTSTRAP_SEED)


def mean_bootstrap_ci(values, samples=BOOTSTRAP_SAMPLES):
    """Percentile 95% bootstrap CI for the mean, ignoring missing values."""
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy()
    if len(values) == 0:
        return np.nan, np.nan, np.nan

    mean_value = float(values.mean())
    if len(values) == 1:
        return mean_value, mean_value, mean_value

    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return mean_value, float(low), float(high)


def summarize_rows(frame, source, mode, slice_name):
    anls_mean, anls_ci_low, anls_ci_high = mean_bootstrap_ci(frame["anls"])

    page_recall = pd.to_numeric(frame["page_recall"], errors="coerce")
    latency = pd.to_numeric(frame["latency_s"], errors="coerce")
    visual_pages = pd.to_numeric(frame["vis_pages"], errors="coerce")
    retried = pd.to_numeric(frame["retried"], errors="coerce")

    return {
        "Source": source,
        "Mode": mode,
        "Slice": slice_name,
        "N": len(frame),
        "Mean_ANLS": anls_mean,
        "ANLS_95CI_Low": anls_ci_low,
        "ANLS_95CI_High": anls_ci_high,
        "Mean_Context_Evidence_Page_Recall": (
            float(page_recall.mean()) if page_recall.notna().any() else np.nan
        ),
        "Mean_Visual_Pages": (
            float(visual_pages.mean()) if visual_pages.notna().any() else np.nan
        ),
        "Mean_Latency_Seconds": (
            float(latency.mean()) if latency.notna().any() else np.nan
        ),
        "Median_Latency_Seconds": (
            float(latency.median()) if latency.notna().any() else np.nan
        ),
        "Retry_Rate": float(retried.mean()) if retried.notna().any() else np.nan,
    }


summary_rows = []

for (source, mode), group in df_logs.groupby(["source", "mode"], dropna=False):
    summary_rows.append(summarize_rows(group, source, mode, "All"))

    slice_masks = {
        "Text_Evidence": group["needs_vision"] == 0,
        "Visual_Evidence": group["needs_vision"] == 1,
        "Single_Page": group["is_cross_page"] == 0,
        "Cross_Page": group["is_cross_page"] == 1,
    }

    for slice_name, mask in slice_masks.items():
        sliced = group.loc[mask]
        if not sliced.empty:
            summary_rows.append(
                summarize_rows(sliced, source, mode, slice_name)
            )

track2_thesis_metrics = (
    pd.DataFrame(summary_rows)
    .sort_values(["Source", "Slice", "Mode"])
    .reset_index(drop=True)
)

output_dir = Path(WORK_DIR)
output_dir.mkdir(parents=True, exist_ok=True)
metrics_path = output_dir / "track2_thesis_metrics.csv"
track2_thesis_metrics.to_csv(metrics_path, index=False)

display(track2_thesis_metrics)
print(f"Saved Track 2 thesis metrics to: {metrics_path}")

# Track 1 already records weighted/macro F1 in df_t1 and per-class results
# in track1_detailed_metrics.json.
if "df_t1" in globals() and not df_t1.empty:
    track1_path = output_dir / "track1_ablation_summary.csv"
    df_t1.to_csv(track1_path, index=False)
    print(f"Saved Track 1 summary to: {track1_path}")

print(
    "Scope note: these outputs do not include ranked retrieval lists, "
    "visual-token counts, separated retrieval/generation timings, or saved "
    "pre-retry answers. Do not report R@k, MRR, NDCG, token reduction, "
    "retry accuracy gain, or entailment rate from these logs."
)

import pandas as pd
from IPython.display import display, Markdown
from pathlib import Path

literature_rows = [
    {
        "Track": "Region understanding", "Dataset": "FUNSD",
        "Method": "LayoutLMv3-base", "Published metric": "Entity F1 (%)",
        "Published score": 90.29, "Reported protocol": "FUNSD test; entity extraction",
        "Comparability": "Context only: entity-level extraction differs from this notebook's grouped region classification.",
        "Source URL": "https://arxiv.org/abs/2204.08387",
    },
    {
        "Track": "Region understanding", "Dataset": "CORD",
        "Method": "LayoutLMv3-base", "Published metric": "Entity F1 (%)",
        "Published score": 96.56, "Reported protocol": "CORD test; receipt information extraction",
        "Comparability": "Context only: entity-level receipt extraction differs from this notebook's region-classification labels.",
        "Source URL": "https://arxiv.org/abs/2204.08387",
    },
    {
        "Track": "Multi-page QA", "Dataset": "MP-DocVQA",
        "Method": "GRAM (trained on MP-DocVQA)", "Published metric": "ANLS (%)",
        "Published score": 80.32, "Reported protocol": "Official MP-DocVQA test; large model; MP-DocVQA training only",
        "Comparability": "Metric matches, but model, training, and evaluation split differ from this sampled UDoc++ run.",
        "Source URL": "https://openaccess.thecvf.com/content/CVPR2024/html/Blau_GRAM_Global_Reasoning_for_Multi-Page_VQA_CVPR_2024_paper.html",
    },
    {
        "Track": "Long-document QA", "Dataset": "MMLongBench-Doc",
        "Method": "GPT-4o", "Published metric": "Generalized F1 (%)",
        "Published score": 44.9, "Reported protocol": "Original full benchmark; 1,082 questions",
        "Comparability": "Context only: generalized F1 and the full benchmark protocol differ from this notebook's sampled ANLS evaluation.",
        "Source URL": "https://papers.nips.cc/paper_files/paper/2024/file/ae0e43289bffea0c1fa34633fc608e92-Paper-Datasets_and_Benchmarks_Track.pdf",
    },
]
for row in literature_rows:
    local_result = "Unavailable"
    local_protocol = "No matching local score was recorded."
    if row["Track"] == "Region understanding":
        local_track1 = globals().get("df_t1")
        if local_track1 is None:
            local_track1_path = Path(WORK_DIR) / "track1_ablation_summary.csv"
            if local_track1_path.exists():
                local_track1 = pd.read_csv(local_track1_path)
        if local_track1 is not None and not local_track1.empty:
            local_match = local_track1[
                (local_track1["Dataset"].astype(str).str.lower() == row["Dataset"].lower())
                & (local_track1["Model"] == "3_UDocPlus_Full")
            ]
            if not local_match.empty:
                local_score = float(local_match["Macro_F1"].iloc[0]) * 100
                local_result = f"{local_score:.2f} macro F1 (%)"
                local_protocol = "This notebook's grouped-region test labels; differs from published entity F1."
    elif "track2_thesis_metrics" in globals():
        local_source = "MP-DocVQA" if row["Dataset"] == "MP-DocVQA" else "MMLongBench-Doc"
        local_match = track2_thesis_metrics[
            (track2_thesis_metrics["Source"] == local_source)
            & (track2_thesis_metrics["Mode"] == "udoc_plus_rag")
            & (track2_thesis_metrics["Slice"] == "All")
        ]
        if not local_match.empty:
            local_score = float(local_match["Mean_ANLS"].iloc[0]) * 100
            local_n = int(local_match["N"].iloc[0])
            local_result = f"{local_score:.2f} ANLS (%) (n={local_n})"
            local_protocol = "This notebook's document-disjoint sampled evaluation; compare only where task and metric align."
    row["UDoc++ local result"] = local_result
    row["UDoc++ local protocol"] = local_protocol

literature_comparison = pd.DataFrame(literature_rows)

literature_csv = Path(WORK_DIR) / "prior_work_context.csv"
literature_tex = Path(WORK_DIR) / "prior_work_context.tex"
literature_comparison.to_csv(literature_csv, index=False)
literature_comparison.to_latex(literature_tex, index=False, float_format="%.2f")
display(literature_comparison)
display(Markdown("**Primary sources:** [LayoutLMv3](https://arxiv.org/abs/2204.08387) · [GRAM](https://openaccess.thecvf.com/content/CVPR2024/html/Blau_GRAM_Global_Reasoning_for_Multi-Page_VQA_CVPR_2024_paper.html) · [MMLongBench-Doc](https://papers.nips.cc/paper_files/paper/2024/file/ae0e43289bffea0c1fa34633fc608e92-Paper-Datasets_and_Benchmarks_Track.pdf)"))
print(f"Saved prior-work context: {literature_csv} and {literature_tex}")


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

if "track2_thesis_metrics" not in globals() or track2_thesis_metrics.empty:
    raise RuntimeError(
        "Track 2 summary is missing. Run the thesis metrics cell first."
    )

fig_dir = Path(WORK_DIR) / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

# Show the main Track 2 results table.
overall = track2_thesis_metrics[
    track2_thesis_metrics["Slice"] == "All"
].copy()

display(
    overall[
        [
            "Source",
            "Mode",
            "N",
            "Mean_ANLS",
            "ANLS_95CI_Low",
            "ANLS_95CI_High",
            "Mean_Context_Evidence_Page_Recall",
            "Mean_Visual_Pages",
            "Mean_Latency_Seconds",
            "Retry_Rate",
        ]
    ].sort_values(["Source", "Mode"])
)

# Prepare labels used by the plots.
overall["Label"] = overall["Source"].astype(str) + "\n" + overall["Mode"].astype(str)
x = np.arange(len(overall))

mean = overall["Mean_ANLS"].to_numpy(dtype=float)
ci_low = overall["ANLS_95CI_Low"].to_numpy(dtype=float)
ci_high = overall["ANLS_95CI_High"].to_numpy(dtype=float)
lower_error = np.maximum(mean - ci_low, 0)
upper_error = np.maximum(ci_high - mean, 0)

fig, axes = plt.subplots(2, 2, figsize=(16, 11))

# 1. ANLS with bootstrap confidence intervals.
axes[0, 0].bar(x, mean, color="steelblue", alpha=0.85)
axes[0, 0].errorbar(
    x,
    mean,
    yerr=np.vstack([lower_error, upper_error]),
    fmt="none",
    ecolor="black",
    capsize=4,
)
axes[0, 0].set_xticks(x)
axes[0, 0].set_xticklabels(overall["Label"], rotation=35, ha="right")
axes[0, 0].set_ylim(0, 1)
axes[0, 0].set_ylabel("Mean ANLS")
axes[0, 0].set_title("Answer quality by source and mode")
axes[0, 0].grid(axis="y", linestyle="--", alpha=0.35)

# 2. Accuracy versus visual pages sent.
for source, group in overall.groupby("Source"):
    axes[0, 1].scatter(
        group["Mean_Visual_Pages"],
        group["Mean_ANLS"],
        s=90,
        label=str(source),
    )
    for _, row in group.iterrows():
        axes[0, 1].annotate(
            str(row["Mode"]),
            (row["Mean_Visual_Pages"], row["Mean_ANLS"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )
axes[0, 1].set_xlabel("Mean visual pages sent to VLM")
axes[0, 1].set_ylabel("Mean ANLS")
axes[0, 1].set_ylim(0, 1)
axes[0, 1].set_title("Answer quality and visual-page use")
axes[0, 1].grid(True, linestyle="--", alpha=0.35)
axes[0, 1].legend(title="Source")

# 3. ANLS across the available diagnostic slices.
slice_order = [
    "All",
    "Text_Evidence",
    "Visual_Evidence",
    "Single_Page",
    "Cross_Page",
]
slice_data = track2_thesis_metrics[
    track2_thesis_metrics["Slice"].isin(slice_order)
].copy()
slice_data["Row"] = slice_data["Source"].astype(str) + " | " + slice_data["Mode"]
slice_table = slice_data.pivot_table(
    index="Row",
    columns="Slice",
    values="Mean_ANLS",
    aggfunc="first",
).reindex(columns=slice_order)

if not slice_table.empty:
    values = slice_table.to_numpy(dtype=float)
    image = axes[1, 0].imshow(values, aspect="auto", vmin=0, vmax=1, cmap="Blues")
    axes[1, 0].set_yticks(np.arange(len(slice_table.index)))
    axes[1, 0].set_yticklabels(slice_table.index)
    axes[1, 0].set_xticks(np.arange(len(slice_table.columns)))
    axes[1, 0].set_xticklabels(slice_table.columns, rotation=25, ha="right")
    axes[1, 0].set_title("ANLS by diagnostic slice")
    for row_idx in range(values.shape[0]):
        for col_idx in range(values.shape[1]):
            if np.isfinite(values[row_idx, col_idx]):
                axes[1, 0].text(
                    col_idx,
                    row_idx,
                    f"{values[row_idx, col_idx]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                )
    fig.colorbar(image, ax=axes[1, 0], label="Mean ANLS")
else:
    axes[1, 0].set_axis_off()
    axes[1, 0].text(0.5, 0.5, "No slice results available", ha="center")

# 4. Mean end-to-end latency by source and mode.
latency = overall["Mean_Latency_Seconds"].to_numpy(dtype=float)
axes[1, 1].bar(x, latency, color="darkorange", alpha=0.85)
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(overall["Label"], rotation=35, ha="right")
axes[1, 1].set_ylabel("Seconds per query")
axes[1, 1].set_title("End-to-end latency")
axes[1, 1].grid(axis="y", linestyle="--", alpha=0.35)

fig.tight_layout()
track2_plot_path = fig_dir / "track2_thesis_results.png"
fig.savefig(track2_plot_path, dpi=220, bbox_inches="tight")
plt.show()
print(f"Saved Track 2 visualization: {track2_plot_path}")

# Show Track 1 results and plot F1 scores if the table is available.
track1 = globals().get("df_t1")
if track1 is None:
    track1_path = Path(WORK_DIR) / "track1_ablation_summary.csv"
    if track1_path.exists():
        track1 = pd.read_csv(track1_path)

if track1 is not None and not track1.empty:
    display(track1)

    needed = {"Dataset", "Model", "Weighted_F1", "Macro_F1"}
    if needed.issubset(track1.columns):
        track1_plot = track1.copy()
        track1_plot["Label"] = (
            track1_plot["Dataset"].astype(str)
            + "\n"
            + track1_plot["Model"].astype(str)
        )
        xx = np.arange(len(track1_plot))
        width = 0.38

        fig1, ax1 = plt.subplots(figsize=(max(10, len(xx) * 0.8), 5))
        ax1.bar(
            xx - width / 2,
            track1_plot["Weighted_F1"],
            width,
            label="Weighted F1",
        )
        ax1.bar(
            xx + width / 2,
            track1_plot["Macro_F1"],
            width,
            label="Macro F1",
        )
        ax1.set_xticks(xx)
        ax1.set_xticklabels(track1_plot["Label"], rotation=35, ha="right")
        ax1.set_ylim(0, 1)
        ax1.set_ylabel("F1 score")
        ax1.set_title("Track 1 classification results")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend()
        fig1.tight_layout()

        track1_plot_path = fig_dir / "track1_f1_results.png"
        fig1.savefig(track1_plot_path, dpi=220, bbox_inches="tight")
        plt.show()
        print(f"Saved Track 1 visualization: {track1_plot_path}")
else:
    print("Track 1 summary table was not found; skipping its plot.")

# Text-versus-visual evidence comparison. needs_vision comes from dataset evidence annotations / labels.
slice_order = ["Text_Evidence", "Visual_Evidence"]
slice_columns = [
    "Source", "Mode", "Slice", "N", "Mean_ANLS",
    "ANLS_95CI_Low", "ANLS_95CI_High",
]
text_visual_slices = track2_thesis_metrics[
    track2_thesis_metrics["Slice"].isin(slice_order)
][slice_columns].copy()
slice_csv_path = Path(WORK_DIR) / "track2_text_visual_slices.csv"
text_visual_slices.to_csv(slice_csv_path, index=False)
display(text_visual_slices.sort_values(["Source", "Slice", "Mode"]))

sources = sorted(text_visual_slices["Source"].dropna().unique())
if sources:
    fig_tv, axes_tv = plt.subplots(
        len(sources), 2,
        figsize=(13, max(4.2, 3.5 * len(sources))),
        squeeze=False, sharex=True, sharey=True,
    )
    modes = list(MODES) if "MODES" in globals() else sorted(text_visual_slices["Mode"].unique())
    colors = plt.get_cmap("tab10")
    x_positions = np.arange(len(modes))

    for row_idx, source in enumerate(sources):
        for col_idx, slice_name in enumerate(slice_order):
            ax = axes_tv[row_idx, col_idx]
            group = text_visual_slices[
                (text_visual_slices["Source"] == source)
                & (text_visual_slices["Slice"] == slice_name)
            ]
            for mode_idx, mode in enumerate(modes):
                item = group[group["Mode"] == mode]
                if item.empty:
                    continue
                score = float(item["Mean_ANLS"].iloc[0])
                low = float(item["ANLS_95CI_Low"].iloc[0])
                high = float(item["ANLS_95CI_High"].iloc[0])
                n = int(item["N"].iloc[0])
                ax.errorbar(
                    mode_idx, score,
                    yerr=[[max(0.0, score - low)], [max(0.0, high - score)]],
                    fmt="o", color=colors(mode_idx % 10), capsize=4,
                    label=mode if row_idx == 0 and col_idx == 0 else None,
                )
                ax.annotate(
                    f"n={n}" + (" (small)" if n < 5 else ""),
                    (mode_idx, score), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8,
                )
            ax.set_title(f"{source} — {slice_name.replace('_', ' ')}")
            ax.set_ylim(0, 1.08)
            ax.set_xticks(x_positions)
            ax.set_xticklabels(modes, rotation=25, ha="right")
            ax.set_ylabel("Mean ANLS (95% bootstrap CI)")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            if group.empty:
                ax.text(0.5, 0.5, "No questions in this slice", transform=ax.transAxes, ha="center")
    handles, labels = axes_tv[0, 0].get_legend_handles_labels()
    if handles:
        fig_tv.legend(handles, labels, loc="upper center", ncol=min(len(labels), 4))
    fig_tv.suptitle("Text-evidence and visual-evidence question accuracy", y=1.02)
    fig_tv.tight_layout()
    text_visual_plot_path = Path(WORK_DIR) / "figures" / "track2_text_visual_accuracy.png"
    fig_tv.savefig(text_visual_plot_path, dpi=220, bbox_inches="tight")
    plt.show()
    print(f"Saved text/visual slice table: {slice_csv_path}")
    print(f"Saved text/visual accuracy plot: {text_visual_plot_path}")
else:
    print("No text/visual evidence slices were available for plotting.")
