import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from IPython.display import display

if "TEST_INDEX" not in globals() or not TEST_INDEX:
    raise RuntimeError("TEST_INDEX is missing. Run the Track 2 indexing cell first.")
if "eval_qas" not in globals() or not eval_qas:
    raise RuntimeError("No test questions found in eval_qas. Run the data preparation cells first.")

qa_by_doc = {}
for qa in eval_qas:
    if qa["doc_id"] in TEST_INDEX:
        qa_by_doc.setdefault(qa["doc_id"], []).append(qa)

doc_ids = sorted(qa_by_doc)
if not doc_ids:
    raise ValueError("No indexed evaluation documents are available for the showcase.")

showcase_rng = random.Random(42)
showcase_count = min(5, len(doc_ids))
sampled_doc_ids = showcase_rng.sample(doc_ids, showcase_count)
showcase_dir = Path(WORK_DIR) / "figures" / "five_document_showcase"
showcase_dir.mkdir(parents=True, exist_ok=True)

# Use existing evaluation results when available, so this cell does not
# rerun Qwen generation.
saved_logs = globals().get("df_logs")
if saved_logs is None and "all_logs" in globals():
    saved_logs = pd.DataFrame(all_logs)


def get_saved_answers(doc_id, query):
    if saved_logs is None or saved_logs.empty:
        return pd.DataFrame()

    matches = saved_logs[
        (saved_logs["doc_id"] == doc_id)
        & (saved_logs["query"] == query)
    ]
    columns = [col for col in ("mode", "pred", "anls", "vis_pages", "latency_s") if col in matches.columns]
    return matches[columns].drop_duplicates("mode")


def draw_region_boxes(image, regions, color="lime"):
    """Draw retrieved regions and their IDs on a copy of the page."""
    from PIL import ImageDraw

    marked = image.convert("RGB").copy()
    draw = ImageDraw.Draw(marked)
    width, height = marked.size

    for region in regions:
        x1, y1, x2, y2, _, _ = region["box_6d"]
        box = (
            int(x1 * width),
            int(y1 * height),
            int(x2 * width),
            int(y2 * height),
        )
        draw.rectangle(box, outline=color, width=3)
        draw.text((box[0] + 2, max(0, box[1] - 14)), f'R{region["id"]}', fill=color)

    return marked


showcase_rows = []

for sample_number, doc_id in enumerate(sampled_doc_ids, start=1):
    qa = showcase_rng.choice(qa_by_doc[doc_id])
    indexed_doc = TEST_INDEX[doc_id]
    query = qa["query"]

    # Run the actual hybrid retrieval plus one-hop graph expansion and gate.
    retrieved_regions, alpha_v, alpha_s, fused = retrieve_and_gate(
        indexed_doc,
        query,
        top_k=5,
        hops=1,
    )

    # The highest fusion scores are the initial retrieval candidates.
    top_region_ids = sorted(
        fused,
        key=lambda region_id: (-fused[region_id], region_id),
    )[:8]
    regions_by_id = {region["id"]: region for region in indexed_doc["regions"]}
    top_regions = [
        regions_by_id[region_id]
        for region_id in top_region_ids
        if region_id in regions_by_id
    ]

    region_rows = []
    for region in top_regions:
        region_id = region["id"]
        region_rows.append(
            {
                "Region": f'R{region_id}',
                "Page": int(region["page"]) + 1,
                "Type": region["type"],
                "Fusion score": round(float(fused.get(region_id, 0.0)), 4),
                "Visual gate": round(float(alpha_v[region_id]), 3),
                "Text gate": round(float(alpha_s[region_id]), 3),
                "Text": str(region["text"])[:180],
            }
        )

    # Match vlm_generate's page ranking and visual-gate decision.
    selected_regions = sorted(
        retrieved_regions,
        key=lambda region: (-fused.get(region["id"], 0.0), region["id"]),
    )[:48]

    regions_by_page = {}
    for region in selected_regions:
        regions_by_page.setdefault(region["page"], []).append(region)

    ranked_pages = sorted(
        regions_by_page,
        key=lambda page: max(
            fused.get(region["id"], 0.0)
            for region in regions_by_page[page]
        ),
        reverse=True,
    )

    visual_candidates = [
        page
        for page in ranked_pages
        if any(
            alpha_v[region["id"]] >= alpha_s[region["id"]]
            or region["type"] in ("table", "figure")
            for region in regions_by_page[page]
        )
    ]
    visual_pages = visual_candidates[:3]

    # Show the strongest gate-selected page. If the gate chose no image,
    # show the highest-ranked page as a diagnostic and label it accordingly.
    if visual_pages:
        showcase_page = visual_pages[0]
        page_title_suffix = "selected by visual gate"
    elif ranked_pages:
        showcase_page = ranked_pages[0]
        page_title_suffix = "top page; gate sent no image"
    else:
        showcase_page = 0
        page_title_suffix = "no retrieved page"

    page_regions = regions_by_page.get(showcase_page, [])
    raw_page = indexed_doc["pages"][showcase_page]
    boxed_page = draw_region_boxes(raw_page, page_regions)
    focus_canvas = render_focus_canvas(raw_page, page_regions)

    # Save a side-by-side image for use in thesis slides or notes.
    fig, axes = plt.subplots(1, 2, figsize=(12, 7))
    axes[0].imshow(boxed_page)
    axes[0].set_title(f"Retrieved evidence — page {showcase_page + 1}")
    axes[0].axis("off")
    axes[1].imshow(focus_canvas)
    axes[1].set_title(f"Focus-Canvas ({page_title_suffix})")
    axes[1].axis("off")
    fig.suptitle(f"Document {sample_number}: {doc_id}", fontsize=12)
    fig.tight_layout()

    image_path = showcase_dir / f"showcase_{sample_number}.png"
    fig.savefig(image_path, dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print(f"\n{'=' * 80}")
    print(f"TEST DOCUMENT {sample_number}: {doc_id}")
    print(f"Pages: {len(indexed_doc['pages'])} | Extracted regions: {len(indexed_doc['regions'])}")
    print(f"Question: {query}")
    print(f"Reference answer(s): {qa.get('answers', [])}")
    print(
        "Pages selected for visual input:",
        [page + 1 for page in visual_pages] if visual_pages else "None",
    )
    print(f"Showcase image saved to: {image_path}")

    if region_rows:
        print("\nTop hybrid retrieval candidates and modality-gate scores:")
        display(pd.DataFrame(region_rows))

    answer_rows = get_saved_answers(doc_id, query)
    if not answer_rows.empty:
        print("Saved evaluation predictions for this question:")
        display(answer_rows)
    else:
        print(
            "No saved prediction row matched this question. "
            "Run the evaluation cell to populate df_logs."
        )

    showcase_rows.append(
        {
            "Document": doc_id,
            "Question": query,
            "Reference answer(s)": qa.get("answers", []),
            "Gate-selected pages": [page + 1 for page in visual_pages],
            "Image": str(image_path),
        }
    )

print(f"\nDocument showcase completed ({len(sampled_doc_ids)} documents).")
display(pd.DataFrame(showcase_rows))

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import ImageDraw
from pathlib import Path
from IPython.display import display

if "TEST_INDEX" not in globals() or not TEST_INDEX:
    raise RuntimeError("TEST_INDEX is missing. Run the Track 2 indexing cell first.")
if "eval_qas" not in globals() or not eval_qas:
    raise RuntimeError("No test questions found in eval_qas.")

trace_qa_by_doc = {}
for qa in eval_qas:
    if qa["doc_id"] in TEST_INDEX:
        trace_qa_by_doc.setdefault(qa["doc_id"], []).append(qa)
trace_doc_ids = sorted(trace_qa_by_doc)
if not trace_doc_ids:
    raise RuntimeError("No evaluation question has an indexed document.")

# Optional overrides make it easy to select a thesis example while keeping the default reproducible.
TRACE_DOC_ID = os.environ.get("UDOC_TRACE_DOC_ID", trace_doc_ids[0])
if TRACE_DOC_ID not in trace_qa_by_doc:
    raise ValueError(f"UDOC_TRACE_DOC_ID={TRACE_DOC_ID!r} is not an indexed evaluation document.")
trace_questions = sorted(trace_qa_by_doc[TRACE_DOC_ID], key=lambda qa: qa["query"])
TRACE_QUERY_INDEX = int(os.environ.get("UDOC_TRACE_QUERY_INDEX", "0"))
if not 0 <= TRACE_QUERY_INDEX < len(trace_questions):
    raise ValueError(f"UDOC_TRACE_QUERY_INDEX must be between 0 and {len(trace_questions) - 1}.")
trace_qa = trace_questions[TRACE_QUERY_INDEX]
trace_query = trace_qa["query"]
trace_doc = TEST_INDEX[TRACE_DOC_ID]
trace_regions = trace_doc["regions"]
trace_by_id = {region["id"]: region for region in trace_regions}

# Execute the real retrieval/gate path once; no answer generation is triggered here.
trace_expanded, trace_alpha_v, trace_alpha_s, trace_fused = retrieve_and_gate(
    trace_doc, trace_query, top_k=5, hops=1
)
trace_seed_ids = sorted(
    trace_fused, key=lambda rid: (-trace_fused[rid], rid)
)[:min(5, len(trace_regions))]
trace_expanded_ids = {region["id"] for region in trace_expanded}
trace_graph_added_ids = sorted(trace_expanded_ids - set(trace_seed_ids))

# Reconstruct the separate dense and lexical lists from the already-built indexes.
trace_tokenized_query = TEXT_TOK(
    [trace_query], truncation=True, max_length=64, return_tensors="pt"
).to(DEVICE)
with torch.no_grad():
    trace_query_embedding = udoc_rag.encode_query(
        trace_tokenized_query["input_ids"], trace_tokenized_query["attention_mask"]
    )
trace_candidate_count = min(10, len(trace_regions))
trace_dense_scores, trace_dense_ids = trace_doc["faiss"].search(
    trace_query_embedding.detach().cpu().numpy().astype("float32"), trace_candidate_count
)
trace_sparse_scores = trace_doc["bm25"].get_scores(trace_query.lower().split() or ["empty"])
trace_sparse_ids = np.argsort(trace_sparse_scores)[::-1][:trace_candidate_count]
trace_dense_rank = {int(rid): rank + 1 for rank, rid in enumerate(trace_dense_ids[0]) if rid >= 0}
trace_sparse_rank = {int(rid): rank + 1 for rank, rid in enumerate(trace_sparse_ids)}

trace_prompt_regions = sorted(
    trace_expanded,
    key=lambda region: (-trace_fused.get(region["id"], 0.0), region["id"]),
)[:48]
trace_regions_by_page = {}
for region in trace_prompt_regions:
    trace_regions_by_page.setdefault(region["page"], []).append(region)
trace_ranked_pages = sorted(
    trace_regions_by_page,
    key=lambda page: max(trace_fused.get(r["id"], 0.0) for r in trace_regions_by_page[page]),
    reverse=True,
)
trace_visual_candidates = [
    page for page in trace_ranked_pages
    if any(
        trace_alpha_v[region["id"]] >= trace_alpha_s[region["id"]]
        or region["type"] in ("table", "figure")
        for region in trace_regions_by_page[page]
    )
]
trace_visual_pages = trace_visual_candidates[:3]
trace_text_context = "\n".join(
    f"[Page {region['page'] + 1}, R{region['id']}]: {region['text']}"
    for page in sorted(trace_regions_by_page)
    for region in trace_regions_by_page[page]
)
trace_logs = globals().get("df_logs")
if trace_logs is None and "all_logs" in globals():
    trace_logs = pd.DataFrame(all_logs)
if trace_logs is not None and not trace_logs.empty and {"doc_id", "query"}.issubset(trace_logs.columns):
    trace_saved = trace_logs[
        (trace_logs["doc_id"] == TRACE_DOC_ID)
        & (trace_logs["query"] == trace_query)
    ].copy()
else:
    trace_saved = pd.DataFrame()

trace_retry_status = (
    sorted(trace_saved["retried"].dropna().astype(int).unique().tolist())
    if not trace_saved.empty and "retried" in trace_saved.columns else []
)

trace_page_sources = {}
for region in trace_regions:
    trace_page_sources.setdefault(region["page"], set()).add(
        region.get("extraction_source", "provenance unavailable; rerun PDF parsing cell")
    )
trace_ocr_pages = [
    page + 1 for page, sources in trace_page_sources.items() if "easyocr" in sources
]
trace_region_types = pd.Series([region["type"] for region in trace_regions]).value_counts().to_dict()
trace_source_counts = {
    source: sum(source in values for values in trace_page_sources.values())
    for source in sorted({item for values in trace_page_sources.values() for item in values})
}
trace_stage_rows = [
    {"Stage": "1 · Render and parse", "Observed artifact": f"{len(trace_doc['pages'])} rendered pages; {len(trace_regions)} regions; OCR pages: {trace_ocr_pages or 'none / provenance unavailable'}"},
    {"Stage": "2 · Extract regions", "Observed artifact": f"Types: {trace_region_types}; extraction sources: {trace_source_counts}"},
    {"Stage": "3 · Encode and index", "Observed artifact": f"{trace_doc['faiss'].ntotal} region vectors × {trace_doc['faiss'].d} dimensions; BM25 index over region text"},
    {"Stage": "4 · Retrieve candidates", "Observed artifact": f"Dense top-{len(trace_dense_rank)} and BM25 top-{len(trace_sparse_rank)}; {len(trace_fused)} unique RRF candidates; {len(trace_seed_ids)} seed regions"},
    {"Stage": "5 · Expand document graph", "Observed artifact": f"{len(trace_expanded_ids)} regions after one-hop graph expansion ({len(trace_graph_added_ids)} graph-added)"},
    {"Stage": "6 · Select modalities", "Observed artifact": f"Mean α_visual={np.mean([trace_alpha_v[r['id']] for r in trace_prompt_regions]):.3f}; mean α_text={np.mean([trace_alpha_s[r['id']] for r in trace_prompt_regions]):.3f}; visual pages={ [page + 1 for page in trace_visual_pages] or 'none' }"},
    {"Stage": "7 · Build VLM context", "Observed artifact": f"{len(trace_prompt_regions)} ranked regions; {len(trace_visual_pages)} page images; text context {len(trace_text_context)} characters"},
    {"Stage": "8 · Answer and evaluate", "Observed artifact": f"Saved predictions: {len(trace_saved)} mode(s); NLI retry flags={trace_retry_status or 'unavailable'}; query evidence type={'visual' if trace_qa.get('needs_vision', 0) else 'text'}; reference answer(s): {trace_qa.get('answers', [])}"},
]
trace_stage_table = pd.DataFrame(trace_stage_rows)
display(Markdown(f"**Document:** {TRACE_DOC_ID}  \n**Question:** {trace_query}"))
display(trace_stage_table)

# Show readable extracted evidence and distinct candidate rankings.
trace_top_ids = sorted(
    set(trace_dense_rank) | set(trace_sparse_rank) | set(trace_fused),
    key=lambda rid: (-trace_fused.get(rid, 0.0), rid),
)[:10]
trace_candidate_rows = []
for rid in trace_top_ids:
    region = trace_by_id[rid]
    trace_candidate_rows.append({
        "Region": f"R{rid}", "Page": region["page"] + 1,
        "Type": region["type"],
        "Extracted by": region.get("extraction_source", "provenance unavailable; rerun parsing"),
        "Dense rank": trace_dense_rank.get(rid),
        "BM25 rank": trace_sparse_rank.get(rid),
        "RRF score": round(float(trace_fused.get(rid, 0.0)), 5),
        "Graph-added": rid in trace_graph_added_ids,
        "Text excerpt": str(region["text"])[:150],
    })
display(pd.DataFrame(trace_candidate_rows))

# Overlay the top hybrid regions on their source page and plot real retrieval/gate signals.
trace_overlay_ids = sorted(trace_fused, key=lambda rid: (-trace_fused[rid], rid))[:8]
trace_overlay_page = trace_by_id[trace_overlay_ids[0]]["page"] if trace_overlay_ids else 0
trace_overlay_image = trace_doc["pages"][trace_overlay_page].convert("RGB").copy()
trace_draw = ImageDraw.Draw(trace_overlay_image)
trace_w, trace_h = trace_overlay_image.size
trace_palette = [(210, 45, 45), (30, 115, 210), (30, 150, 80), (155, 70, 180), (220, 130, 20), (20, 150, 160), (180, 50, 110), (90, 90, 90)]
for rank, rid in enumerate(trace_overlay_ids):
    region = trace_by_id[rid]
    if region["page"] != trace_overlay_page:
        continue
    x1, y1, x2, y2, _, _ = region["box_6d"]
    box = (int(x1 * trace_w), int(y1 * trace_h), int(x2 * trace_w), int(y2 * trace_h))
    color = trace_palette[rank % len(trace_palette)]
    trace_draw.rectangle(box, outline=color, width=3)
    trace_draw.text((box[0] + 2, max(0, box[1] - 14)), f"R{rid} · {rank + 1}", fill=color)

fig_trace, ax_trace = plt.subplots(1, 3, figsize=(18, 7))
ax_trace[0].imshow(trace_overlay_image)
ax_trace[0].set_title(f"Page {trace_overlay_page + 1}: top retrieved regions")
ax_trace[0].axis("off")
trace_plot_ids = trace_overlay_ids[:8]
trace_plot_labels = [f"R{rid} · p{trace_by_id[rid]['page'] + 1}" for rid in trace_plot_ids]
trace_plot_scores = [trace_fused.get(rid, 0.0) for rid in trace_plot_ids]
ax_trace[1].barh(trace_plot_labels[::-1], trace_plot_scores[::-1], color="#4776a8")
ax_trace[1].set_title("Hybrid retrieval (RRF) score")
ax_trace[1].set_xlabel("Reciprocal-rank fusion score")
ax_trace[1].grid(axis="x", linestyle="--", alpha=0.3)
trace_gate_ids = [region["id"] for region in trace_prompt_regions[:10]]
trace_gate_labels = [f"R{rid} · p{trace_by_id[rid]['page'] + 1}" for rid in trace_gate_ids]
trace_gate_x = np.arange(len(trace_gate_ids))
ax_trace[2].bar(trace_gate_x, [trace_alpha_v[rid] for rid in trace_gate_ids], label="Visual gate", color="#e28b45")
ax_trace[2].bar(trace_gate_x, [trace_alpha_s[rid] for rid in trace_gate_ids], bottom=[trace_alpha_v[rid] for rid in trace_gate_ids], label="Text gate", color="#548e65")
ax_trace[2].set_xticks(trace_gate_x)
ax_trace[2].set_xticklabels(trace_gate_labels, rotation=45, ha="right", fontsize=8)
ax_trace[2].set_ylim(0, 1.05)
ax_trace[2].set_title("Modality gate weights (diagnostic)")
ax_trace[2].legend(fontsize=8)
fig_trace.suptitle(f"UDoc++ processing trace · {TRACE_DOC_ID} · {trace_query[:100]}")
fig_trace.tight_layout()
trace_fig_path = Path(WORK_DIR) / "figures" / "udoc_processing_trace.png"
fig_trace.savefig(trace_fig_path, dpi=220, bbox_inches="tight")
plt.show()

# Show the exact selected page set and a short excerpt of the text placed into the prompt.
display(Markdown(
    "**VLM image pages:** " + (", ".join(str(page + 1) for page in trace_visual_pages) if trace_visual_pages else "none")
    + "  \n**Prompt text excerpt:**  \n" + (trace_text_context[:1400].replace("\n", "  \n") if trace_text_context else "(no extracted text context)")
))
if not trace_saved.empty:
    trace_display_cols = [col for col in ("mode", "pred", "anls", "vis_pages", "retried", "latency_s") if col in trace_saved.columns]
    display(trace_saved[trace_display_cols])
else:
    print("No saved answers matched this example; run the evaluation cell to populate prediction metrics.")

trace_summary = {
    "doc_id": TRACE_DOC_ID, "query": trace_query,
    "reference_answers": trace_qa.get("answers", []),
    "needs_vision": trace_qa.get("needs_vision"),
    "page_count": len(trace_doc["pages"]), "region_count": len(trace_regions),
    "ocr_pages_1based": trace_ocr_pages,
    "top_dense_region_ids": list(trace_dense_rank),
    "top_bm25_region_ids": list(trace_sparse_rank),
    "seed_region_ids": trace_seed_ids,
    "graph_added_region_ids": trace_graph_added_ids,
    "visual_pages_1based": [page + 1 for page in trace_visual_pages],
    "prompt_region_ids": [region["id"] for region in trace_prompt_regions],
    "nli_retry_flags": trace_retry_status,
    "saved_predictions": trace_saved.to_dict(orient="records") if not trace_saved.empty else [],
    "figure": str(trace_fig_path),
}
trace_json_path = Path(WORK_DIR) / "figures" / "udoc_processing_trace.json"
trace_json_path.write_text(json.dumps(trace_summary, indent=2, default=str), encoding="utf-8")
print(f"Saved processing trace figure: {trace_fig_path}")
print(f"Saved machine-readable trace: {trace_json_path}")
