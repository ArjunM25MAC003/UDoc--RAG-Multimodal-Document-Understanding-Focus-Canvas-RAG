# UDoc++ Architecture and Workflow

This guide describes the code in `UDoc_Thesis_End_to_End.ipynb` and its Colab counterpart. Both notebooks implement the same research workflow with runtime-specific setup. The main notebook is organized into sections rather than imported Python modules.

## 1. System overview

The project has two connected phases:

1. **Phase 1 learns document-region representations and classifies regions.** The full UDoc++ model trained on FUNSD provides the initialization used by the Phase 2 retriever.
2. **Phase 2 parses long documents, retrieves evidence for a question, selects text and visual context, and generates an answer.**

```mermaid
flowchart TD
    subgraph P1[Phase 1 — region classification]
        F[FUNSD forms] --> AD[Region adapters]
        C[CORD-v2 receipts] --> AD
        AD --> R[Text + image ROI + 6-D region boxes]
        R --> V[Visual encoder: ConvNeXt-Tiny + ROIAlign]
        R --> T[Text encoder: BGE + optional LoRA / visual pooling]
        R --> S[Geometry and spatial relations]
        V --> X[Dual-stream spatial-gated blocks]
        T --> X
        S --> X
        X --> G[Visual/text modality gate]
        G --> CL[Region-classification head]
        CL --> CK[Validation-selected full FUNSD checkpoint]
    end

    subgraph P2[Phase 2 — document QA]
        MM[MMLongBench-Doc PDFs] --> PARSE[Render, extract text/figures, OCR]
        MP[MP-DocVQA page images] --> PDF[Assemble local PDFs]
        PDF --> PARSE
        PARSE --> GRAPH[Cross-page document graph]
        CK --> RET[Warm-start UDoc++ retriever and gate]
        GRAPH --> IDX[Dense FAISS + sparse BM25 indexes]
        RET --> IDX
        Q[Question] --> HYB[Hybrid retrieval / reciprocal-rank fusion]
        IDX --> HYB
        HYB --> EXP[One-hop graph expansion]
        GRAPH --> EXP
        EXP --> GATE[Query-conditioned visual/text gate]
        GATE --> FC[Focus-Canvas and selected evidence]
        FC --> VLM[Qwen3-VL answer generation]
        GATE --> VLM
        VLM --> VERIFY[DeBERTa NLI evidence check]
        VERIFY --> OUT[Answer, metrics, logs, and figures]
    end
```

## 2. Phase 1 — UDoc++ region understanding

### 2.1 Input representation

The dataset adapters create one training sample per document image. Each sample contains:

- an RGB page resized to 512 × 512 and normalized with ImageNet statistics;
- a list of text regions (FUNSD entities or CORD receipt lines);
- one normalized six-dimensional box per region: `(x1, y1, x2, y2, width, height)`;
- a target class for every region.

FUNSD BIO tags are grouped into four local classes: `other`, `header`, `question`, and `answer`. CORD-v2 categories are mapped from the training split and reused for test evaluation.

### 2.2 Multimodal encoder

The `UDocPlus` model builds and fuses three kinds of information:

- **Visual features:** ConvNeXt-Tiny processes each page. `roi_align` pools a 3 × 3 visual feature from each region box.
- **Text features:** BGE produces token representations. In the LoRA/VPool variants, the model applies low-rank adaptation and pools text tokens using visual-region features as a guide.
- **Layout features:** the six box values are projected into the shared hidden space. Pairwise features include horizontal/vertical offsets, relative width/height, IoU, same-row, same-column, same-page, and optional cross-page bridge relationships.

The visual and text streams exchange information through four spatial-gated blocks. A learned spatial-bias network adds layout relations to attention. The modality gate returns visual and text weights (`alpha_v`, `alpha_s`); the query-conditioned version uses the supplied query embedding, or a learned default query for classification. The concatenated stream representation feeds the classifier and a normalized retrieval projection.

The region-classification objective combines cross-entropy with the similarity-preserving visual-language alignment term implemented in `udoc_plus_loss`.

### 2.3 Ablations and evaluation

Each dataset runs four controlled variants:

| Variant | Spatial bias | LoRA + visual-guided pooling | Query-conditioned gate |
| --- | --- | --- | --- |
| `0_UDoc_Baseline` | No | No | No |
| `1_Plus_SpatialBias` | Yes | No | No |
| `2_Plus_LoRA_VPool` | Yes | Yes | No |
| `3_UDocPlus_Full` | Yes | Yes | Yes |

A deterministic 10% validation portion is carved from the selected training pool. The highest validation weighted-F1 checkpoint is kept; held-out test metrics are then reported. The full FUNSD checkpoint is also saved as the Phase 2 retriever initialization.

## 3. Phase 2 — long-document data preparation

### 3.1 Document-disjoint sampling

MMLongBench-Doc supplies PDF documents and question/answer annotations. MP-DocVQA supplies page images; selected pages are assembled into local PDFs so both sources can use the same parser. Splitting is performed by document ID to prevent questions about a training document from appearing in evaluation.

The notebook uses a fixed seed and a 60/40 document split. The configured sample caps are in the environment/configuration cell and are recorded in `run_metadata.json`; actual accepted counts may be lower because of filtering or failed downloads.

### 3.2 PDF parsing and graph construction

The parser renders up to 60 pages per PDF at 120 DPI, resizes large pages, extracts embedded text and image blocks, and uses EasyOCR when a page contains too little embedded text. It builds region metadata with page IDs, text, type, extraction source, and normalized boxes.

The cross-page graph links regions using reading order, headings/captions, continuations, and explicit references. Its adjacency matrix is passed into the model as a bridge feature. The Focus-Canvas visualization keeps selected regions clear and reduces emphasis on the rest of the page.

## 4. Phase 2 — retrieval, gating, and answer generation

### 4.1 Retriever warm start and document indexes

The retriever starts from the saved full FUNSD UDoc++ weights. Training uses positive answer-bearing regions selected from the training documents; the gate supervision is derived from available evidence labels or the parsed type of the answer-bearing region.

For each held-out document, region embeddings are indexed in FAISS with inner-product search. A BM25 index provides a separate lexical ranking. For a question, the code combines dense and sparse ranks with reciprocal-rank fusion, takes up to five seed regions, and expands them by one graph hop.

### 4.2 Query-conditioned visual evidence

The retriever runs the document regions with the question embedding and returns visual/text gate weights for each region. Up to 48 top regions are assembled into text context. Pages with visual-gate preference (or table/figure regions) can be rendered as Focus-Canvas images; the RAG path sends up to three visual pages to Qwen3-VL.

If the result is insufficient or the evidence check fails under the configured condition, the evaluation path can retry with a wider, two-hop graph expansion.

### 4.3 Answer modes and metrics

The same selected evaluation questions are evaluated in four modes:

- `text_only`: retrieved text without page images;
- `full_page`: the top-ranked pages as images;
- `cropped`: image crops around high-ranked regions;
- `udoc_plus_rag`: retrieved text and gate-selected Focus-Canvas pages.

The notebook records ANLS, context evidence-page recall, visual-page count, latency, retry status, source, query, prediction, and reference answers. These measurements are for the notebook's selected split; they should not be described as official test-set scores unless the official protocol is followed.

## 5. Notebook cell order

Run the selected notebook cells from top to bottom in one kernel:

1. **Environment/configuration:** set `WORK_DIR`, cache paths, device, mixed precision, model IDs, sample limits, and epochs.
2. **Track 1 data:** load FUNSD and define the CORD adapter.
3. **Model:** define spatial features, gated blocks, UDocPlus, loss, and text tokenizer.
4. **Track 1 training:** train four ablations on each dataset, select by validation, test, and export metrics.
5. **Track 2 data:** select/download documents, assemble MP-DocVQA PDFs, and create document-disjoint question manifests.
6. **PDF pipeline:** parse selected PDFs, build graphs, and render a Focus-Canvas preview.
7. **Retriever training:** initialize from the full FUNSD checkpoint and train retrieval/gating.
8. **Index/model loading:** build held-out document indexes; load Qwen3-VL and the NLI verifier.
9. **Evaluation:** run the four answer modes and write per-question logs.
10. **Reporting:** aggregate tables, figures, and run metadata.

## 6. Configuration and run boundaries

In the current notebooks, the configuration cell sets `FAST_CHECK = True`. Set it to `False` for the full configured limits. The full defaults are 20 Track 1 epochs, 10 retriever epochs, full Track 1 splits, up to 60 MMLongBench documents, up to 250 MP-DocVQA samples, and up to 300 evaluation questions per source. Change the `CFG` epoch values in that same cell when an experiment requires a different target, such as 30 epochs.

The cluster notebook writes to `OUTPUT_ROOT` (defaulting to the configured scratch folder when present). The Colab notebook defaults to Google Drive storage. Use one stable output directory per experiment and preserve its manifests and metadata.

The current standalone notebooks save best Track 1 weights and the final retriever state, but their training loops do not persist a full optimizer/RNG state for guaranteed mid-epoch continuation. A model checkpoint supports inference and initialization; it does not by itself guarantee that an interrupted epoch can resume exactly.

## 7. Output map

Main output files include:

- `checkpoints/best_udoc_plus_<dataset>_<variant>.pt` — best validation model per Track 1 variant;
- `checkpoints/best_udoc_plus.pt` — shared full FUNSD initialization for Phase 2;
- `checkpoints/udoc_plus_rag.pt` — final retriever/gate state;
- `track1_ablation_summary.csv` and `track1_detailed_metrics.json` — Track 1 results;
- `track2_train_manifest.jsonl` and `track2_eval_manifest.jsonl` — selected split records;
- `track2_query_logs.csv` and `track2_predictions.jsonl` — detailed Track 2 outputs;
- `track2_summary.csv`, LaTeX tables, and figures — aggregate reporting;
- `run_metadata.json` — configuration, device, model IDs, counts, split IDs, and output root;
- `figures/fig2_focus_canvas_preview.png` and `figures/focus_canvas_examples/` — visual evidence previews.

## 8. Scope and limitations

- The model predicts dataset-specific region classes; FUNSD and CORD use different label vocabularies.
- EasyOCR and PDF rendering can fail or return incomplete text for damaged, rotated, or low-quality pages.
- Dataset revisions and sample caps affect the selected records and therefore the resulting metrics.
- VLM answers and NLI checks are model outputs, not guarantees of factual correctness.
- The 4B VLM, NLI model, OCR, and document parsing can require substantial GPU time and storage.
- Dataset and model terms apply to downloaded data and weights. Do not publish private uploads or cluster credentials.

