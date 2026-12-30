# UDoc++ Thesis Experiments

**A modular, restartable notebook workflow for document understanding and long-document question answering.**

The repository keeps one end-to-end Jupyter notebook as the experiment entry point and moves each stage into a small, ordered Python module. The notebook owns the live session: it selects stages, shares model and dataset objects between them, and displays metrics, figures, traces, and the interactive PDF demonstration.

![UDoc++ repository architecture and experiment flow](docs/architecture.svg)

> The flow diagram above shows the repository and stage dependencies. [The detailed model diagram](UDoc_Thesis_Architecture_Detailed.png) shows the shared visual, text, and geometry-aware region model and the long-document QA path.

## What this project does

UDoc++ studies document understanding at the level of page regions. It represents a region with its image content, extracted text, bounding-box geometry, and relationships to other regions. The shared representation supports two experiments:

1. **Track 1 — document entity classification.** Train and compare baseline, spatial-bias, LoRA/visual-pooling, and full UDoc++ variants on FUNSD and CORD. Choose model checkpoints using validation weighted F1 and report test metrics.
2. **Track 2 — long-document visual question answering.** Prepare document-question datasets, parse PDF pages into regions, train a region retriever and visual/text modality gate on training documents, index held-out documents, and evaluate several answer-context conditions with a vision-language model.

Track 2 uses document-disjoint training and evaluation data. Evaluation answers are not used to build the retrieval index. The QA path combines dense region retrieval and BM25 lexical retrieval with reciprocal-rank fusion, optionally expands evidence over the document graph, chooses visual and text context, and sends selected context to Qwen3-VL. A DeBERTa MNLI verifier can trigger a retry with expanded evidence.

## Start here

Open `UDoc_Thesis_End_to_End.ipynb` in the environment that has the project’s research dependencies. Its first markdown cell summarizes stage selection; the controller cell defines `RUN_STAGES` and calls the stage runner. Run the notebook cells from the top so imports, shared state, and display helpers are initialized in order.

Set `RUN_STAGES` in the controller cell:

```python
RUN_STAGES = ["all"]                 # full workflow
RUN_STAGES = ["track1_train"]        # setup + Track 1 data/model + training
RUN_STAGES = ["retriever_train"]     # setup + required Track 1/PDF preparation + retriever
RUN_STAGES = ["qa_eval"]             # prerequisites + indexing + QA evaluation
RUN_STAGES = ["reports"]             # prerequisites + evaluation + report figures/tables
RUN_STAGES = ["interactive"]         # prerequisites + interactive uploaded-PDF QA widget
```

Stage selection automatically includes dependencies and returns them in workflow order. Use `"all"` (or an empty selection) for every stage. A stage already completed in the current kernel is skipped. To execute it again in the same session, restart the kernel and rerun the controller. To continue after a process or allocation interruption, start a fresh kernel and rerun the selected stage; disk checkpoints and caches are managed separately from the in-kernel skip marker.

## Stage reference

| Stage | Purpose | Dependencies |
| --- | --- | --- |
| `setup` | Check the research environment, create output/cache directories, choose device and precision, seed random generators, and establish configuration. | — |
| `track1_data` | Load and prepare FUNSD and CORD document entity recognition data. | `setup` |
| `model` | Define/load the shared UDoc++ model and tokenizer used by the experiments. | `setup` |
| `track1_train` | Train or reuse the Track 1 ablation checkpoints; compute classification metrics and figures. | `track1_data`, `model` |
| `track2_data` | Prepare MMLongBench-Doc and MP-DocVQA inputs and persist the document-disjoint manifests. | `setup` |
| `pdf_parse` | Render and parse documents, extract text/layout regions, use OCR when available, and build cross-page graphs. | `track2_data` |
| `retriever_train` | Train or reuse the retrieval and modality-gate checkpoint using training evidence. | `track1_train`, `pdf_parse` |
| `index` | Encode held-out documents and create dense and lexical retrieval indexes. | `retriever_train` |
| `qa_eval` | Run the QA conditions, save resumable prediction progress, and calculate evaluation metrics. Requires CUDA. | `index` |
| `reports` | Export thesis tables, summaries, comparisons, and report plots from saved results. | `qa_eval` |
| `showcase` | Display selected document examples and the processing trace using existing outputs. | `index`, `qa_eval`, `reports` |
| `interactive` | Add a notebook widget for uploading a PDF and asking a question with the trained pipeline. | `index` |

## Runtime configuration

Set environment variables **before starting the notebook kernel**. `setup` reads them once and stores effective settings in notebook variables.

| Variable | Purpose | Default |
| --- | --- | --- |
| `OUTPUT_ROOT` | Root for model checkpoints, data, caches, predictions, tables, and figures. | `/scratch/m25mac003/omnidoc_outputs` when that project scratch path exists; otherwise `~/omnidoc_outputs` |
| `WORK_DIR` | Legacy fallback for `OUTPUT_ROOT`. | Used only when `OUTPUT_ROOT` is unset. |
| `UDOC_FAST_CHECK` | Enable small smoke-run limits for dataset sizes and epochs. | `0` |
| `UDOC_TRACK1_EPOCHS` | Track 1 epoch target. | `30` (`2` in fast-check mode) |
| `UDOC_RETRIEVER_EPOCHS` | Retriever epoch target. | `30` (`2` in fast-check mode) |
| `UDOC_RETRIEVER_CHECKPOINT_EVERY` | Save retriever progress every this many QA examples. | `25` |
| `UDOC_VLM_ID` | Hugging Face model identifier for the QA vision-language model. | `Qwen/Qwen3-VL-4B-Instruct` |
| `UDOC_VLM_4BIT` | Request 4-bit VLM loading when set to `1`. | `0` |
| `UDOC_TRACE_DOC_ID` | Select a document for the showcase processing trace. | First available trace document |
| `UDOC_TRACE_QUERY_INDEX` | Select a query within the trace document. | `0` |

`UDOC_FAST_CHECK=1` is for smoke checks only; its metrics are not thesis results. Track 1 and CPU-side preparation may run without CUDA where dependencies allow. **Track 2 VLM QA evaluation explicitly requires a CUDA allocation.** The setup stage reports the detected device and GPU. Use the established CUDA-enabled PyTorch environment on the cluster; do not replace its PyTorch or torchvision installation as part of notebook setup.

## Output and resume behavior

All generated data and model artifacts live under `OUTPUT_ROOT` (referred to as `WORK_DIR` in notebook cells). This keeps large downloads, caches, intermediate PDFs, and results out of the source tree.

| Output | Examples |
| --- | --- |
| `checkpoints/` | Track 1 model checkpoints, `best_udoc_plus.pt`, and retriever training/completion checkpoints. |
| `cache/` | Prepared Track 2 data, per-document parsed data, model/dataset downloads, OCR files, and Matplotlib cache. |
| `pdfs/` | Downloaded or materialized source PDFs and interactive uploads. |
| `figures/` | Training comparisons, confusion matrices, Focus-Canvas examples, and QA/report plots. |
| Root-level result files | Track 1/Track 2 summaries, detailed metrics, manifests, predictions, query logs, run metadata, and thesis LaTeX tables. |

Track 1 and retriever checkpoints include run signatures so completed compatible runs can be reused and incompatible resumes can be rejected. Retriever progress is checkpointed at the configured QA interval and epoch boundaries. Evaluation appends question-level progress to `track2_evaluation_progress.jsonl`, which allows already completed examples to be reused. Prepared Track 2 data and parsed documents use signatures and per-document cache files. Atomic file replacement is used for supported checkpoint and metadata writes to reduce the chance of leaving a partial artifact after interruption.

If a run stops, request or enter a new allocation as needed, set the same `OUTPUT_ROOT` and compatible run settings, restart the kernel, and run the desired stage again. Changing dataset limits, model IDs, or training settings can invalidate a checkpoint; the stage reports compatibility errors rather than silently treating mismatched state as a valid resume. Checkpoint files are experiment outputs and should be retained with the run if reproducibility matters.

## Repository map

```text
.
├── UDoc_Thesis_End_to_End.ipynb   # Single notebook controller and live results
├── UDoc_Thesis_Architecture_Detailed.png  # Detailed model + QA pipeline figure
├── README.md                      # Project and operating guide
├── docs/
│   ├── architecture.svg           # Repository-level architecture and flow
│   └── superpowers/
│       ├── specs/                 # Modularization design record
│       └── plans/                 # Implementation plan
├── udoc/
│   ├── controller.py              # Stage registry, dependency closure, execution
│   ├── artifacts.py               # Atomic writes, signatures, resume helpers
│   ├── packing.py                 # Compact page-index helper
│   └── stages/                    # Ordered notebook-executed implementation
│       ├── 00_environment.py
│       ├── 10_track1_data.py
│       ├── 20_model.py
│       ├── 30_track1_training.py
│       ├── 40_track2_data.py
│       ├── 50_pdf_pipeline.py
│       ├── 60_retriever_training.py
│       ├── 70_index.py
│       ├── 80_evaluation.py
│       ├── 90_reporting.py
│       ├── 95_showcase.py
│       └── 99_interactive.py
└── tests/                         # Lightweight controller, artifact, packing checks
```

The stage files are executed in the notebook’s global namespace so objects such as loaded datasets, models, indexes, and result tables remain available to later stages and notebook display cells. `udoc/controller.py` owns the stage order and dependency map; the numeric stage filenames reinforce the same execution order. `udoc/artifacts.py` contains shared persistence and checkpoint utilities. `udoc/packing.py` holds a focused document packing helper.

## Dependencies and environment

The setup stage checks for the stack used by the notebook, including NumPy, pandas, Matplotlib, PyTorch/torchvision, Hugging Face datasets/transformers/PEFT, PyMuPDF, FAISS, rank-bm25, NetworkX, OpenCV, Pillow, scikit-learn, and Hugging Face Hub. EasyOCR is optional: without it, pages with sparse extracted text use visual placeholders. Models and datasets may be downloaded from Hugging Face on first use, so network access and sufficient cache/output storage are needed in the run environment.

There is no `requirements.txt` in this repository snapshot. Use the existing project/cluster environment and its CUDA-compatible PyTorch stack; install missing non-Torch packages in accordance with that environment’s setup. The notebook fails early with a list of missing required packages. The VLM and NLI model IDs are configurable or specified in `udoc/stages/00_environment.py`.

## Reading the diagrams

- [Repository and experiment flow](docs/architecture.svg) — controller, stage groups, dependency edges, persistence, and CUDA boundary.
- [Detailed UDoc++ architecture and long-document QA pipeline](UDoc_Thesis_Architecture_Detailed.png) — region representations, model pathways, retrieval, evidence selection, answer generation, verification, and evaluation.

## Verification

The repository includes focused tests for stage dependency resolution, artifact/checkpoint helpers, and compact document page indexing. Run tests from the repository root in an environment with Python and the required test dependencies:

```powershell
python -m unittest discover -s tests -v
```

The source code in this repository is not a substitute for a completed experiment run. A successful lightweight test does not establish GPU training or VLM evaluation results; those require the configured research environment and CUDA allocation.

## Research-use notes

The notebook contains data loading, training, and evaluation code for thesis experiments. For published or compared results, retain the run metadata and dataset manifests, record the effective settings, and distinguish full runs from fast-check smoke runs. The metrics and figures are generated from the outputs of the selected run; they should be interpreted alongside the experiment protocol and its source data.
