# UDoc++ Thesis Experiments

The project evaluates UDoc++ on two tracks: document-region classification (FUNSD and CORD-v2) and long-document question answering (MMLongBench-Doc and MP-DocVQA). The central entry point is `UDoc_Thesis_End_to_End.ipynb`; reusable implementation is split into the local `udoc/` package. Notebook cells remain in the notebook kernel, so reports, plots, traces, and the uploaded-PDF demonstration are still displayed there.

## Run the workflow

Open the notebook from this project folder and run its controller cell. It defaults to `RUN_STAGES = ["all"]` and executes the complete workflow. To work in smaller GPU allocations, change `RUN_STAGES` to a stage or list of stages. Dependencies run automatically. For example, `["track1_train"]` runs setup, Track 1 data/model preparation, and Track 1 training; `["retriever_train"]` includes the prerequisites and retriever training; `["qa_eval"]` runs through indexing and QA evaluation.

| Stage | Work |
| --- | --- |
| `setup` | Environment checks, cache/output paths, device and run configuration |
| `track1_data` / `model` | FUNSD/CORD adapters and UDoc++ model |
| `track1_train` | Four ablations, validation selection, test metrics |
| `track2_data` / `pdf_parse` | Document-disjoint QA sampling, PDF conversion, parsing, OCR and graph construction |
| `retriever_train` | Retriever and visual-gate training |
| `index` / `qa_eval` | Evaluation indexes, VLM/NLI loading, answer modes and predictions |
| `reports` | Thesis tables, metrics, plots and literature context |
| `showcase` / `interactive` | Document showcase, processing trace, and uploaded-PDF Q&A |

The package is split by workflow responsibility: stage scripts live in `udoc/stages/`, checkpoint/cache helpers in `udoc/artifacts.py`, and stage ordering/dependencies in `udoc/controller.py`. The controller executes selected stages in notebook globals to preserve the existing cross-stage objects and notebook output.

## GPU time limits and resume

Track 1 writes atomic checkpoints at epoch boundaries under `OUTPUT_ROOT/checkpoints/`. Completed Track 1 models and the final retriever are tagged with a signature of their data and model settings; reopening the notebook skips training when a matching checkpoint has already reached the requested epoch count. If a run was interrupted, the resume checkpoint continues from its last saved progress. Retriever training saves the model, optimizer, scaler, QA order, and random states every 25 QAs by default, so it can resume inside a long epoch. Change the interval with `UDOC_RETRIEVER_CHECKPOINT_EVERY`; lower values lose less work after interruption but spend more time writing checkpoints. Track 2 evaluation appends each completed question to `track2_evaluation_progress.jsonl`, so an interrupted evaluation skips completed questions and rebuilds the normal CSV/JSONL exports on restart. If a Slurm allocation expires, restart the notebook kernel in the next allocation and rerun the selected stage. The checkpoint checks dataset/sample selection and model variant; incompatible settings stop with an explanation instead of silently loading the wrong state. Increase training duration through environment variables before starting Jupyter:

- `UDOC_TRACK1_EPOCHS`: Track 1 epochs per model/dataset (default 10; smoke run defaults to 2).
- `UDOC_RETRIEVER_EPOCHS`: retriever epochs (default 10; smoke run defaults to 2).
- `UDOC_RETRIEVER_CHECKPOINT_EVERY`: retriever QA interval for resumable checkpoints (default 25).
- `UDOC_FAST_CHECK=1`: use small smoke-run sample limits; these scores are not thesis results.
- `OUTPUT_ROOT`: cache, checkpoint, and result directory. The configured scratch location is used when available, otherwise `~/omnidoc_outputs`.
- `UDOC_PROJECT_ROOT`: set this if Jupyter is launched outside the project folder.
- `UDOC_VLM_ID` and `UDOC_VLM_4BIT=1`: select the VLM and optional 4-bit loading (requires the existing `bitsandbytes` installation).

Track 2 sample preparation and PDF parsing are cached below `OUTPUT_ROOT/cache/`. Parsed PDFs are also saved one document at a time, so an interrupted parse can reuse completed documents. Caches are reused only when sample settings, source PDFs, parser settings, and OCR availability match. EasyOCR is optional: when unavailable, scanned pages are kept as visual placeholders for the multimodal path. Recoverable MuPDF diagnostics are summarized in notebook output and written to `OUTPUT_ROOT/mupdf_pdf_diagnostics.log`. Retriever packing now transfers only pages referenced by the selected region window and caches recent page transforms and region tokenization. Checkpoints and caches are safe to discard if they are stale; doing so requires rerunning the corresponding work.

## Environment and outputs

Use the cluster's preconfigured CUDA-enabled environment. The notebook does not install packages or replace the environment's CUDA PyTorch/torchvision. Track 1 can be inspected and run on CPU, but Track 2 VLM evaluation requires a CUDA Slurm allocation. Dataset/model downloads, OCR, training, and VLM evaluation can take substantial time.

All generated artifacts are written under `OUTPUT_ROOT`: Hugging Face/PyTorch caches, checkpoints, converted PDFs, parsed-document cache, per-track metrics, predictions, figures, tables, and `run_metadata.json`. Keep each experiment's output directory with its run metadata and split manifests so results remain traceable.
