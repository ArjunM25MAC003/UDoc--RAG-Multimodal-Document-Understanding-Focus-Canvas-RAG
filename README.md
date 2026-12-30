# UDoc++ Thesis Experiments

UDoc++ is a document understanding and visual question answering research project implemented in two standalone Jupyter notebooks. It combines region-level multimodal classification (Phase 1) with long-document evidence retrieval and visual QA (Phase 2).

> **Research status:** this repository contains an experimental thesis pipeline. Results depend on the selected data samples, dataset revisions, runtime settings, and trained checkpoints. Treat smoke-run metrics as debugging output, not benchmark claims.

## Notebooks

| Notebook | Intended runtime | Purpose |
| --- | --- | --- |
| [`UDoc_Thesis_End_to_End.ipynb`](UDoc_Thesis_End_to_End.ipynb) | University Slurm GPU cluster | Main end-to-end workflow using the cluster's existing CUDA-enabled Python environment and scratch storage. |
| [`UDoc_Thesis_End_to_End_Colab.ipynb`](UDoc_Thesis_End_to_End_Colab.ipynb) | Google Colab | Colab-oriented setup, Drive persistence, and GPU workflow. |

The notebooks are standalone: model, data, training, parsing, retrieval, evaluation, and reporting code is organized into notebook sections. Run the selected notebook from top to bottom in one kernel. The cluster notebook should use the preconfigured `omnidoc` environment; do not replace its CUDA PyTorch/torchvision build.

## What the pipeline does

**Phase 1 — region understanding.** FUNSD forms and CORD-v2 receipts are converted into text regions with normalized page boxes. UDoc++ combines image features, text features, and layout relations to predict a class for each region. Four variants are evaluated per dataset: baseline, spatial bias, spatial bias plus LoRA/visual-guided pooling, and the full query-gated model.

**Phase 2 — long-document QA.** MMLongBench-Doc PDFs and MP-DocVQA page images are prepared with document-disjoint train/evaluation splits. The PDF pipeline renders pages, extracts text and visual regions, uses EasyOCR for sparse-text pages, and constructs cross-page relation graphs. A UDoc++ retriever combines dense FAISS and sparse BM25 rankings, expands candidates through the graph, and uses a visual/text gate to choose evidence. Qwen3-VL answers from the selected evidence; a DeBERTa NLI verifier can trigger a wider retrieval retry.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the model design, workflow diagrams, evaluation protocol, and artifact reference.

## Run on the university GPU cluster

1. Connect to the cluster and request an interactive GPU allocation using the command required by your account and partition. For example:

   ```bash
   srun --partition=mtech --gres=gpu:1 --cpus-per-task=4 --time=02:00:00 --pty bash -l
   ```

2. On the allocated compute node, activate the existing environment and set scratch output before starting Jupyter:

   ```bash
   module load python/3.10.pytorch
   source ~/venvs/omnidoc/bin/activate
   cd ~/udocnotebook
   export OUTPUT_ROOT=/scratch/$USER/omnidoc_outputs
   python -m jupyter lab --no-browser --ip=0.0.0.0 --port=8888
   ```

3. Connect VS Code/Jupyter to the server on the allocated node and open `UDoc_Thesis_End_to_End.ipynb`.
4. In the first configuration cell, set `FAST_CHECK = False` for the full configured sample limits. Run all cells in order.
5. Keep `OUTPUT_ROOT` stable between sessions so checkpoints and generated artifacts are found again.

Use the Slurm time limit allowed by the cluster. Track 1 and retriever training can be expensive; the current standalone notebook saves model checkpoints, but does not save a complete optimizer/RNG resume state at every mid-epoch step. A saved model checkpoint is not the same as guaranteed mid-epoch resume support.

## Run in Colab

Open `UDoc_Thesis_End_to_End_Colab.ipynb`, select a GPU runtime, and follow its setup/Drive instructions. Its first cells install the research libraries and configure persistent output storage. Review the VLM quantization option for the available GPU memory before running Track 2.

## Smoke run and thesis-scale settings

Both notebooks currently initialize `FAST_CHECK = True` in the environment/configuration cell. Change it to `False` before running a thesis-scale experiment. The configuration block then uses these defaults:

| Setting | Smoke run (`FAST_CHECK=True`) | Full configured run (`FAST_CHECK=False`) |
| --- | ---: | ---: |
| Track 1 epochs per variant/dataset | 2 | 20 |
| Track 1 training examples | 32 | Full split |
| Track 1 test examples | 24 | Full split |
| MMLongBench-Doc document cap | 10 | 60 |
| Retriever epochs | 2 | 10 |
| MP-DocVQA sample cap | 24 | 250 |
| Track 2 evaluation question cap | 40 per source | 300 per source |

These are configuration caps; filtering, downloads, and valid annotations can reduce the final counts. For a 30-epoch experiment, edit `track1_epochs` and `retriever_epochs` in the same configuration cell. Keep the chosen settings fixed throughout an experiment and record them with the results.

## Outputs

The notebook writes to `OUTPUT_ROOT` (called `WORK_DIR` inside the notebook):

| Artifact | Purpose |
| --- | --- |
| `checkpoints/` | Best Track 1 checkpoints, the shared FUNSD full-model initialization, and final retriever checkpoint. |
| `cache/` | Dataset/model/library caches used to reduce repeated downloads and preparation. |
| `pdfs/` | Downloaded or converted Track 2 PDFs. |
| `figures/` | Confusion matrices, comparison charts, Focus-Canvas previews/examples, and evaluation plots. |
| `track1_ablation_summary.csv` | Compact Track 1 F1 summary. |
| `track1_detailed_metrics.json` | Track 1 per-class metrics and confusion matrices. |
| `track2_train_manifest.jsonl`, `track2_eval_manifest.jsonl` | The selected question records and split membership. |
| `track2_query_logs.csv`, `track2_predictions.jsonl` | Per-question answers, modes, scores, evidence/context pages, latency, and retry data. |
| `track2_summary.csv` | Aggregate Track 2 results by source and answer mode. |
| `run_metadata.json` | Device, configuration, dataset counts/IDs, model IDs, and output location. |

Do not commit these generated artifacts, dataset documents, checkpoints, or caches to GitHub. Keep the manifests and metadata with a final experiment so the sampled run can be described and audited.

## Evaluation and interpretation

Track 1 reports weighted and macro F1, per-class precision/recall/F1, and confusion matrices. Track 2 compares `text_only`, `full_page`, `cropped`, and `udoc_plus_rag` on the same selected evaluation questions. It reports ANLS, evidence-page recall for pages included in the model context, visual pages sent, latency, and NLI retry rate.

The full-page and cropped conditions are VLM baselines. The notebook's local sample protocol is not automatically equivalent to an official benchmark test protocol. Compare modes on the same selected questions, and state the sample caps, split strategy, model IDs, and metrics when reporting results.

## Data and model sources

- [FUNSD](https://huggingface.co/datasets/nielsr/funsd-layoutlmv3)
- [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
- [MMLongBench-Doc](https://huggingface.co/datasets/yubo2333/MMLongBench-Doc)
- [MP-DocVQA](https://huggingface.co/datasets/lmms-lab/MP-DocVQA)
- Text encoder: `BAAI/bge-base-en-v1.5`
- Default VLM: `Qwen/Qwen3-VL-4B-Instruct`
- NLI verifier: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`

Follow each dataset and model's license and access terms. Do not publish private or institution-restricted PDFs, tokens, credentials, or user uploads.

