from collections import defaultdict
from huggingface_hub import HfApi, hf_hub_download
from datasets import load_dataset
from PIL import Image
from udoc.artifacts import atomic_pickle_dump, checkpoint_signature, load_pickle


def parse_list_str(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        parsed = ast.literal_eval(str(value).strip())
        return list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
    except (ValueError, SyntaxError):
        return [str(value)]


VISION_KEYS = ("table", "chart", "figure", "layout", "image", "diagram")
_track2_cache_path = Path(WORK_DIR) / "cache" / "track2_prepared.pkl"
_track2_cache_signature = checkpoint_signature({
    "version": 1, "seed": 42, "mmlong_max_docs": CFG["mmlong_max_docs"],
    "mp_docvqa_max_samples": CFG["mp_docvqa_max_samples"],
    "max_eval_qas": CFG["max_eval_qas"], "train_ratio": CFG["train_ratio"],
})
_track2_cache = None
if _track2_cache_path.exists():
    try:
        _track2_cache = load_pickle(_track2_cache_path)
    except (OSError, EOFError, pickle.PickleError, AttributeError, ValueError, ImportError):
        _track2_cache = None

if (
    _track2_cache
    and _track2_cache.get("signature") == _track2_cache_signature
    and all(Path(path).is_file() for path in _track2_cache["local_pdfs"].values())
):
    train_qas = _track2_cache["train_qas"]
    eval_qas = _track2_cache["eval_qas"]
    local_pdfs = _track2_cache["local_pdfs"]
    _data_summary = _track2_cache["summary"]
    mm_train_n, mm_total_docs = _data_summary["mm_train_n"], _data_summary["mm_total_docs"]
    mp_train_n, mp_total_docs = _data_summary["mp_train_n"], _data_summary["mp_total_docs"]
    print(f"Reused Track 2 preparation from {_track2_cache_path}")
else:
    train_qas, eval_qas, local_pdfs = [], [], {}
    
    # MMLongBench-Doc stores the PDF name in doc_id and the files under documents/.
    print("Loading MMLongBench-Doc metadata...")
    mm_ds = load_dataset("yubo2333/MMLongBench-Doc", split="train")
    repo_files = HfApi().list_repo_files("yubo2333/MMLongBench-Doc", repo_type="dataset")
    pdf_map = {os.path.basename(filename): filename for filename in repo_files if filename.lower().endswith(".pdf")}
    mm_by_doc = defaultdict(list)
    for row in mm_ds:
        doc_name = str(row.get("doc_id", "")).strip()
        question, answer = str(row.get("question", "")).strip(), str(row.get("answer", "")).strip()
        if doc_name and doc_name in pdf_map and question and answer and answer.lower() not in ("not answerable", "unanswerable"):
            mm_by_doc[doc_name].append(row)
    mm_docs = sorted(mm_by_doc)
    random.Random(42).shuffle(mm_docs)
    mm_docs = mm_docs[:CFG["mmlong_max_docs"]]
    mm_pdf_dir = Path(WORK_DIR) / "pdfs" / "mmlongbench"
    mm_pdf_dir.mkdir(parents=True, exist_ok=True)
    mm_downloaded = []
    for doc_name in mm_docs:
        try:
            path = hf_hub_download(repo_id="yubo2333/MMLongBench-Doc", filename=pdf_map[doc_name],
                                   repo_type="dataset", local_dir=str(mm_pdf_dir))
        except Exception as exc:
            print(f"Skipping MMLongBench PDF {doc_name}: {exc}")
            continue
        doc_id = f"mmlong::{doc_name}"
        local_pdfs[doc_id] = path
        mm_downloaded.append(doc_name)
    if len(mm_downloaded) < 2:
        raise RuntimeError(f"Need at least two downloadable MMLongBench documents for a document-disjoint split; got {len(mm_downloaded)}.")
    mm_train_n = min(len(mm_downloaded) - 1, max(1, int(len(mm_downloaded) * CFG["train_ratio"])))
    mm_train_docs = set(mm_downloaded[:mm_train_n])
    for doc_name in mm_downloaded:
        for row in mm_by_doc[doc_name]:
            gold_pages = []
            for page in parse_list_str(row.get("evidence_pages")):
                try:
                    page = int(page)
                    if page >= 1:
                        gold_pages.append(page - 1)
                except (TypeError, ValueError):
                    continue
            sources = [str(value).lower() for value in parse_list_str(row.get("evidence_sources"))]
            record = {"doc_id": f"mmlong::{doc_name}", "pdf_path": local_pdfs[f"mmlong::{doc_name}"],
                      "query": str(row["question"]).strip(), "answers": [str(row["answer"]).strip()],
                      "gold_pages": gold_pages, "needs_vision": int(any(k in source for source in sources for k in VISION_KEYS)),
                      "is_cross_page": int(len(set(gold_pages)) > 1), "source": "MMLongBench-Doc"}
            (train_qas if doc_name in mm_train_docs else eval_qas).append(record)
    
    # MP-DocVQA exposes page images rather than a PDF; assemble and persist each document once.
    print("Streaming MP-DocVQA sample...")
    mp_stream = load_dataset("lmms-lab/MP-DocVQA", split="val", streaming=True)
    mp_by_doc, mp_pdf_paths = defaultdict(list), {}
    mp_dir = Path(WORK_DIR) / "pdfs" / "mp_docvqa"
    mp_dir.mkdir(parents=True, exist_ok=True)
    accepted = 0
    for row_index, row in enumerate(mp_stream):
        if accepted >= CFG["mp_docvqa_max_samples"]:
            break
        query = str(row.get("question", "")).strip()
        answers = [str(answer).strip() for answer in parse_list_str(row.get("answers")) if str(answer).strip()]
        if not query or not answers:
            continue
        original_id = str(row.get("doc_id", row.get("document_id", f"row_{row_index}"))).strip()
        doc_id = f"mpdocvqa::{original_id}"
        if doc_id not in mp_pdf_paths:
            page_images = [row.get(f"image_{index}") for index in range(1, 21)]
            page_images = [image.convert("RGB") for image in page_images if image is not None and hasattr(image, "convert")]
            if not page_images:
                continue
            safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", original_id)[:100] or f"row_{row_index}"
            pdf_path = mp_dir / f"{safe_name}.pdf"
            page_images[0].save(pdf_path, "PDF", resolution=120, save_all=True, append_images=page_images[1:])
            mp_pdf_paths[doc_id] = str(pdf_path)
            local_pdfs[doc_id] = str(pdf_path)
        try:
            page = int(row.get("answer_page_idx", 0))
            page = max(0, page)
        except (TypeError, ValueError):
            page = 0
        mp_by_doc[doc_id].append({"doc_id": doc_id, "pdf_path": mp_pdf_paths[doc_id], "query": query,
                                  "answers": answers, "gold_pages": [page], "needs_vision": None,
                                  "is_cross_page": 0, "source": "MP-DocVQA"})
        accepted += 1
    mp_docs = sorted(mp_by_doc)
    random.Random(43).shuffle(mp_docs)
    if len(mp_docs) < 2:
        raise RuntimeError(f"Need at least two MP-DocVQA documents for a document-disjoint split; got {len(mp_docs)}.")
    mp_train_n = min(len(mp_docs) - 1, max(1, int(len(mp_docs) * CFG["train_ratio"])))
    mp_train_docs = set(mp_docs[:mp_train_n])
    for doc_id in mp_docs:
        (train_qas if doc_id in mp_train_docs else eval_qas).extend(mp_by_doc[doc_id])
    
    # Bound evaluation independently by source while preserving every selected eval document.
    for source in ("MMLongBench-Doc", "MP-DocVQA"):
        source_eval = [qa for qa in eval_qas if qa["source"] == source]
        if len(source_eval) > CFG["max_eval_qas"]:
            selected = set(id(qa) for qa in source_eval[:CFG["max_eval_qas"]])
            eval_qas = [qa for qa in eval_qas if qa["source"] != source or id(qa) in selected]
    
    if not train_qas or not eval_qas:
        raise RuntimeError(f"Both training and evaluation records are required (train={len(train_qas)}, eval={len(eval_qas)}).")
    mm_total_docs = len(mm_downloaded)
    mp_total_docs = len(mp_docs)
    print(f"MMLongBench: {mm_train_n} train docs / {mm_total_docs-mm_train_n} eval docs; "
          f"MP-DocVQA: {mp_train_n} train docs / {mp_total_docs-mp_train_n} eval docs.")
    print(f"Combined QA records: train={len(train_qas)}, evaluation={len(eval_qas)}, PDFs={len(local_pdfs)}")
    
    atomic_pickle_dump(
        {
            "signature": _track2_cache_signature,
            "train_qas": train_qas, "eval_qas": eval_qas,
            "local_pdfs": local_pdfs,
            "summary": {
                "mm_train_n": mm_train_n, "mm_total_docs": mm_total_docs,
                "mp_train_n": mp_train_n, "mp_total_docs": mp_total_docs,
            },
        },
        _track2_cache_path,
    )
    print(f"Cached Track 2 preparation at {_track2_cache_path}")
