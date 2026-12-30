import faiss
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoProcessor, AutoModelForImageTextToText, AutoModelForSequenceClassification

if DEVICE.type != "cuda":
    raise RuntimeError("Track 2 VLM evaluation requires a CUDA allocation. Start the notebook inside the Slurm GPU job.")
if "udoc_plus_rag.pt" not in {path.name for path in (Path(WORK_DIR) / "checkpoints").glob("*.pt")}:
    raise FileNotFoundError("RAG checkpoint is missing. Run retriever training first.")
rag_state = torch.load(
    Path(WORK_DIR) / "checkpoints" / "udoc_plus_rag.pt",
    map_location=DEVICE,
)
if isinstance(rag_state, dict) and "state_dict" in rag_state:
    rag_state = rag_state["state_dict"]
udoc_rag.load_state_dict(rag_state)
udoc_rag.eval()
TEST_INDEX = {}
test_doc_ids = sorted({qa["doc_id"] for qa in eval_qas})

with torch.no_grad():
    for did in test_doc_ids:
        doc = PARSED_DOCS[did]
        imgs, bpx, b6d, ids, mask, pids, adj, region_ids = pack_doc_tensors(doc)
        out = udoc_rag.encode_long_doc(imgs, bpx, b6d, ids, mask, pids, adj)
        embs = out["rag_embs"].cpu().numpy().astype("float32")
        f_idx = faiss.IndexFlatIP(embs.shape[1]); f_idx.add(embs)
        bm25 = BM25Okapi([r["text"].lower().split() or ["empty"] for r in doc["regions"]])
        TEST_INDEX[did] = {
            **doc, "faiss": f_idx, "bm25": bm25,
            "tensors": (imgs.cpu(), bpx.cpu(), b6d.cpu(), ids.cpu(), mask.cpu(), pids.cpu(), adj.cpu()),
        }
        del imgs, bpx, b6d, ids, mask, pids, out, embs, region_ids
        torch.cuda.empty_cache()

# Load Open VLM (Qwen3-VL)
print(f"Loading VLM: {VLM_ID} (4-bit={USE_4BIT_VLM})...")
VLM_PROC = AutoProcessor.from_pretrained(
    VLM_ID,
    min_pixels=224 * 224,
    max_pixels=1280 * 1280,
    use_fast=False,
)
if USE_4BIT_VLM:
    from transformers import BitsAndBytesConfig
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=AMP_DTYPE, bnb_4bit_use_double_quant=True)
    VLM = AutoModelForImageTextToText.from_pretrained(VLM_ID, quantization_config=bnb_cfg, device_map="auto").eval()
else:
    VLM = AutoModelForImageTextToText.from_pretrained(VLM_ID, torch_dtype=AMP_DTYPE, device_map="auto").eval()

# Load Lightweight DeBERTa-v3 NLI Verifier
NLI_TOK = AutoTokenizer.from_pretrained(CFG["nli_model"])
NLI_MODEL = AutoModelForSequenceClassification.from_pretrained(CFG["nli_model"]).to(DEVICE).eval()
ENTAIL_IDX = next((int(k) for k, v in NLI_MODEL.config.id2label.items() if "entail" in str(v).lower()), 0)

peak_gb = torch.cuda.memory_allocated() / (1024 ** 3)
print(f"All models loaded | Peak GPU allocated: {peak_gb:.2f} GB")
