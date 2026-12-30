from udoc.artifacts import atomic_write_text, checkpoint_signature


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def compute_anls(prediction, answers, threshold=0.5):
    prediction = " ".join(str(prediction).lower().strip().split())
    if isinstance(answers, str):
        answers = [answers]
    best = 0.0
    for answer in answers:
        answer = " ".join(str(answer).lower().strip().split())
        denominator = max(len(prediction), len(answer))
        score = 1.0 if denominator == 0 else 1.0 - levenshtein(prediction, answer) / denominator
        best = max(best, score)
    return best if best >= threshold else 0.0


@torch.no_grad()
def retrieve_and_gate(indexed_doc, query, top_k=5, hops=1):
    regions = indexed_doc["regions"]
    if not regions:
        raise ValueError("The indexed document contains no regions.")
    query_tokens = TEXT_TOK([query], truncation=True, max_length=64, return_tensors="pt").to(DEVICE)
    query_emb = udoc_rag.encode_query(query_tokens["input_ids"], query_tokens["attention_mask"])
    candidate_count = min(top_k * 2, len(regions))
    _, dense_ids = indexed_doc["faiss"].search(query_emb.cpu().numpy().astype("float32"), candidate_count)
    sparse_scores = indexed_doc["bm25"].get_scores(query.lower().split() or ["empty"])
    sparse_ids = np.argsort(sparse_scores)[::-1][:candidate_count]

    # Reciprocal rank fusion combines dense and lexical rankings.
    fused = {}
    for rank, region_id in enumerate(dense_ids[0]):
        if region_id >= 0:
            fused[int(region_id)] = fused.get(int(region_id), 0.0) + 1.0 / (60.0 + rank)
    for rank, region_id in enumerate(sparse_ids):
        fused[int(region_id)] = fused.get(int(region_id), 0.0) + 1.0 / (60.0 + rank)
    seeds = sorted(fused, key=fused.get, reverse=True)[:min(top_k, len(regions))]
    expanded, frontier, graph = set(seeds), set(seeds), indexed_doc["graph"]
    for _ in range(hops):
        next_frontier = set()
        for region_id in frontier:
            next_frontier.update(graph.successors(region_id))
            next_frontier.update(graph.predecessors(region_id))
        expanded.update(next_frontier)
        frontier = next_frontier

    tensors = [tensor.to(DEVICE) for tensor in indexed_doc["tensors"]]
    images, boxes_px, boxes_6d, ids, mask, page_ids, adjacency = tensors
    output = udoc_rag.encode_long_doc(images, boxes_px, boxes_6d, ids, mask, page_ids,
                                     adjacency, query_emb=query_emb)
    alpha_v = output["alpha_v"].float().cpu().numpy()
    alpha_s = output["alpha_s"].float().cpu().numpy()
    del tensors, images, boxes_px, boxes_6d, ids, mask, page_ids, adjacency, output, query_tokens
    return [regions[index] for index in sorted(expanded)], alpha_v, alpha_s, fused


FOCUS_EXAMPLES_SAVED = 0

@torch.no_grad()
def vlm_generate(indexed_doc, query, regions, alpha_v, alpha_s, fused, mode):
    global FOCUS_EXAMPLES_SAVED
    # Keep the most relevant evidence first, so the prompt cap does not favor early pages.
    selected = sorted(regions, key=lambda region: (-fused.get(region["id"], 0.0), region["id"]))[:48]
    by_page = {}
    for region in selected:
        by_page.setdefault(region["page"], []).append(region)
    ranked_pages = sorted(by_page, key=lambda page: max(fused.get(r["id"], 0.0) for r in by_page[page]), reverse=True)
    if mode == "text_only":
        visual_pages = set()
    elif mode in ("full_page", "cropped"):
        visual_pages = set(ranked_pages[:3])
    else:
        visual_candidates = [page for page in ranked_pages if any(
            alpha_v[region["id"]] >= alpha_s[region["id"]]
            or region["type"] in ("table", "figure") for region in by_page[page])]
        visual_pages = set(visual_candidates[:3])

    content, context, sent_pages = [], [], 0
    for page in sorted(by_page):
        page_regions = by_page[page]
        if page in visual_pages:
            page_image = indexed_doc["pages"][page]
            if mode == "udoc_plus_rag":
                image_input = render_focus_canvas(page_image, page_regions)
                if FOCUS_EXAMPLES_SAVED < 5:
                    example_dir = Path(WORK_DIR) / "figures" / "focus_canvas_examples"
                    example_dir.mkdir(parents=True, exist_ok=True)
                    image_input.save(example_dir / f"focus_canvas_{FOCUS_EXAMPLES_SAVED + 1}.png")
                    FOCUS_EXAMPLES_SAVED += 1
            elif mode == "full_page":
                image_input = page_image
            else:
                width, height = page_image.size
                top_region = max(page_regions, key=lambda region: fused.get(region["id"], 0.0))
                x1, y1, x2, y2, _, _ = top_region["box_6d"]
                left, top = max(0, int(x1 * width)), max(0, int(y1 * height))
                right = min(width, max(left + 16, int(x2 * width)))
                bottom = min(height, max(top + 16, int(y2 * height)))
                image_input = page_image.crop((left, top, right, bottom))
            content.append({"type": "image", "image": image_input})
            sent_pages += 1
        context.extend(f"[Page {page + 1}, R{region['id']}]: {region['text']}" for region in page_regions)

    prompt = ("Answer briefly using only the document evidence. If it is missing, say 'Insufficient evidence'.\n\n"
              + "\n".join(context) + f"\n\nQuestion: {query}\nAnswer:")
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    model_device = next(VLM.parameters()).device
    inputs = VLM_PROC.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt").to(model_device)
    generated = VLM.generate(**inputs, max_new_tokens=96, do_sample=False)
    answer = VLM_PROC.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
    return answer, sent_pages, sorted(by_page)


@torch.no_grad()
def verify_nli(answer, regions):
    if "insufficient evidence" in answer.lower() or not regions:
        return False
    premise = " ".join(region["text"] for region in regions)[:1800]
    inputs = NLI_TOK(premise, answer, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
    logits = NLI_MODEL(**inputs).logits
    return float(torch.softmax(logits, dim=-1)[0, ENTAIL_IDX]) >= 0.55


MODES = ["text_only", "full_page", "cropped", "udoc_plus_rag"]
_eval_progress_path = Path(WORK_DIR) / "track2_evaluation_progress.jsonl"
_retriever_checkpoint_path = Path(WORK_DIR) / "checkpoints" / "udoc_plus_rag.pt"
_eval_signature = checkpoint_signature({
    "version": 1,
    "modes": MODES,
    "vlm_id": VLM_ID,
    "nli_model": CFG["nli_model"],
    "retriever_checkpoint": (
        _retriever_checkpoint_path.stat().st_size,
        _retriever_checkpoint_path.stat().st_mtime_ns,
    ),
    "evaluation_records": [
        (
            qa.get("source"), qa.get("doc_id"), qa.get("query"),
            qa.get("answers"), qa.get("gold_pages"), qa.get("needs_vision"),
            qa.get("is_cross_page"),
        )
        for qa in eval_qas
    ],
})
_eval_header = {"_meta": {"signature": _eval_signature}}
all_logs = []
if _eval_progress_path.exists():
    _progress_lines = _eval_progress_path.read_text(encoding="utf-8").splitlines()
    if _progress_lines:
        try:
            _saved_header = json.loads(_progress_lines[0])
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Evaluation progress file is invalid: {_eval_progress_path}. "
                "Move it aside to start a fresh evaluation."
            ) from exc
        if _saved_header.get("_meta", {}).get("signature") != _eval_signature:
            raise ValueError(
                f"Evaluation progress at {_eval_progress_path} is incompatible with this run. "
                "Move it aside to evaluate a different question set or VLM."
            )
        _valid_progress_lines = [_progress_lines[0]]
        for _line_index, _line in enumerate(_progress_lines[1:], start=1):
            if not _line.strip():
                continue
            try:
                all_logs.append(json.loads(_line))
                _valid_progress_lines.append(_line)
            except json.JSONDecodeError as exc:
                if _line_index == len(_progress_lines) - 1:
                    print("Ignoring an incomplete final progress row after interruption.")
                    atomic_write_text(
                        "\n".join(_valid_progress_lines) + "\n",
                        _eval_progress_path,
                    )
                    break
                raise RuntimeError(
                    f"Evaluation progress has a malformed row {_line_index + 1}: {_eval_progress_path}"
                ) from exc
    else:
        atomic_write_text(json.dumps(_eval_header) + "\n", _eval_progress_path)
else:
    _eval_progress_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(json.dumps(_eval_header) + "\n", _eval_progress_path)


def _evaluation_key(record):
    return (
        record["mode"], record["source"], record["doc_id"], record["query"],
        json.dumps(record.get("answers", []), sort_keys=True, ensure_ascii=False),
    )


_completed_eval_keys = {_evaluation_key(record) for record in all_logs}
gate_audit = [
    {"needs_vision": record["needs_vision"], "mean_alpha_v": record["_gate_mean_alpha_v"]}
    for record in all_logs
    if record.get("_gate_mean_alpha_v") is not None
]


def _append_eval_progress(record):
    clean_record = {
        key: (None if isinstance(value, float) and np.isnan(value) else value)
        for key, value in record.items()
    }
    with _eval_progress_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(clean_record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


for mode in MODES:
    print(f"\n--- Evaluating {mode} on {len(eval_qas)} questions ---")
    for qa in eval_qas:
        _candidate_key = _evaluation_key({
            "mode": mode, "source": qa["source"], "doc_id": qa["doc_id"],
            "query": qa["query"], "answers": qa["answers"],
        })
        if _candidate_key in _completed_eval_keys:
            continue
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        indexed_doc = TEST_INDEX[qa["doc_id"]]
        hops = 1 if mode == "udoc_plus_rag" else 0
        regions, alpha_v, alpha_s, fused = retrieve_and_gate(indexed_doc, qa["query"], top_k=5, hops=hops)
        answer, visual_page_count, context_pages = vlm_generate(
            indexed_doc, qa["query"], regions, alpha_v, alpha_s, fused, mode)
        retried = False
        gate_mean_alpha_v = None
        if mode == "udoc_plus_rag":
            gate_mean_alpha_v = float(
                np.mean([alpha_v[r["id"]] for r in regions])
            )
            should_retry = ((visual_page_count == 0 and not verify_nli(answer, regions))
                            or "insufficient evidence" in answer.lower())
            if should_retry:
                retried = True
                retry_regions, retry_v, retry_s, retry_fused = retrieve_and_gate(
                    indexed_doc, qa["query"], top_k=5, hops=2)
                if len(retry_regions) > len(regions):
                    answer, visual_page_count, context_pages = vlm_generate(
                        indexed_doc, qa["query"], retry_regions, retry_v, retry_s, retry_fused, mode)
                    regions = retry_regions
        gold_pages = set(qa.get("gold_pages") or [])
        candidate_pages = {region["page"] for region in regions}
        context_page_set = set(context_pages)
        page_recall = (len(gold_pages & context_page_set) / len(gold_pages)) if gold_pages else float("nan")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        record = {
            "mode": mode, "source": qa["source"], "doc_id": qa["doc_id"], "query": qa["query"],
            "answers": qa["answers"], "pred": answer, "anls": compute_anls(answer, qa["answers"]),
            "page_recall": page_recall, "gold_pages": sorted(gold_pages),
            "retrieved_pages": sorted(candidate_pages), "context_pages": sorted(context_page_set),
            "vis_pages": visual_page_count,
            "latency_s": time.perf_counter() - started, "retried": int(retried),
            "needs_vision": int(qa["needs_vision"]), "is_cross_page": int(qa["is_cross_page"]),
            "_gate_mean_alpha_v": gate_mean_alpha_v,
        }
        _append_eval_progress(record)
        all_logs.append(record)
        _completed_eval_keys.add(_candidate_key)
        if gate_mean_alpha_v is not None:
            gate_audit.append({
                "needs_vision": record["needs_vision"],
                "mean_alpha_v": gate_mean_alpha_v,
            })

df_logs = pd.DataFrame(
    [
        {key: value for key, value in record.items() if key != "_gate_mean_alpha_v"}
        for record in all_logs
    ]
)
df_logs.to_csv(Path(WORK_DIR) / "track2_query_logs.csv", index=False)
with (Path(WORK_DIR) / "track2_predictions.jsonl").open("w", encoding="utf-8") as stream:
    for record in all_logs:
        clean_record = {key: (None if isinstance(value, float) and np.isnan(value) else value)
                        for key, value in record.items() if key != "_gate_mean_alpha_v"}
        stream.write(json.dumps(clean_record, ensure_ascii=False, allow_nan=False) + "\n")
print(f"Saved {len(df_logs)} per-question predictions and metrics.")
