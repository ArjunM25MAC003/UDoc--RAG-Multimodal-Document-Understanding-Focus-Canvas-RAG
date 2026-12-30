from collections import OrderedDict
from functools import lru_cache
from udoc.artifacts import (
    atomic_torch_save,
    capture_rng_state,
    checkpoint_signature,
    is_completed_checkpoint,
    load_compatible_checkpoint,
    restore_rng_state,
)
from udoc.packing import compact_page_indices

_PAGE_TENSOR_CACHE = OrderedDict()
_PAGE_TENSOR_CACHE_LIMIT = 32


def cached_page_tensor(image):
    """Keep a small CPU LRU of resized pages reused by nearby QA examples."""
    page_key = id(image)
    tensor = _PAGE_TENSOR_CACHE.pop(page_key, None)
    if tensor is None:
        tensor = IMG_TF(image)
    _PAGE_TENSOR_CACHE[page_key] = tensor
    if len(_PAGE_TENSOR_CACHE) > _PAGE_TENSOR_CACHE_LIMIT:
        _PAGE_TENSOR_CACHE.popitem(last=False)
    return tensor
@lru_cache(maxsize=8192)
def _cached_query_tokens(query):
    encoded = TEXT_TOK(
        [query], truncation=True, max_length=64, return_tensors="pt"
    )
    return encoded["input_ids"].cpu(), encoded["attention_mask"].cpu()

def cached_query_tokens(query):
    input_ids, attention_mask = _cached_query_tokens(str(query))
    return {
        "input_ids": input_ids.to(DEVICE, non_blocking=DEVICE.type == "cuda"),
        "attention_mask": attention_mask.to(DEVICE, non_blocking=DEVICE.type == "cuda"),
    }


def locate_pos_region(regions, gold_pages, query, answers):
    if not regions:
        raise ValueError("Cannot find a positive region in a document with no extracted regions.")

    candidates = [region for region in regions if region["page"] in set(gold_pages)] or regions
    answer_terms = [
        str(answer).lower().strip()
        for answer in answers
        if len(str(answer).strip()) >= 2
    ]

    for region in candidates:
        if any(answer in region["text"].lower() for answer in answer_terms):
            return region["id"]

    query_terms = set(
        re.findall(r"\w+", (query + " " + " ".join(answer_terms)).lower())
    )
    return max(
        candidates,
        key=lambda region: len(
            query_terms & set(re.findall(r"\w+", region["text"].lower()))
        ),
    )["id"]


# Derive MP-DocVQA modality labels from the answer-bearing region.
for qa in train_qas + eval_qas:
    if qa["needs_vision"] is None:
        regions = PARSED_DOCS[qa["doc_id"]]["regions"]
        positive_id = locate_pos_region(
            regions, qa["gold_pages"], qa["query"], qa["answers"]
        )
        qa["needs_vision"] = int(
            regions[positive_id]["type"] in ("table", "figure")
        )

# Save the train/evaluation manifests used for this run.
for split_name, records in (("train", train_qas), ("eval", eval_qas)):
    manifest_path = Path(WORK_DIR) / f"track2_{split_name}_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as stream:
        for qa in records:
            stream.write(json.dumps(qa, ensure_ascii=False) + "\n")


# Reuse the trained FUNSD full-model encoder.
udoc_rag = UDocPlus(
    num_classes=4,
    use_spatial_bias=True,
    use_lora_vpool=True,
    use_query_gate=True,
).to(DEVICE)

track1_checkpoint = Path(WORK_DIR) / "checkpoints" / "best_udoc_plus.pt"
if not track1_checkpoint.exists():
    raise FileNotFoundError(
        f"FUNSD full-model checkpoint not found: {track1_checkpoint}. "
        "Run Track 1 first."
    )

state = torch.load(track1_checkpoint, map_location=DEVICE)
if isinstance(state, dict) and "state_dict" in state:
    state = state["state_dict"]
udoc_rag.load_state_dict(state, strict=False)


def pack_doc_tensors(doc_dict, max_regs=None, focus_region_id=None):
    """Pack one PDF, centering the capped region window on the positive region."""
    if not doc_dict["pages"] or not doc_dict["regions"]:
        raise ValueError(
            "Cannot pack a document without rendered pages and extracted regions."
        )

    all_regions = doc_dict["regions"]
    positions = list(range(len(all_regions)))

    if max_regs and len(positions) > max_regs:
        anchor = next(
            (
                index
                for index, region in enumerate(all_regions)
                if region["id"] == focus_region_id
            ),
            0,
        )
        start = max(0, min(anchor - max_regs // 2, len(positions) - max_regs))
        positions = positions[start : start + max_regs]

    regs = [all_regions[index] for index in positions]
    position_tensor = torch.tensor(
        positions,
        dtype=torch.long,
        device=doc_dict["bridge_adj"].device,
    )
    adjacency = (
        doc_dict["bridge_adj"]
        .index_select(0, position_tensor)
        .index_select(1, position_tensor)
    )
    region_ids = [region["id"] for region in regs]

    packed_pages, page_to_local = compact_page_indices(regs)
    imgs = torch.stack(
        [cached_page_tensor(doc_dict["pages"][page]) for page in packed_pages]
    ).to(DEVICE)
    boxes_6d = torch.tensor(
        [region["box_6d"] for region in regs],
        dtype=torch.float32,
        device=DEVICE,
    )
    boxes_px = torch.tensor(
        [
            [
                float(page_to_local[int(region["page"])]),
                region["box_6d"][0] * 512,
                region["box_6d"][1] * 512,
                min(
                    512.0,
                    max(
                        region["box_6d"][0] * 512 + 1,
                        region["box_6d"][2] * 512,
                    ),
                ),
                min(
                    512.0,
                    max(
                        region["box_6d"][1] * 512 + 1,
                        region["box_6d"][3] * 512,
                    ),
                ),
            ]
            for region in regs
        ],
        dtype=torch.float32,
        device=DEVICE,
    )
    page_ids = torch.tensor(
        [region["page"] for region in regs],
        dtype=torch.long,
        device=DEVICE,
    )

    token_rows = [cached_region_token_ids(region["text"]) for region in regs]
    max_token_length = max(row.numel() for row in token_rows)
    input_ids = torch.full(
        (len(token_rows), max_token_length),
        fill_value=TEXT_TOK.pad_token_id or 0,
        dtype=torch.long,
    )
    attention_mask = torch.zeros_like(input_ids)
    for row_index, token_row in enumerate(token_rows):
        token_length = token_row.numel()
        input_ids[row_index, :token_length] = token_row
        attention_mask[row_index, :token_length] = 1

    return (
        imgs,
        boxes_px,
        boxes_6d,
        input_ids.to(DEVICE, non_blocking=DEVICE.type == "cuda"),
        attention_mask.to(DEVICE, non_blocking=DEVICE.type == "cuda"),
        page_ids,
        adjacency,
        region_ids,
    )


@lru_cache(maxsize=8192)
def cached_region_token_ids(text):
    encoded = TEXT_TOK(
        str(text), truncation=True, max_length=64, return_tensors="pt"
    )
    return encoded["input_ids"][0].cpu()


optimizer = torch.optim.AdamW(
    [
        parameter
        for parameter in udoc_rag.parameters()
        if parameter.requires_grad
    ],
    lr=1e-4,
    weight_decay=1e-4,
)
scaler = torch.cuda.amp.GradScaler(
    enabled=(DEVICE.type == "cuda" and AMP_DTYPE == torch.float16)
)
resume_path = Path(WORK_DIR) / "checkpoints" / "udoc_plus_rag.resume.pt"
rag_checkpoint = Path(WORK_DIR) / "checkpoints" / "udoc_plus_rag.pt"
signature = checkpoint_signature({
    "stage": "retriever", "train_records": [
        (
            qa.get("doc_id"), qa.get("source"), qa.get("query"),
            qa.get("answers"), qa.get("gold_pages"), qa.get("needs_vision"),
            qa.get("is_cross_page"),
        )
        for qa in train_qas
    ], "max_regions": 32, "text_model": CFG["text_model"],
    "amp_dtype": str(AMP_DTYPE),
    "track1_checkpoint": (track1_checkpoint.stat().st_size, track1_checkpoint.stat().st_mtime_ns),
    "parsed_sources": [
        (doc_id, Path(path).stat().st_size, Path(path).stat().st_mtime_ns)
        for doc_id, path in sorted(local_pdfs.items())
    ],
    "seed": 42,
})
start_epoch = 1
resume_order = None
resume_qa_index = 0
resume_total_loss = 0.0
resume_steps = 0
completed_retriever = None
if rag_checkpoint.exists():
    try:
        candidate = torch.load(rag_checkpoint, map_location=DEVICE)
    except (OSError, EOFError, RuntimeError, ValueError):
        candidate = None
    if is_completed_checkpoint(candidate, signature, CFG["retriever_epochs"]):
        completed_retriever = candidate
        udoc_rag.load_state_dict(candidate["state_dict"])
        start_epoch = CFG["retriever_epochs"] + 1
        print(
            f"Reusing completed retriever checkpoint "
            f"({candidate['completed_epochs']} epochs); skipping training."
        )
if completed_retriever is None and resume_path.exists():
    resume = load_compatible_checkpoint(resume_path, signature, map_location=DEVICE)
    udoc_rag.load_state_dict(resume["state_dict"])
    optimizer.load_state_dict(resume["optimizer"])
    scaler.load_state_dict(resume["scaler"])
    saved_epoch = int(resume["epoch"])
    if "next_qa_index" not in resume:
        # Older checkpoints were saved only at epoch boundaries.
        start_epoch = saved_epoch + 1
    else:
        resume_order = resume["order"]
        resume_qa_index = int(resume["next_qa_index"])
        if sorted(resume_order) != list(range(len(train_qas))):
            raise ValueError("Retriever checkpoint has an invalid QA order; move it aside to restart.")
        if not 0 <= resume_qa_index <= len(resume_order):
            raise ValueError("Retriever checkpoint has an invalid QA cursor; move it aside to restart.")
        if resume_qa_index == len(resume_order):
            start_epoch = saved_epoch + 1
            resume_order = None
        else:
            start_epoch = saved_epoch
            resume_total_loss = float(resume.get("total_loss", 0.0))
            resume_steps = int(resume.get("steps", resume_qa_index))
            restore_rng_state(resume["rng_state"])
    print(
        f"Resuming retriever at epoch {start_epoch}/{CFG['retriever_epochs']}"
        + (f", QA {resume_qa_index + 1}/{len(train_qas)}" if resume_order is not None else "")
    )
if completed_retriever is None and start_epoch > CFG["retriever_epochs"] + 1:
    raise ValueError(
        f"Retriever checkpoint already completed {start_epoch - 1} epochs, "
        f"which exceeds the configured target of {CFG['retriever_epochs']}. "
        "Increase the target or remove the resume checkpoint to restart."
    )

for epoch in range(start_epoch, CFG["retriever_epochs"] + 1):
    if resume_order is not None and epoch == start_epoch:
        qa_order = resume_order
        first_qa_index = resume_qa_index
        total_loss, steps = resume_total_loss, resume_steps
        resume_order = None
    else:
        seed_all(42 + epoch)
        qa_order = list(range(len(train_qas)))
        random.shuffle(qa_order)
        first_qa_index = 0
        total_loss, steps = 0.0, 0

    udoc_rag.train()

    for qa_index in range(first_qa_index, len(qa_order)):
        qa = train_qas[qa_order[qa_index]]
        doc = PARSED_DOCS[qa["doc_id"]]
        positive_id = locate_pos_region(
            doc["regions"], qa["gold_pages"], qa["query"], qa["answers"]
        )

        (
            imgs,
            boxes_px,
            boxes_6d,
            ids,
            mask,
            page_ids,
            adjacency,
            region_ids,
        ) = pack_doc_tensors(
            doc,
            max_regs=32,
            focus_region_id=positive_id,
        )
        local_positive_id = region_ids.index(positive_id)

        query_tokens = cached_query_tokens(qa["query"])

        optimizer.zero_grad(set_to_none=True)

        with amp_context():
            query_emb = udoc_rag.encode_query(
                query_tokens["input_ids"],
                query_tokens["attention_mask"],
            )
            output = udoc_rag(
                imgs,
                boxes_px,
                boxes_6d,
                ids,
                mask,
                page_ids=page_ids,
                bridge_adj=adjacency,
                query_emb=query_emb,
            )
            scores = (output["rag_embs"] @ query_emb.T).squeeze(-1) / 0.07
            retrieval_loss = F.cross_entropy(
                scores.unsqueeze(0),
                torch.tensor([local_positive_id], device=DEVICE),
            )

        # alpha_v is already a probability; compute BCE outside autocast.
        gate_target = torch.tensor(
            float(qa["needs_vision"]),
            dtype=torch.float32,
            device=DEVICE,
        )
        gate_probability = output["alpha_v"][local_positive_id].float().clamp(
            1e-4, 1.0 - 1e-4
        )
        gate_loss = F.binary_cross_entropy(gate_probability, gate_target)
        loss = retrieval_loss.float() + 0.5 * gate_loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [
                parameter
                for parameter in udoc_rag.parameters()
                if parameter.requires_grad
            ],
            1.0,
        )
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.detach())
        steps += 1

        del (
            imgs,
            boxes_px,
            boxes_6d,
            ids,
            mask,
            page_ids,
            adjacency,
            query_tokens,
            region_ids,
            output,
        )

        next_qa_index = qa_index + 1
        if (
            next_qa_index % CFG["retriever_checkpoint_every"] == 0
            or next_qa_index == len(qa_order)
        ):
            atomic_torch_save(
                {
                    "signature": signature,
                    "epoch": epoch,
                    "next_qa_index": next_qa_index,
                    "order": qa_order,
                    "total_loss": total_loss,
                    "steps": steps,
                    "state_dict": udoc_rag.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "rng_state": capture_rng_state(),
                },
                resume_path,
            )
            if next_qa_index < len(qa_order):
                print(
                    f"Retriever epoch {epoch}/{CFG['retriever_epochs']}: "
                    f"saved progress {next_qa_index}/{len(qa_order)} QAs"
                )

    if not steps:
        raise RuntimeError("No retriever training QA could be processed.")

    print(
        f"Retriever/gate epoch {epoch}/{CFG['retriever_epochs']} "
        f"loss={total_loss / steps:.4f} ({steps} QAs)"
    )

if completed_retriever is None:
    atomic_torch_save(
        {
            "training_signature": signature,
            "completed_epochs": CFG["retriever_epochs"],
            "state_dict": udoc_rag.state_dict(),
        },
        rag_checkpoint,
    )
del optimizer

_gc = gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print(f"Saved retriever checkpoint: {rag_checkpoint}")
