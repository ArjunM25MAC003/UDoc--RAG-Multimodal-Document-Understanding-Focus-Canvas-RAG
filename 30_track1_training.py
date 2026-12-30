from functools import lru_cache
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import Subset
from udoc.artifacts import (
    atomic_torch_save,
    checkpoint_signature,
    is_completed_checkpoint,
    load_compatible_checkpoint,
)

EXPS = [
    ("0_UDoc_Baseline",    dict(use_spatial_bias=False, use_lora_vpool=False, use_query_gate=False)),
    ("1_Plus_SpatialBias", dict(use_spatial_bias=True,  use_lora_vpool=False, use_query_gate=False)),
    ("2_Plus_LoRA_VPool",  dict(use_spatial_bias=True,  use_lora_vpool=True,  use_query_gate=False)),
    ("3_UDocPlus_Full",    dict(use_spatial_bias=True,  use_lora_vpool=True,  use_query_gate=True)),
]

TRACK1_DATASETS = tuple(
    name.strip().lower()
    for name in os.environ.get("UDOC_TRACK1_DATASETS", "funsd,cord").split(",")
    if name.strip()
)
CLASS_NAMES = {"funsd": ["other", "header", "question", "answer"]}


@lru_cache(maxsize=4096)
def _cached_region_tokens(texts):
    encoded = TEXT_TOK(
        list(texts), padding=True, truncation=True, max_length=64, return_tensors="pt"
    )
    return encoded["input_ids"].cpu(), encoded["attention_mask"].cpu()

def cached_region_tokens(texts):
    input_ids, attention_mask = _cached_region_tokens(tuple(map(str, texts)))
    return {
        "input_ids": input_ids.to(DEVICE, non_blocking=DEVICE.type == "cuda"),
        "attention_mask": attention_mask.to(DEVICE, non_blocking=DEVICE.type == "cuda"),
    }


@torch.no_grad()
def evaluate_regions(model, dataset, class_names):
    model.eval()
    predictions, gold = [], []

    for index in range(len(dataset)):
        sample = dataset[index]
        tokens = cached_region_tokens(sample["texts"])

        with amp_context():
            output = model(
                sample["image"].unsqueeze(0).to(DEVICE),
                sample["boxes_px"].to(DEVICE),
                sample["boxes_6d"].to(DEVICE),
                tokens["input_ids"],
                tokens["attention_mask"],
            )

        predictions.extend(output["logits"].argmax(-1).cpu().tolist())
        gold.extend(sample["labels"].tolist())

    labels = list(range(len(class_names)))
    report = classification_report(
        gold,
        predictions,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "weighted_f1": float(
            f1_score(gold, predictions, average="weighted", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(gold, predictions, average="macro", zero_division=0)
        ),
        "per_class": {
            name: {
                key: float(report[name][key])
                for key in ("precision", "recall", "f1-score", "support")
            }
            for name in class_names
        },
        "confusion_matrix": confusion_matrix(
            gold, predictions, labels=labels
        ).tolist(),
    }


def subset_dataset(dataset, limit, seed):
    if limit is None or len(dataset) <= limit:
        return dataset

    indices = np.random.default_rng(seed).permutation(len(dataset))[:limit].tolist()
    return Subset(dataset, indices)


if not TRACK1_DATASETS or set(TRACK1_DATASETS) - {"funsd", "cord"}:
    raise ValueError(
        "UDOC_TRACK1_DATASETS must be a comma-separated subset of funsd,cord."
    )
if "funsd" not in TRACK1_DATASETS:
    raise ValueError(
        "Include FUNSD in Track 1; its full-model checkpoint initializes "
        "the Track 2 retriever."
    )

track1_rows = []
TRACK1_COUNTS = {}

for dataset_name in TRACK1_DATASETS:
    if dataset_name == "funsd":
        train_full, test_full = funsd_train, funsd_test
        class_names = CLASS_NAMES["funsd"]
    else:
        train_full = CORDRegionDataset("train")
        test_full = CORDRegionDataset(
            "test",
            label2id=train_full.label2id,
        )
        class_names = train_full.class_names

    CLASS_NAMES[dataset_name] = class_names

    train_ds = subset_dataset(train_full, CFG["track1_max_train"], seed=42)
    test_ds = subset_dataset(test_full, CFG["track1_max_test"], seed=43)

    if len(train_ds) < 2:
        raise ValueError(f"{dataset_name} needs at least two training documents.")

    order = np.random.default_rng(44).permutation(len(train_ds)).tolist()
    val_count = max(1, round(len(order) * 0.1))
    val_ds = Subset(train_ds, order[:val_count])
    fit_ds = Subset(train_ds, order[val_count:])

    TRACK1_COUNTS[dataset_name] = {
        "training_pool": len(train_full),
        "fit": len(fit_ds),
        "validation": len(val_ds),
        "test_pool": len(test_full),
        "test_evaluated": len(test_ds),
    }

    print(
        f"\n{dataset_name.upper()}: "
        f"fit={len(fit_ds)}, validation={len(val_ds)}, "
        f"test={len(test_ds)}, classes={len(class_names)}"
    )

    for experiment_index, (name, flags) in enumerate(EXPS, start=1):
        seed_all(42)

        model = UDocPlus(
            num_classes=len(class_names),
            **flags,
        ).to(DEVICE)

        trainable = [
            parameter for parameter in model.parameters()
            if parameter.requires_grad
        ]
        optimizer = torch.optim.AdamW(
            trainable,
            lr=2e-4,
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=CFG["track1_epochs"],
            eta_min=1e-6,
        )
        scaler = torch.cuda.amp.GradScaler(
            enabled=(DEVICE.type == "cuda" and AMP_DTYPE == torch.float16)
        )

        best_val_f1 = -1.0
        checkpoint_path = (
            Path(WORK_DIR)
            / "checkpoints"
            / f"best_udoc_plus_{dataset_name}_{name}.pt"
        )
        resume_path = checkpoint_path.with_name(checkpoint_path.stem + ".resume.pt")
        legacy_signature = checkpoint_signature({
            "stage": "track1", "dataset": dataset_name, "experiment": name,
            "flags": flags, "classes": class_names, "fit_count": len(fit_ds),
            "fit_indices": list(fit_ds.indices), "validation_indices": list(val_ds.indices),
            "max_train": CFG["track1_max_train"], "text_model": CFG["text_model"],
            "amp_dtype": str(AMP_DTYPE), "seed": 42,
        })
        signature = checkpoint_signature({
            "stage": "track1", "dataset": dataset_name, "experiment": name,
            "flags": flags, "classes": class_names, "fit_count": len(fit_ds),
            "fit_indices": list(fit_ds.indices), "validation_indices": list(val_ds.indices),
            "train_fingerprint": getattr(getattr(train_full, "ds", None), "_fingerprint", None),
            "test_fingerprint": getattr(getattr(test_full, "ds", None), "_fingerprint", None),
            "train_pool_count": len(train_full), "test_pool_count": len(test_full),
            "max_train": CFG["track1_max_train"], "text_model": CFG["text_model"],
            "amp_dtype": str(AMP_DTYPE), "seed": 42,
        })
        start_epoch = 1
        completed_state = None
        if checkpoint_path.exists():
            try:
                candidate_state = torch.load(checkpoint_path, map_location=DEVICE)
            except (OSError, EOFError, RuntimeError, ValueError):
                candidate_state = None
            if is_completed_checkpoint(
                candidate_state, signature, CFG["track1_epochs"]
            ):
                completed_state = candidate_state
                model.load_state_dict(candidate_state["state_dict"])
                best_val_f1 = float(candidate_state["best_val_f1"])
                start_epoch = CFG["track1_epochs"] + 1
                print(
                    f"  Reusing completed {name} checkpoint "
                    f"({candidate_state['completed_epochs']} epochs); skipping training."
                )
        if completed_state is None and resume_path.exists():
            try:
                resume = load_compatible_checkpoint(
                    resume_path, signature, map_location=DEVICE
                )
            except ValueError:
                # Resume checkpoints created before data fingerprints were added.
                resume = load_compatible_checkpoint(
                    resume_path, legacy_signature, map_location=DEVICE
                )
            model.load_state_dict(resume["state_dict"])
            optimizer.load_state_dict(resume["optimizer"])
            scheduler.load_state_dict(resume["scheduler"])
            scheduler.T_max = CFG["track1_epochs"]
            scaler.load_state_dict(resume["scaler"])
            best_val_f1 = resume["best_val_f1"]
            start_epoch = int(resume["epoch"]) + 1
            print(f"  Resuming {name} at epoch {start_epoch}/{CFG['track1_epochs']}")
        if completed_state is None and start_epoch > CFG["track1_epochs"] + 1:
            raise ValueError(
                f"Checkpoint for {name} already completed {start_epoch - 1} epochs, "
                f"which exceeds the configured target of {CFG['track1_epochs']}. "
                "Increase the target or remove the resume checkpoint to restart."
            )

        if completed_state is None:
            print(
                f"  Training model {experiment_index}/{len(EXPS)}: {name} "
                f"({CFG['track1_epochs']} epochs)"
            )

        for epoch in range(start_epoch, CFG["track1_epochs"] + 1):
            seed_all(42 + epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            indices = np.random.permutation(len(fit_ds))

            for step, sample_idx in enumerate(indices, start=1):
                sample = fit_ds[int(sample_idx)]
                tokens = cached_region_tokens(sample["texts"])

                with amp_context():
                    output = model(
                        sample["image"].unsqueeze(0).to(DEVICE),
                        sample["boxes_px"].to(DEVICE),
                        sample["boxes_6d"].to(DEVICE),
                        tokens["input_ids"],
                        tokens["attention_mask"],
                    )
                    loss = udoc_plus_loss(
                        output,
                        sample["labels"].to(DEVICE),
                    ) / 8.0

                scaler.scale(loss).backward()

                if step % 8 == 0 or step == len(indices):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

            scheduler.step()
            validation = evaluate_regions(model, val_ds, class_names)

            if validation["weighted_f1"] > best_val_f1:
                best_val_f1 = validation["weighted_f1"]
                atomic_torch_save(
                    {
                        "state_dict": model.state_dict(),
                        "class_names": class_names,
                        "dataset": dataset_name,
                        "flags": flags,
                    },
                    checkpoint_path,
                )

            atomic_torch_save(
                {
                    "signature": signature, "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_val_f1": best_val_f1,
                },
                resume_path,
            )

        # Select the best validation checkpoint, then evaluate test data once.
        state = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(state["state_dict"])
        test = evaluate_regions(model, test_ds, class_names)

        row = {
            "Dataset": dataset_name,
            "Model": name,
            "Trainable_M": round(
                sum(parameter.numel() for parameter in trainable) / 1e6,
                2,
            ),
            "Best_Validation_Weighted_F1": round(best_val_f1, 4),
            "Weighted_F1": round(test["weighted_f1"], 4),
            "Macro_F1": round(test["macro_f1"], 4),
            "Train_N": len(fit_ds),
            "Validation_N": len(val_ds),
            "Test_N": len(test_ds),
            "Class_Names": class_names,
            "Per_Class": test["per_class"],
            "Confusion_Matrix": test["confusion_matrix"],
        }
        # The best-validation model is the final artifact; this metadata makes a
        # completed matching run reusable even if its resume checkpoint is absent.
        if completed_state is None:
            state["training_signature"] = signature
            state["completed_epochs"] = CFG["track1_epochs"]
            state["best_val_f1"] = best_val_f1
            atomic_torch_save(state, checkpoint_path)
        track1_rows.append(row)

        if name == "3_UDocPlus_Full" and dataset_name == "funsd":
            shared_checkpoint = Path(WORK_DIR) / "checkpoints" / "best_udoc_plus.pt"
            if (
                not shared_checkpoint.exists()
                or checkpoint_path.stat().st_mtime_ns > shared_checkpoint.stat().st_mtime_ns
            ):
                atomic_torch_save(state["state_dict"], shared_checkpoint)

        # Save a row-normalized confusion matrix without displaying it inline.
        matrix = np.asarray(test["confusion_matrix"], dtype=float)
        matrix /= np.maximum(matrix.sum(axis=1, keepdims=True), 1)

        fig, ax = plt.subplots(
            figsize=(
                max(6, len(class_names) * 0.45),
                max(5, len(class_names) * 0.4),
            )
        )
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        ax.set(
            xticks=range(len(class_names)),
            yticks=range(len(class_names)),
            xticklabels=class_names,
            yticklabels=class_names,
            xlabel="Predicted label",
            ylabel="True label",
            title=f"{dataset_name.upper()} — {name}",
        )
        ax.tick_params(axis="both", labelsize=7)
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")

        for y in range(matrix.shape[0]):
            for x in range(matrix.shape[1]):
                ax.text(
                    x,
                    y,
                    f"{matrix[y, x]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                )

        fig.tight_layout()
        fig.savefig(
            Path(WORK_DIR) / "figures" / f"confusion_{dataset_name}_{name}.png",
            dpi=200,
        )
        plt.close(fig)

        print(
            f"    Test weighted F1={test['weighted_f1']:.4f} | "
            f"macro F1={test['macro_f1']:.4f} | "
            f"best validation weighted F1={best_val_f1:.4f}"
        )

        del model, optimizer, scheduler, trainable
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# Compact results table for display.
summary_columns = [
    "Dataset",
    "Model",
    "Trainable_M",
    "Best_Validation_Weighted_F1",
    "Weighted_F1",
    "Macro_F1",
    "Train_N",
    "Validation_N",
    "Test_N",
]
df_t1 = pd.DataFrame(track1_rows)[summary_columns]

summary_path = Path(WORK_DIR) / "track1_ablation_summary.csv"
details_path = Path(WORK_DIR) / "track1_detailed_metrics.json"

df_t1.to_csv(summary_path, index=False)
details_path.write_text(
    json.dumps(track1_rows, indent=2),
    encoding="utf-8",
)

print("\nTrack 1 test results:")
display(df_t1)

# One comparison chart for the notebook output.
fig, axes = plt.subplots(
    1,
    len(TRACK1_DATASETS),
    figsize=(7 * len(TRACK1_DATASETS), 4),
    squeeze=False,
)

for ax, dataset_name in zip(axes[0], TRACK1_DATASETS):
    subset = df_t1[df_t1["Dataset"] == dataset_name]
    subset.plot(
        x="Model",
        y=["Weighted_F1", "Macro_F1"],
        kind="bar",
        ax=ax,
        rot=20,
    )
    ax.set_title(f"{dataset_name.upper()} ablations")
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

fig.tight_layout()
comparison_path = Path(WORK_DIR) / "figures" / "track1_ablation_comparison.png"
fig.savefig(comparison_path, dpi=220, bbox_inches="tight")
plt.show()

print(f"Saved summary: {summary_path}")
print(f"Saved detailed per-class metrics: {details_path}")
print(f"Saved plots under: {Path(WORK_DIR) / 'figures'}")
