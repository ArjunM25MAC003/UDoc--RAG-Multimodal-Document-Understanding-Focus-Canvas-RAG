"""Notebook-facing stage runner for the UDoc++ experiment pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import MutableMapping, Sequence

PACKAGE_ROOT = Path(__file__).resolve().parent
STAGE_FILES = {
    "setup": ("stages/00_environment.py",),
    "track1_data": ("stages/10_track1_data.py",),
    "model": ("stages/20_model.py",),
    "track1_train": ("stages/30_track1_training.py",),
    "track2_data": ("stages/40_track2_data.py",),
    "pdf_parse": ("stages/50_pdf_pipeline.py",),
    "retriever_train": ("stages/60_retriever_training.py",),
    "index": ("stages/70_index.py",),
    "qa_eval": ("stages/80_evaluation.py",),
    "reports": ("stages/90_reporting.py",),
    "showcase": ("stages/95_showcase.py",),
    "interactive": ("stages/99_interactive.py",),
}
STAGE_ORDER = tuple(STAGE_FILES)
STAGE_DEPENDENCIES = {
    "setup": (),
    "track1_data": ("setup",),
    "model": ("setup",),
    "track1_train": ("track1_data", "model"),
    "track2_data": ("setup",),
    "pdf_parse": ("track2_data",),
    "retriever_train": ("track1_train", "pdf_parse"),
    "index": ("retriever_train",),
    "qa_eval": ("index",),
    "reports": ("qa_eval",),
    "showcase": ("index", "qa_eval", "reports"),
    "interactive": ("index",),
}

def resolve_stages(requested: Sequence[str]) -> tuple[str, ...]:
    """Return the ordered dependency closure for explicitly selected stages."""
    if not requested or "all" in requested:
        return STAGE_ORDER
    unknown = sorted(set(requested) - set(STAGE_FILES))
    if unknown:
        raise ValueError(f"Unknown UDoc stage(s): {', '.join(unknown)}. Choose from: {', '.join(STAGE_FILES)}")
    required = set()
    def include(stage):
        if stage in required:
            return
        for dependency in STAGE_DEPENDENCIES[stage]:
            include(dependency)
        required.add(stage)
    for stage in requested:
        include(stage)
    return tuple(stage for stage in STAGE_ORDER if stage in required)

def run_stages(requested: Sequence[str], namespace: MutableMapping[str, object]) -> None:
    """Execute selected stage files in notebook globals to preserve shared outputs."""
    completed = namespace.setdefault("_UDOC_COMPLETED_STAGES", set())
    for stage in resolve_stages(requested):
        if stage in completed:
            print(f"Skipping already completed stage in this kernel: {stage}")
            continue
        for relative_path in STAGE_FILES[stage]:
            path = PACKAGE_ROOT / relative_path
            source = path.read_text(encoding="utf-8")
            code = compile(source, str(path), "exec")
            exec(code, namespace)
        completed.add(stage)
        print(f"Completed stage: {stage}")
