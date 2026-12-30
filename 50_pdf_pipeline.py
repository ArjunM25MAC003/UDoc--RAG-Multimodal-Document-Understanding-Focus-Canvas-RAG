import hashlib
import pickle
import pymupdf as fitz
from udoc.artifacts import (
    atomic_pickle_dump,
    atomic_write_text,
    checkpoint_signature,
    load_pickle,
)
import cv2
import networkx as nx
from PIL import Image, ImageDraw

# Keep corrupt-PDF diagnostics in PyMuPDF's message store instead of flooding
# the notebook with one stderr line for every malformed color-space object.
fitz.TOOLS.mupdf_display_errors(False)
fitz.TOOLS.mupdf_display_warnings(False)

XREF_RE = re.compile(
    r"\b(Table|Fig\.?|Figure|Section|Appendix)\s+"
    r"(\d+(?:\.\d+)?|[A-Z])\b",
    re.IGNORECASE,
)
_OCR = None


def _ocr_page(pil_img, page_index, start_id):
    global _OCR

    if _OCR is None:
        try:
            import easyocr
        except ImportError:
            _OCR = False
        else:
            _OCR = easyocr.Reader(
                ["en"],
                gpu=(DEVICE.type == "cuda"),
                model_storage_directory=str(Path(WORK_DIR) / "cache" / "easyocr"),
            )

    width, height = pil_img.size
    if _OCR is False:
        return ([
            {
                "id": start_id, "page": page_index, "type": "figure",
                "extraction_source": "visual_placeholder",
                "text": f"[Scanned Page {page_index + 1}; OCR unavailable]",
                "box_6d": [0.05, 0.05, 0.95, 0.95, 0.9, 0.9],
            }
        ], start_id + 1)
    regions, region_id = [], start_id

    for quad, text in _OCR.readtext(np.array(pil_img), paragraph=True):
        text = text.strip()
        if not text:
            continue

        xs = [point[0] for point in quad]
        ys = [point[1] for point in quad]

        x1 = max(0.0, min(xs) / width)
        y1 = max(0.0, min(ys) / height)
        x2 = min(1.0, max(x1 + 1e-3, max(xs) / width))
        y2 = min(1.0, max(y1 + 1e-3, max(ys) / height))

        digit_ratio = sum(char.isdigit() for char in text) / max(len(text), 1)
        region_type = "table" if digit_ratio > 0.25 else "text"

        regions.append(
            {
                "id": region_id,
                "page": page_index,
                "type": region_type,
                "extraction_source": "easyocr",
                "text": text,
                "box_6d": [
                    x1, y1, x2, y2,
                    x2 - x1, y2 - y1,
                ],
            }
        )
        region_id += 1

    if not regions:
        regions.append(
            {
                "id": region_id,
                "page": page_index,
                "type": "figure",
                "extraction_source": "visual_placeholder",
                "text": f"[Visual Page {page_index + 1}]",
                "box_6d": [0.05, 0.05, 0.95, 0.95, 0.9, 0.9],
            }
        )

    return regions, region_id


def _horiz_iou(box_a, box_b):
    intersection = max(
        0.0,
        min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]),
    )
    union = max(box_a[2], box_b[2]) - min(box_a[0], box_b[0])
    return intersection / (union + 1e-6)


def parse_pdf(pdf_path, dpi=120, max_pages=60):
    """Render a PDF and extract text, image, table, and OCR regions."""
    pages = []
    regions = []
    region_id = 0

    with fitz.open(pdf_path) as document:
        for page_index in range(min(len(document), max_pages)):
            page = document[page_index]
            pixmap = page.get_pixmap(dpi=dpi)
            image = Image.frombytes(
                "RGB",
                [pixmap.width, pixmap.height],
                pixmap.samples,
            )

            if max(image.size) > 1280:
                scale = 1280 / max(image.size)
                image = image.resize(
                    (
                        int(image.width * scale),
                        int(image.height * scale),
                    ),
                    Image.Resampling.LANCZOS,
                )

            pages.append(image)
            page_width = max(page.rect.width, 1.0)
            page_height = max(page.rect.height, 1.0)

            if len(page.get_text("text").strip()) < 20:
                page_regions, region_id = _ocr_page(
                    image,
                    page_index,
                    region_id,
                )
                regions.extend(page_regions)
                continue

            page_regions = []

            for block in page.get_text("dict").get("blocks", []):
                if block["type"] == 0:
                    lines = []
                    font_sizes = []

                    for line in block.get("lines", []):
                        spans = [
                            span["text"].strip()
                            for span in line.get("spans", [])
                            if span["text"].strip()
                        ]
                        font_sizes.extend(
                            span["size"] for span in line.get("spans", [])
                        )
                        if spans:
                            lines.append(" ".join(spans))

                    text = " ".join(lines).strip()
                    if not text:
                        continue

                    x1, y1, x2, y2 = block["bbox"]

                    if re.match(r"^(Table|Fig\.?|Figure)\s+\d+", text, re.I):
                        region_type = "caption"
                    elif (np.mean(font_sizes) if font_sizes else 10) >= 13.0 and len(text.split()) <= 16:
                        region_type = "header"
                    else:
                        region_type = "text"

                elif block["type"] == 1:
                    x1, y1, x2, y2 = block["bbox"]
                    text = f"[Visual Figure on Page {page_index + 1}]"
                    region_type = "figure"
                else:
                    continue

                x1n = max(0.0, min(1.0, x1 / page_width))
                y1n = max(0.0, min(1.0, y1 / page_height))
                x2n = min(1.0, max(x1n + 1e-3, x2 / page_width))
                y2n = min(1.0, max(y1n + 1e-3, y2 / page_height))

                page_regions.append(
                    {
                        "id": region_id,
                        "page": page_index,
                        "type": region_type,
                        "extraction_source": "embedded_image" if region_type == "figure" else "embedded_text",
                        "text": text,
                        "box_6d": [
                            x1n, y1n, x2n, y2n,
                            x2n - x1n, y2n - y1n,
                        ],
                    }
                )
                region_id += 1

            try:
                for table in page.find_tables().tables:
                    tx1, ty1, tx2, ty2 = [
                        table.bbox[0] / page_width,
                        table.bbox[1] / page_height,
                        table.bbox[2] / page_width,
                        table.bbox[3] / page_height,
                    ]

                    for region in page_regions:
                        box = region["box_6d"]
                        intersection = (
                            max(0, min(box[2], tx2) - max(box[0], tx1))
                            * max(0, min(box[3], ty2) - max(box[1], ty1))
                        )
                        if intersection / max(1e-6, box[4] * box[5]) > 0.5:
                            region["type"] = "table"

            except (AttributeError, RuntimeError, ValueError):
                pass

            regions.extend(page_regions)

    if not pages:
        raise ValueError(f"No readable PDF pages found in {pdf_path}")
    if not regions:
        raise ValueError(f"No text, image, or OCR regions extracted from {pdf_path}")

    return pages, regions


def build_cross_page_graph(regions):
    """Build reading-order, reference, caption, and continuation links."""
    region_count = len(regions)
    graph = nx.DiGraph()
    adjacency = torch.zeros((region_count, region_count), dtype=torch.float32)
    regions_by_page = {}

    for region in regions:
        graph.add_node(region["id"], **region)
        regions_by_page.setdefault(region["page"], []).append(region)

    active_header = None
    anchors = {}

    for page_index in sorted(regions_by_page):
        page_regions = sorted(
            regions_by_page[page_index],
            key=lambda region: (
                round(region["box_6d"][1], 2),
                region["box_6d"][0],
            ),
        )

        for index, region in enumerate(page_regions):
            region_id = region["id"]

            if index + 1 < len(page_regions):
                graph.add_edge(
                    region_id,
                    page_regions[index + 1]["id"],
                    rel="NEXT_IN_FLOW",
                )

            if region["type"] == "header":
                active_header = region_id
            elif active_header is not None:
                graph.add_edge(active_header, region_id, rel="PARENT_OF")
                if regions[active_header]["page"] != page_index:
                    adjacency[active_header, region_id] = 3.0
                    adjacency[region_id, active_header] = 3.0

            if region["type"] == "caption":
                match = XREF_RE.search(region["text"])
                if match:
                    key = (
                        f"{match.group(1).lower().rstrip('.')} "
                        f"{match.group(2).lower()}"
                    )
                    anchors[key] = region_id

                visual_regions = [
                    item for item in page_regions
                    if item["type"] in ("figure", "table")
                ]
                if visual_regions:
                    nearest = min(
                        visual_regions,
                        key=lambda item: abs(
                            item["box_6d"][1] - region["box_6d"][1]
                        ),
                    )
                    graph.add_edge(region_id, nearest["id"], rel="CAPTION_OF")
                    graph.add_edge(nearest["id"], region_id, rel="CAPTION_OF")

        # Link likely table or column continuations across adjacent pages.
        if page_index + 1 in regions_by_page:
            bottom_regions = [
                region for region in page_regions
                if region["box_6d"][3] > 0.72
            ]
            top_regions = [
                region for region in regions_by_page[page_index + 1]
                if region["box_6d"][1] < 0.28
            ]

            for bottom_region in bottom_regions:
                for top_region in top_regions:
                    if _horiz_iou(
                        bottom_region["box_6d"],
                        top_region["box_6d"],
                    ) > 0.60:
                        graph.add_edge(
                            bottom_region["id"],
                            top_region["id"],
                            rel="CONTINUES_ON",
                        )
                        graph.add_edge(
                            top_region["id"],
                            bottom_region["id"],
                            rel="CONTINUES_ON",
                        )
                        adjacency[bottom_region["id"], top_region["id"]] = 1.0
                        adjacency[top_region["id"], bottom_region["id"]] = 1.0

    # Link text that explicitly references a captioned table or figure.
    for region in regions:
        if region["type"] == "caption":
            continue

        for match in XREF_RE.finditer(region["text"]):
            key = (
                f"{match.group(1).lower().rstrip('.')} "
                f"{match.group(2).lower()}"
            )
            target_id = anchors.get(key)

            if target_id is not None and target_id != region["id"]:
                graph.add_edge(region["id"], target_id, rel="REFERS_TO")
                adjacency[region["id"], target_id] = 2.0
                adjacency[target_id, region["id"]] = 2.0

    return graph, adjacency


def render_focus_canvas(
    pil_page,
    target_regions,
    blur_sigma=6,
    dim_alpha=0.45,
    max_side=1280,
):
    """Keep selected regions sharp and dim the rest of the page."""
    image = pil_page.convert("RGB")
    width, height = image.size

    if max(width, height) > max_side:
        scale = max_side / float(max(width, height))
        image = image.resize(
            (int(width * scale), int(height * scale)),
            Image.Resampling.LANCZOS,
        )
        width, height = image.size

    array = np.array(image)
    background = cv2.GaussianBlur(
        array,
        (0, 0),
        sigmaX=blur_sigma,
    ).astype(np.float32)
    background = (
        background * (1 - dim_alpha) + 255 * dim_alpha
    ).astype(np.uint8)
    canvas = background.copy()

    boxes = []
    for region in target_regions:
        x1, y1, x2, y2, _, _ = region["box_6d"]
        px1 = max(0, int(x1 * width) - 8)
        py1 = max(0, int(y1 * height) - 8)
        px2 = min(width, max(px1 + 6, int(x2 * width) + 8))
        py2 = min(height, max(py1 + 6, int(y2 * height) + 8))

        canvas[py1:py2, px1:px2] = array[py1:py2, px1:px2]
        boxes.append((region["id"], px1, py1, px2, py2))

    output = Image.fromarray(canvas)
    draw = ImageDraw.Draw(output)

    for region_id, px1, py1, px2, py2 in boxes:
        label = f"R{region_id}"
        label_y = max(0, py1 - 18)
        draw.rectangle([px1, py1, px2, py2], outline=(220, 30, 30), width=3)
        draw.rectangle(
            [px1, label_y, min(width, px1 + 10 * len(label) + 8), min(height, label_y + 18)],
            fill=(220, 30, 30),
        )
        draw.text((px1 + 4, label_y + 3), label, fill=(255, 255, 255))

    return output


# Parse PDFs and build their cross-page graphs.
if not local_pdfs:
    raise RuntimeError("No PDFs are available in local_pdfs to parse.")

_parse_cache_path = Path(WORK_DIR) / "cache" / "parsed_documents.pkl"
_per_document_cache_dir = Path(WORK_DIR) / "cache" / "parsed_documents"
_per_document_cache_dir.mkdir(parents=True, exist_ok=True)
_easyocr_available = importlib.util.find_spec("easyocr") is not None
try:
    _easyocr_version = version("easyocr") if _easyocr_available else None
except Exception:
    _easyocr_version = "unknown"
_parse_cache_signature = checkpoint_signature({
    "parser": 2, "dpi": 120, "max_pages": 60,
    "easyocr_available": _easyocr_available,
    "easyocr_version": _easyocr_version,
    "sources": [
        (doc_id, str(Path(pdf_path).resolve()), Path(pdf_path).stat().st_size,
         Path(pdf_path).stat().st_mtime_ns)
        for doc_id, pdf_path in sorted(local_pdfs.items())
    ],
})
_parse_cache = None
if _parse_cache_path.exists():
    try:
        _parse_cache = load_pickle(_parse_cache_path)
    except (OSError, EOFError, pickle.PickleError, AttributeError, ValueError, ImportError):
        _parse_cache = None

if _parse_cache and _parse_cache.get("signature") == _parse_cache_signature:
    PARSED_DOCS = _parse_cache["parsed_docs"]
    document_rows = _parse_cache["document_rows"]
    mupdf_issue_rows = _parse_cache.get("mupdf_issue_rows", [])
    print(f"Reused parsed documents from {_parse_cache_path}")
else:
    PARSED_DOCS = {}
    document_rows = []
    mupdf_issue_rows = []
    _document_count = len(local_pdfs)
    for _document_number, (doc_id, pdf_path) in enumerate(local_pdfs.items(), start=1):
        source_path = Path(pdf_path).resolve()
        source_stat = source_path.stat()
        doc_signature = checkpoint_signature({
            "parser": 2,
            "dpi": 120,
            "max_pages": 60,
            "easyocr_available": _easyocr_available,
            "easyocr_version": _easyocr_version,
            "doc_id": doc_id,
            "source": (str(source_path), source_stat.st_size, source_stat.st_mtime_ns),
        })
        doc_key = hashlib.sha256(str(doc_id).encode("utf-8")).hexdigest()[:20]
        doc_cache_path = _per_document_cache_dir / f"{doc_key}.pkl"
        doc_cache = None
        if doc_cache_path.exists():
            try:
                doc_cache = load_pickle(doc_cache_path)
            except (OSError, EOFError, pickle.PickleError, AttributeError, ValueError, ImportError):
                doc_cache = None

        if doc_cache and doc_cache.get("signature") == doc_signature:
            parsed_doc = doc_cache["document"]
            summary_row = doc_cache["summary"]
            mupdf_messages = doc_cache.get("mupdf_messages", "")
        else:
            fitz.TOOLS.reset_mupdf_warnings()
            pages, regions = parse_pdf(pdf_path)
            mupdf_messages = fitz.TOOLS.mupdf_warnings(reset=True).strip()
            graph, adjacency = build_cross_page_graph(regions)
            parsed_doc = {
                "pages": pages,
                "regions": regions,
                "graph": graph,
                "bridge_adj": adjacency,
            }
            summary_row = {
                "Document": doc_id,
                "Pages": len(pages),
                "Regions": len(regions),
                "Cross-page bridge edges": int(
                    torch.triu(adjacency > 0, diagonal=1).sum().item()
                ),
            }
            atomic_pickle_dump(
                {
                    "signature": doc_signature,
                    "document": parsed_doc,
                    "summary": summary_row,
                    "mupdf_messages": mupdf_messages,
                },
                doc_cache_path,
            )

        PARSED_DOCS[doc_id] = parsed_doc
        document_rows.append(summary_row)
        if mupdf_messages:
            mupdf_issue_rows.append({"doc_id": doc_id, "messages": mupdf_messages})
        if _document_number == 1 or _document_number % 10 == 0 or _document_number == _document_count:
            print(f"PDF parsing progress: {_document_number}/{_document_count} documents")

    atomic_pickle_dump(
        {
            "signature": _parse_cache_signature,
            "parsed_docs": PARSED_DOCS,
            "document_rows": document_rows,
            "mupdf_issue_rows": mupdf_issue_rows,
        },
        _parse_cache_path,
    )
    print(f"Cached parsed documents at {_parse_cache_path}")

mupdf_log_path = Path(WORK_DIR) / "mupdf_pdf_diagnostics.log"
if mupdf_issue_rows:
    diagnostic_text = "\n\n".join(
        f"[{row['doc_id']}]\n{row['messages']}" for row in mupdf_issue_rows
    ) + "\n"
    atomic_write_text(diagnostic_text, mupdf_log_path)
    print(
        f"MuPDF reported recoverable diagnostics for {len(mupdf_issue_rows)} PDFs; "
        f"details saved to {mupdf_log_path}"
    )
else:
    atomic_write_text("No MuPDF diagnostics reported.\n", mupdf_log_path)

# Release EasyOCR before loading the larger VLM.
if _OCR is not None:
    del _OCR
    _OCR = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Show a compact corpus summary and save document-level details.
document_summary = pd.DataFrame(document_rows)
document_summary_path = Path(WORK_DIR) / "parsed_document_summary.csv"
document_summary.to_csv(document_summary_path, index=False)

corpus_summary = pd.DataFrame(
    [
        {
            "Documents parsed": len(document_summary),
            "Total pages": int(document_summary["Pages"].sum()),
            "Total regions": int(document_summary["Regions"].sum()),
            "Cross-page bridge edges": int(
                document_summary["Cross-page bridge edges"].sum()
            ),
        }
    ]
)

display(corpus_summary)
print(f"Saved per-document details to: {document_summary_path}")

# Show one representative raw-page / Focus-Canvas comparison.
sample_doc_id = sorted(PARSED_DOCS)[0]
sample_doc = PARSED_DOCS[sample_doc_id]
sample_page_id = next(
    (
        page_id
        for page_id in range(len(sample_doc["pages"]))
        if any(region["page"] == page_id for region in sample_doc["regions"])
    ),
    0,
)
sample_regions = [
    region
    for region in sample_doc["regions"]
    if region["page"] == sample_page_id
][:5]

fig, axes = plt.subplots(1, 2, figsize=(10, 6))
axes[0].imshow(sample_doc["pages"][sample_page_id])
axes[0].set_title(f"Raw page {sample_page_id + 1}")
axes[0].axis("off")

axes[1].imshow(
    render_focus_canvas(
        sample_doc["pages"][sample_page_id],
        sample_regions,
    )
)
axes[1].set_title("Focus-Canvas preview")
axes[1].axis("off")

fig.suptitle(f"Parsing preview: {sample_doc_id}")
fig.tight_layout()

preview_path = Path(WORK_DIR) / "figures" / "fig2_focus_canvas_preview.png"
fig.savefig(preview_path, dpi=200, bbox_inches="tight")
plt.show()
print(f"Saved Focus-Canvas preview to: {preview_path}")
