from pathlib import Path
import uuid
import numpy as np
import pandas as pd
import torch
import faiss
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display

upload_widget = widgets.FileUpload(
    accept=".pdf,application/pdf",
    multiple=False,
    description="Upload PDF",
)
question_widget = widgets.Textarea(
    placeholder="Type a question about the uploaded document",
    description="Question:",
    layout=widgets.Layout(width="700px", height="80px"),
)
run_button = widgets.Button(
    description="Run question",
    button_style="primary",
    icon="play",
)
output_widget = widgets.Output()


def get_uploaded_pdf(upload_value):
    """Support both ipywidgets 7 and 8 FileUpload value formats."""
    if not upload_value:
        raise ValueError("Upload a PDF first.")

    if isinstance(upload_value, dict):  # ipywidgets 7
        filename, file_info = next(iter(upload_value.items()))
        content = file_info["content"]
    else:  # ipywidgets 8
        file_info = upload_value[0]
        filename = file_info.get("name", "uploaded_document.pdf")
        content = file_info["content"]

    return Path(filename).name, bytes(content)


def run_uploaded_document(_button):
    with output_widget:
        output_widget.clear_output()

        try:
            if "udoc_rag" not in globals() or "VLM" not in globals():
                raise RuntimeError(
                    "Load the retriever and VLM first by running the notebook's "
                    "Track 2 model-loading cells."
                )

            question = question_widget.value.strip()
            if not question:
                raise ValueError("Enter a question about the PDF.")

            filename, pdf_bytes = get_uploaded_pdf(upload_widget.value)
            if not filename.lower().endswith(".pdf"):
                raise ValueError("Please upload a PDF file.")

            upload_dir = Path(WORK_DIR) / "pdfs" / "interactive_uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            pdf_path = upload_dir / f"{uuid.uuid4().hex}_{filename}"
            pdf_path.write_bytes(pdf_bytes)

            print(f"Processing uploaded document: {filename}")

            # Parse pages and regions, then create the cross-page graph.
            pages, regions = parse_pdf(pdf_path)
            graph, adjacency = build_cross_page_graph(regions)
            new_doc = {
                "pages": pages,
                "regions": regions,
                "graph": graph,
                "bridge_adj": adjacency,
            }

            # Encode the document and create dense and lexical indexes.
            udoc_rag.eval()
            imgs, boxes_px, boxes_6d, ids, mask, page_ids, adj, region_ids = (
                pack_doc_tensors(new_doc)
            )

            with torch.no_grad():
                encoded = udoc_rag.encode_long_doc(
                    imgs,
                    boxes_px,
                    boxes_6d,
                    ids,
                    mask,
                    page_ids,
                    adj,
                )
                embeddings = (
                    encoded["rag_embs"]
                    .float()
                    .cpu()
                    .numpy()
                    .astype("float32")
                )

            dense_index = faiss.IndexFlatIP(embeddings.shape[1])
            dense_index.add(embeddings)
            bm25_index = BM25Okapi(
                [region["text"].lower().split() or ["empty"] for region in regions]
            )

            indexed_doc = {
                **new_doc,
                "faiss": dense_index,
                "bm25": bm25_index,
                "tensors": (
                    imgs.cpu(),
                    boxes_px.cpu(),
                    boxes_6d.cpu(),
                    ids.cpu(),
                    mask.cpu(),
                    page_ids.cpu(),
                    adj.cpu(),
                ),
            }

            # Hybrid retrieval plus one-hop cross-page graph expansion.
            retrieved, alpha_v, alpha_s, fused = retrieve_and_gate(
                indexed_doc,
                question,
                top_k=5,
                hops=1,
            )

            # Generate the answer using retrieved evidence and the modality gate.
            answer, visual_page_count, context_pages = vlm_generate(
                indexed_doc,
                question,
                retrieved,
                alpha_v,
                alpha_s,
                fused,
                mode="udoc_plus_rag",
            )

            print(f"\nQuestion: {question}")
            print(f"\nAnswer: {answer}")
            print(f"Pages parsed: {len(pages)}")
            print(f"Regions extracted: {len(regions)}")
            print(f"Evidence pages in context: {[p + 1 for p in context_pages]}")
            print(f"Visual pages sent to the VLM: {visual_page_count}")

            # Show the highest-scoring retrieval candidates and gate outputs.
            region_by_id = {region["id"]: region for region in regions}
            top_ids = sorted(
                fused,
                key=lambda region_id: (-fused[region_id], region_id),
            )[:10]

            evidence_rows = []
            for region_id in top_ids:
                region = region_by_id.get(region_id)
                if region is None:
                    continue

                evidence_rows.append(
                    {
                        "Region": f"R{region_id}",
                        "Page": int(region["page"]) + 1,
                        "Type": region["type"],
                        "Fusion score": round(float(fused[region_id]), 4),
                        "Visual gate": round(float(alpha_v[region_id]), 3),
                        "Text gate": round(float(alpha_s[region_id]), 3),
                        "Text": str(region["text"])[:200],
                    }
                )

            print("\nTop retrieved evidence:")
            display(pd.DataFrame(evidence_rows))

            # Show a Focus-Canvas for the highest-ranked page selected by the gate.
            selected = sorted(
                retrieved,
                key=lambda region: (
                    -fused.get(region["id"], 0.0),
                    region["id"],
                ),
            )[:48]

            regions_by_page = {}
            for region in selected:
                regions_by_page.setdefault(region["page"], []).append(region)

            ranked_pages = sorted(
                regions_by_page,
                key=lambda page: max(
                    fused.get(region["id"], 0.0)
                    for region in regions_by_page[page]
                ),
                reverse=True,
            )

            visual_candidates = [
                page
                for page in ranked_pages
                if any(
                    alpha_v[region["id"]] >= alpha_s[region["id"]]
                    or region["type"] in ("table", "figure")
                    for region in regions_by_page[page]
                )
            ]
            visual_pages = visual_candidates[:3]

            if visual_pages:
                page_id = visual_pages[0]
                canvas = render_focus_canvas(
                    pages[page_id],
                    regions_by_page[page_id],
                )
                plt.figure(figsize=(9, 10))
                plt.imshow(canvas)
                plt.title(f"Focus-Canvas sent to the VLM — page {page_id + 1}")
                plt.axis("off")
                plt.show()
            else:
                print("\nThe visual gate selected no page image for this question.")

        except Exception as exc:
            print(f"{type(exc).__name__}: {exc}")


run_button.on_click(run_uploaded_document)

display(
    widgets.VBox(
        [
            widgets.HTML("<b>Ask a question about a PDF</b>"),
            upload_widget,
            question_widget,
            run_button,
            output_widget,
        ]
    )
)