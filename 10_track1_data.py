import json
from torch.utils.data import Dataset
from datasets import load_dataset
from torchvision import transforms

FUNSD_TAG_MAP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3}  # other, header, question, answer

IMG_TF = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def group_funsd_entities(words, bboxes, ner_tags):
    entities, cur = [], None
    for w, box, tag in zip(words, bboxes, ner_tags):
        tag = int(tag)
        cls_id = FUNSD_TAG_MAP[tag]
        if (tag in (2, 4, 6) and cur and cur["label"] == cls_id) or (
            tag == 0 and cur and cur["label"] == 0 and len(cur["words"]) < 12
        ):
            cur["words"].append(w)
            cur["bbox"] = [
                min(cur["bbox"][0], box[0]), min(cur["bbox"][1], box[1]),
                max(cur["bbox"][2], box[2]), max(cur["bbox"][3], box[3]),
            ]
        else:
            if cur: entities.append(cur)
            cur = {"words": [w], "bbox": list(box), "label": cls_id}
    if cur: entities.append(cur)
    for e in entities:
        e["text"] = " ".join(e["words"]).strip() or "[EMPTY]"
    return entities

class FUNSDRegionDataset(Dataset):
    def __init__(self, split="train"):
        self.ds = load_dataset("nielsr/funsd-layoutlmv3", split=split)

    def __len__(self): return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        words = item["tokens"] if "tokens" in item else item["words"]
        ents = group_funsd_entities(words, item["bboxes"], item["ner_tags"])
        img_t = IMG_TF(item["image"].convert("RGB"))

        b_px, b_6d, labels, texts = [], [], [], []
        for e in ents:
            x1 = max(0.0, min(1.0, e["bbox"][0] / 1000.0))
            y1 = max(0.0, min(1.0, e["bbox"][1] / 1000.0))
            x2 = max(x1 + 1e-3, min(1.0, e["bbox"][2] / 1000.0))
            y2 = max(y1 + 1e-3, min(1.0, e["bbox"][3] / 1000.0))
            b_6d.append([x1, y1, x2, y2, x2 - x1, y2 - y1])
            b_px.append([0.0, x1 * 512, y1 * 512, min(512.0, max(x1 * 512 + 1, x2 * 512)), min(512.0, max(y1 * 512 + 1, y2 * 512))])
            labels.append(e["label"]); texts.append(e["text"])

        return {
            "image": img_t, "texts": texts,
            "boxes_px": torch.tensor(b_px, dtype=torch.float32),
            "boxes_6d": torch.tensor(b_6d, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

def _normalized_box(box, width, height):
    x1, y1, x2, y2 = map(float, box)
    x1, x2 = sorted((max(0.0, min(width - 1.0, x1)), max(0.0, min(width, x2))))
    y1, y2 = sorted((max(0.0, min(height - 1.0, y1)), max(0.0, min(height, y2))))
    x2, y2 = min(width, max(x1 + 1.0, x2)), min(height, max(y1 + 1.0, y2))
    x1n, y1n, x2n, y2n = x1 / width, y1 / height, x2 / width, y2 / height
    x2n, y2n = min(1.0, max(x1n + 1e-4, x2n)), min(1.0, max(y1n + 1e-4, y2n))
    return [x1n, y1n, x2n, y2n, x2n - x1n, y2n - y1n]


def _cord_label_map(rows):
    categories = set()
    for row in rows:
        ground_truth = row.get("ground_truth")
        if isinstance(ground_truth, str):
            ground_truth = json.loads(ground_truth)
        categories.update(line.get("category") for line in ground_truth.get("valid_line", []) if line.get("category"))
    if not categories:
        raise ValueError("CORD-v2 has no valid_line categories in its training split.")
    return {name: index for index, name in enumerate(sorted(categories))}


class CORDRegionDataset(Dataset):
    """Adapt CORD receipt lines and their word quadrilaterals into regions."""
    def __init__(self, split="train", label2id=None):
        self.ds = load_dataset("naver-clova-ix/cord-v2", split=split)
        self.label2id = _cord_label_map(self.ds) if label2id is None else dict(label2id)
        self.class_names = [name for name, _ in sorted(self.label2id.items(), key=lambda pair: pair[1])]
        self.num_classes = len(self.class_names)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        row = self.ds[idx]
        image = row["image"].convert("RGB")
        width, height = image.size
        ground_truth = row["ground_truth"]
        if isinstance(ground_truth, str):
            ground_truth = json.loads(ground_truth)
        boxes, texts, labels = [], [], []
        for line in ground_truth.get("valid_line", []):
            category, words = line.get("category"), line.get("words", [])
            if not words or category not in self.label2id:
                continue
            quads = [word.get("quad", {}) for word in words]
            xs = [float(point[key]) for point in quads for key in ("x1", "x2", "x3", "x4") if key in point]
            ys = [float(point[key]) for point in quads for key in ("y1", "y2", "y3", "y4") if key in point]
            if not xs or not ys:
                continue
            boxes.append(_normalized_box([min(xs), min(ys), max(xs), max(ys)], width, height))
            texts.append(" ".join(str(word.get("text", "")) for word in words).strip() or "[EMPTY]")
            labels.append(self.label2id[category])
        if not boxes:
            boxes, texts, labels = [[0, 0, 1, 1, 1, 1]], ["[EMPTY]"], [0]
        boxes_6d = torch.tensor(boxes, dtype=torch.float32)
        pixels = boxes_6d[:, :4] * 512
        boxes_px = torch.cat((torch.zeros((len(boxes), 1)), pixels), dim=1)
        return {"image": IMG_TF(image), "texts": texts, "boxes_px": boxes_px,
                "boxes_6d": boxes_6d, "labels": torch.tensor(labels, dtype=torch.long)}





funsd_train = FUNSDRegionDataset("train")
funsd_test = FUNSDRegionDataset("test")
print(f"FUNSD loaded: train={len(funsd_train)}, test={len(funsd_test)}")
