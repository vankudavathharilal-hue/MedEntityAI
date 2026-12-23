"""Load annotated documents, tokenize, and convert exact character spans to BIO."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "test")
LABELS = ("O", "B-DISEASE", "I-DISEASE")
TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)

def tokenize(text):
    return [(m.group(), m.start(), m.end()) for m in TOKEN.finditer(text)]

def bio(doc):
    toks = tokenize(doc["text"])
    tags = ["O"] * len(toks)
    for s, e in sorted(doc["spans"]):
        ids = [i for i, (_, a, b) in enumerate(toks) if a < e and b > s]
        if not ids or toks[ids[0]][1] != s or toks[ids[-1]][2] != e:
            raise ValueError(f'{doc["id"]}: annotation not aligned to token edges: {s}:{e}')
        if any(tags[i] != "O" for i in ids):
            raise ValueError(f'{doc["id"]}: overlapping annotations')
        for j, i in enumerate(ids):
            tags[i] = "B-DISEASE" if j == 0 else "I-DISEASE"
    return toks, tags

def spans_from_bio(toks, tags):
    if len(toks) != len(tags):
        raise ValueError("Token/tag length mismatch")
    spans = []
    start = end = None
    for (_, a, b), tag in zip(toks, tags):
        if tag == "I-DISEASE" and start is not None:
            end = b
        else:
            if start is not None:
                spans.append((start, end))
            start, end = (a, b) if tag != "O" else (None, None)
    if start is not None:
        spans.append((start, end))
    return spans

def load(dataset="demo"):
    if dataset not in ("demo", "ncbi"):
        raise ValueError("Dataset must be demo or ncbi")
    result, ids, texts = {}, set(), set()
    for split in SPLITS:
        path = ROOT / "data" / "raw" / dataset / f"{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. For NCBI run python -m src.download_ncbi first.")
        docs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not docs:
            raise ValueError(f"Empty split: {split}")
        for doc in docs:
            if doc["id"] in ids or doc["text"] in texts:
                raise ValueError("Duplicate document id/text across corpus; inspect before training")
            ids.add(doc["id"]); texts.add(doc["text"])
            bio(doc)
        result[split] = docs
    return result
