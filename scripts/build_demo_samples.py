"""Build the hosted demo's precomputed results (demo/samples/) from the active release.

Usage (from the repository root, with the backend's Python environment):
    python scripts/build_demo_samples.py --outside <folder of photos not in the index>

The hosted demo (GitHub Pages) has no API behind it, so every search it shows is
computed here, with the backend's own code: the active release's FAISS index, the
pinned CLIP model and ``search_index``. Two kinds of query:

- each of the 100 indexed photos, searched against the other 99 (its own match,
  similarity 1.0, is left out);
- photos that are *not* in the index (``--outside``; the demo uses the 11th
  Open Images photo of each class, from ``fetch_demo_dataset.py --per-class 11``).

For the outside photos the top 5 are also checked against ``POST /search-image``
(the API's own response), so the page shows exactly what the API returns.
Images are copied downscaled (longest side 640 px) with their CC BY 2.0 credits.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START = Path.cwd()  # resolve the arguments here, before moving to backend/
sys.path.insert(0, str(ROOT / "backend"))
os.chdir(ROOT / "backend")

import main  # noqa: E402  (the API module: loads the release exactly as the server does)
from embeddings import generate_embedding  # noqa: E402
from faiss_index import search_index  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

K = 5
MAX_SIDE = 640


def credits(folder: Path) -> dict[str, dict]:
    with open(folder / "CREDITS.csv", newline="") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def save_small(src: Path, dest: Path) -> None:
    im = Image.open(src).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    im.save(dest, "JPEG", quality=82, optimize=True, progressive=True)


def main_() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outside", type=Path, required=True, help="photos not in the index, with CREDITS.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "demo" / "samples")
    args = ap.parse_args()
    outside_dir = (START / args.outside).resolve()
    out = (START / args.out).resolve()

    main.load_index_and_metadata()
    if main.runtime_mode != "release":
        raise SystemExit(f"no active release (runtime mode {main.runtime_mode})")
    index, metadata = main.index, main.metadata
    manifest = json.loads(
        (main.release_store.root / "releases" / main.active_release_id / "manifest.json").read_text()
    )
    dataset = Path(main.DATASET_DIR)
    indexed_credits = credits(dataset)
    outside_credits = credits(outside_dir)
    indexed = {int(i): Path(p).name for i, p in metadata.items()}
    outside = sorted(f for f in outside_credits if f not in set(indexed.values()))

    (out / "img").mkdir(parents=True, exist_ok=True)
    for old in (out / "img").glob("*.jpg"):
        old.unlink()

    def photo(name: str, row: dict) -> dict:
        return {
            "file": f"img/{name}",
            "class": row["class"],
            "author": row["author"],
            "licence": row["license"],
            "source": row["source"],
        }

    photos = {}
    for name in sorted(indexed.values()):
        save_small(dataset / name, out / "img" / name)
        photos[name] = photo(name, indexed_credits[name])
    for name in outside:
        save_small(outside_dir / name, out / "img" / name)
        photos[name] = photo(name, outside_credits[name])

    def hits(name: str, path: Path, leave_out_self: bool) -> list[dict]:
        found = search_index(index, generate_embedding(str(path)), top_k=K + leave_out_self)
        rows = [(indexed[int(i)], float(s)) for i, s in found]
        if leave_out_self:
            assert rows[0][0] == name, f"{name}: its own match is not first ({rows[0]})"
            rows = rows[1:]
        return [{"name": n, "score": round(s, 4)} for n, s in rows[:K]]

    queries = []
    client = TestClient(main.app)
    for name in outside:
        results = hits(name, outside_dir / name, leave_out_self=False)
        with open(outside_dir / name, "rb") as f:
            r = client.post("/search-image", files={"file": (name, f.read(), "image/jpeg")})
        r.raise_for_status()
        api = [(Path(x["path"]).name, round(x["score"], 4)) for x in r.json()["results"]]
        mine = [(x["name"], x["score"]) for x in results]
        assert [n for n, _ in api] == [n for n, _ in mine], f"{name}: API {api} != {mine}"
        assert all(abs(a[1] - b[1]) < 1e-3 for a, b in zip(api, mine)), f"{name}: scores differ"
        queries.append({"name": name, "in_index": False, "results": results})
    for name in sorted(indexed.values()):
        queries.append({"name": name, "in_index": True, "results": hits(name, dataset / name, True)})

    # How often the top 5 share the query's Open Images class (leave-one-out, indexed photos).
    per_class = defaultdict(list)
    for q in queries:
        if q["in_index"]:
            cls = photos[q["name"]]["class"]
            per_class[cls].append(sum(photos[h["name"]]["class"] == cls for h in q["results"]) / K)
    summary = {
        "precision_at_5": round(sum(sum(v) for v in per_class.values()) / sum(len(v) for v in per_class.values()), 3),
        "by_class": {c: round(sum(v) / len(v), 2) for c, v in sorted(per_class.items())},
        "outside_top1_same_class": sum(
            photos[q["results"][0]["name"]]["class"] == photos[q["name"]]["class"] for q in queries if not q["in_index"]
        ),
        "outside_count": len(outside),
    }

    data = {
        "release_id": main.active_release_id,
        "model": f'{manifest["embedding"]["model_name"]}@{manifest["embedding"]["model_revision"][:8]}',
        "indexed": len(indexed),
        "k": K,
        "summary": summary,
        "photos": photos,
        "queries": queries,
    }
    (out / "results.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{len(queries)} queries ({len(outside)} outside the index), {len(photos)} photos, {size / 1e6:.1f} MB")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main_())
