"""Build two-class YOLO data from the Ultralytics Construction-PPE ZIP."""
import argparse
import hashlib
import io
import json
import random
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
import yaml
from PIL import Image

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("data/construction-ppe.zip"))
    p.add_argument("--out", type=Path, default=Path("data/helmet"))
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--test-limit", type=int, default=0)
    a = p.parse_args()
    if not a.archive.is_file():
        a.archive.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.archive.with_suffix(".part")
        print("Downloading", URL, flush=True)
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(a.archive)
    if a.out.exists() and any(a.out.iterdir()):
        p.error(f"Output already exists: {a.out}. Pick a new --out directory.")
    rng = random.Random(42)
    with zipfile.ZipFile(a.archive) as z:
        members = {str(PurePosixPath(n)): n for n in z.namelist() if not n.endswith("/")}
        yml = next((n for n in members if PurePosixPath(n).name == "construction-ppe.yaml"), None)
        if yml is None:
            yml = next((n for n in members if n.endswith((".yaml", ".yml"))), None)
        if yml is None:
            raise ValueError("Dataset YAML not found in archive")
        cfg = yaml.safe_load(z.read(members[yml]))
        names = cfg["names"]
        items = names.items() if isinstance(names, dict) else enumerate(names)
        canonical = {"helmet": 0, "no_helmet": 1, "nohelmet": 1}
        remap = {int(k): canonical[s] for k, v in items
                 if (s := str(v).lower().replace("-", "_").replace(" ", "_")) in canonical}
        if set(remap.values()) != {0, 1}:
            raise ValueError(f"Expected helmet and no_helmet, found {names}")
        print(f"Class remap: {remap}", flush=True)
        data = {"train": [], "val": [], "test": []}
        seen = set()
        for n in sorted(members):
            path = PurePosixPath(n)
            if path.suffix.lower() not in IMAGE_EXT or "images" not in path.parts:
                continue
            i = path.parts.index("images")
            if len(path.parts) <= i + 2:
                continue
            split = {"train": "train", "val": "val", "valid": "val", "test": "test"}.get(path.parts[i+1])
            if not split:
                continue
            label = PurePosixPath(*path.parts[:i], "labels", *path.parts[i+1:]).with_suffix(".txt")
            if str(label) not in members:
                continue
            blob = z.read(members[n])
            digest = hashlib.sha256(blob).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            lines = z.read(members[str(label)]).decode("utf-8").splitlines()
            boxes = []
            for line in lines:
                x = line.split()
                if len(x) != 5 or int(x[0]) not in remap:
                    continue
                coords = [float(v) for v in x[1:]]
                if all(0 <= v <= 1 for v in coords) and min(coords[2:]) > 0:
                    boxes.append(f"{remap[int(x[0])]} " + " ".join(x[1:]))
            data[split].append((n, digest, boxes))
        for split in data:
            rng.shuffle(data[split])
        if not data["test"]:
            # Reserve the released validation split for final testing.
            # Create development validation solely from the released training split.
            data["test"] = data["val"]
            n = max(1, round(len(data["train"]) * 0.15))
            data["val"], data["train"] = data["train"][:n], data["train"][n:]
        manifest = []
        for split in data:
            limit = getattr(a, f"{split}_limit")
            rows = data[split][:limit or None]
            counts = Counter()
            for n, digest, boxes in rows:
                stem = digest[:20]
                src = z.read(members[n])
                img = Image.open(io.BytesIO(src)).convert("RGB")
                img.thumbnail((960, 960), Image.Resampling.LANCZOS)
                directory = a.out / split
                (directory / "images").mkdir(parents=True, exist_ok=True)
                (directory / "labels").mkdir(parents=True, exist_ok=True)
                img.save(directory / "images" / f"{stem}.jpg", quality=90)
                (directory / "labels" / f"{stem}.txt").write_text("\n".join(boxes), encoding="utf-8")
                counts.update(b.split()[0] for b in boxes)
                manifest.append({"split": split, "source": n, "sha256": digest, "image": f"{stem}.jpg"})
            print(split, len(rows), dict(counts), flush=True)
            if not rows or not all(counts[str(k)] > 0 for k in (0, 1)):
                raise ValueError(f"{split} needs examples of both classes")
        root = a.out.resolve()
        (root / "dataset.yaml").write_text(yaml.safe_dump({
            "path": str(root), "train": "train/images", "val": "val/images",
            "test": "test/images", "names": {0: "helmet", 1: "no_helmet"},
        }, sort_keys=False), encoding="utf-8")
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
if __name__ == "__main__":
    main()
