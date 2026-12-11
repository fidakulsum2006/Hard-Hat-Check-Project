"""Pick short demo examples from the development split, not the final test set."""
import json
import shutil
from pathlib import Path
from ultralytics import YOLO
import cv2
from detector import predict, annotate

base = Path("data/helmet")
rows = {r["image"]: r for r in json.loads((base / "manifest.json").read_text()) if r["split"] == "val"}
model = YOLO("models/best.pt")
seen = set()
files = sorted((base / "val/images").glob("*.jpg"))
choices = {}
for f in files:
    labels = (base / "val/labels" / f.with_suffix(".txt").name).read_text().splitlines()
    actual = {int(x.split()[0]) for x in labels}
    wanted = {(0,): "helmet_example", (1,): "no_helmet_example", (0,1): "mixed_example"}.get(tuple(sorted(actual)))
    if not wanted:
        continue
    img = cv2.imread(str(f))
    result = predict(model, img, .25, 384)
    predicted = {p.kind for p in result}
    if actual != predicted:
        continue
    score = min(max(p.confidence for p in result if p.kind == kind) for kind in actual)
    prev = choices.get(wanted)
    if prev is None or score > prev[0]:
        choices[wanted] = score, f, img, result
dest = Path("samples")
dest.mkdir(exist_ok=True)
credits = ["# Demo images", "", "Source: [Ultralytics Construction-PPE Dataset](https://docs.ultralytics.com/datasets/detect/construction-ppe), Ultralytics team, November 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptation: image resizing and renaming. The examples were selected from the development validation split for demonstration only; they are not the held-out evaluation.", ""]
for name, (score, f, img, result) in sorted(choices.items()):
    shutil.copy2(f, dest / (name + ".jpg"))
    credits.append(f"- {name}.jpg: `{rows[f.name]['source']}`")
    cv2.imwrite(f"/tmp/hari-{name}-annotated.jpg", annotate(img, result))
    print(name, f.name, round(score, 3), len(result))
(dest / "ATTRIBUTION.md").write_text("\n".join(credits) + "\n", encoding="utf-8")
assert choices, "At least one demo example must be available"
