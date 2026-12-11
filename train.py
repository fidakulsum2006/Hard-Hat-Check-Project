"""Fine-tune YOLOv8n; pick weights by validation, then score on held-out test."""
import argparse
import json
import os
import shutil
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/helmet/dataset.yaml")
    p.add_argument("--base", default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--name", default="helmet-v8n")
    a = p.parse_args()
    device = ("0" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    model = YOLO(a.base)
    model.train(data=str(a.data.resolve()), epochs=a.epochs, imgsz=a.imgsz,
                batch=a.batch, device=device, workers=a.workers, seed=42,
                project=str(ROOT / "runs"), name=a.name, plots=True)
    best = Path(model.trainer.best)
    run_root = best.parent.parent
    model_path = ROOT / "models" / "best.pt"
    model_path.parent.mkdir(exist_ok=True)
    shutil.copy2(best, model_path)
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    cfg = yaml.safe_load(a.data.read_text(encoding="utf-8"))
    droot = Path(cfg["path"])
    counts = {split: len(list((droot / cfg[split]).glob("*.jpg"))) for split in ("train", "val", "test")}
    metrics = YOLO(str(model_path)).val(data=str(a.data.resolve()), split="test",
        imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=device,
        project=str(ROOT / "runs"), name=a.name + "-heldout", plots=True)
    values = {"model": "YOLOv8n", "device": device, "epochs": a.epochs,
              "image_size": a.imgsz, "batch_size": a.batch, "images": counts,
              "test_mAP50": float(metrics.box.map50),
              "test_mAP50_95": float(metrics.box.map),
              "test_mean_precision": float(metrics.box.mp),
              "test_mean_recall": float(metrics.box.mr)}
    (dest / "metrics.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    for n in ("results.csv", "results.png"):
        if (run_root / n).is_file():
            shutil.copy2(run_root / n, dest / n)
    for n in ("confusion_matrix.png", "BoxPR_curve.png"):
        f = Path(metrics.save_dir) / n
        if f.is_file():
            shutil.copy2(f, dest / n)
    print(json.dumps(values, indent=2), flush=True)
if __name__ == "__main__":
    main()
