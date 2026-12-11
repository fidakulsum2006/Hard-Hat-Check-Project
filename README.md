# Hard Hat Check

A final-year computer-vision prototype for worksite safety. A fine-tuned **YOLOv8n** detector identifies visible hard hats and visible heads without a hard hat. **OpenCV** decodes and annotates worksite photos; **Flask** serves a custom browser dashboard on your own computer.

## Run the demo

1. Extract the entire ZIP. Keep the folder structure intact. On Windows, install Python 3.12 if you do not already have it, then double-click `Start-Windows.bat`. First launch needs internet for dependencies; the model and samples are included.
2. Open http://127.0.0.1:8501 if your browser does not open automatically. Select a sample or upload a JPEG, PNG or WebP photo, then click **Analyze photo**. Close the old Streamlit window first so port 8501 is free.
3. Green indicates **Helmet**; red indicates **No helmet**. **Detailed** is the default and checks the whole photo at different sizes, plus crops and a mirrored view. **Quick** uses one primary pass. Both modes check red alerts against an independent person detector. Confidence settings are optional. Download the marked image or a CSV of flagged boxes below the preview.

Manual setup on macOS/Linux (Python 3.11 or 3.12 recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Local Flask app, inference API and evidence exports |
| `templates/` and `static/` | Dashboard layout, styling and upload interaction |
| `detector.py` | Image decoding, model inference and OpenCV boxes |
| `prepare.py` | Dataset download, class remapping and split creation |
| `train.py` | Training, checkpoint selection and held-out evaluation |
| `models/best.pt` | Included trained checkpoint; only load trusted .pt weights |
| `models/yolov8n-person.pt` | Bundled COCO detector for checking red alerts against people |
| `models/closeup.pt` | Supplementary large-helmet checkpoint used only in Detailed mode |
| `results/metrics.json` | Original checkpoint's held-out metrics and training settings |
| `samples/` | Demo photos and attribution |
| `writeup.pdf` | Short capstone report for this revision |
| `VIVA.md` | Quick demo script and viva notes |

## Reproduce the baseline

```bash
python prepare.py --train-limit 280 --val-limit 65 --test-limit 110
python train.py --epochs 6 --imgsz 384 --batch 12 --device cpu
python -m unittest test_detector test_app -v
```

The data archive is about 620 MiB. To train on more examples, use a fresh data directory (for example `python prepare.py --out data/helmet_full`) and point `train.py --data data/helmet_full/dataset.yaml` at it. Run training in a separate project copy to preserve the bundled weights and metrics. Use a CUDA-enabled PyTorch installation for NVIDIA training; start with `--device 0 --batch 4` on a small GPU. If you plan to compare multiple runs, use development validation to make decisions and reserve the held-out set for final reporting, rather than selecting a model based on its test score.

## Evaluation and limits

See [Revision notes](REVISION.md) for results on the three example scenes and which checkpoint this ZIP uses. These are targeted checks, not general accuracy estimates.

Training starts from pretrained YOLOv8n weights; the best checkpoint is selected using a development validation split. The dataset's released validation images were held out from training and checkpoint selection, and a deterministic subset was used as the test set. Exact duplicates were removed by file hash before creating the development split. Near-duplicate or shared scene overlap was not audited. The test score is not a deployment safety guarantee.

The model predicts visible instances, not unique workers or identities. Occluded heads, poor lighting, unusual viewpoints, distant workers, and helmets not being worn can cause errors. No alert means no detection above the selected threshold, not that a worksite is safe. Do not use this as a replacement for human safety inspections.

## Sources and licenses

- [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe), November 2026 release, Ultralytics team, CC BY 4.0. Adaptations: class remap (0: helmet, 6: no_helmet), image resizing, and split changes. The full dataset is not redistributed in this project.
- [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8) and [Ultralytics licensing](https://www.ultralytics.com/license). This capstone uses Ultralytics and its pretrained weights; check applicable terms before redistributing or using it commercially.

## GitHub handoff

The source tree is ready to import. To publish under your own account, create an empty **private** GitHub repository and run these commands from the extracted folder. Replace the URL with your new repository URL.

```bash
git init -b main
git add .
git commit -m "Initial Hard Hat Check capstone"
git remote add origin https://github.com/YOUR-ACCOUNT/hard-hat-check.git
git push -u origin main
```
