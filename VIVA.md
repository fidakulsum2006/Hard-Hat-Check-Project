# Two-minute demo and viva

1. **Problem:** A supervisor cannot continuously check every visible worker. This prototype flags areas in a photo for review.
2. **Demo:** Run the app. Select a sample, show the original and annotated images, point to the red and green boxes, then download the marked image.
3. **Pipeline:** Image → OpenCV decode → YOLOv8n prediction → bounding boxes and confidence → OpenCV overlay → local Flask dashboard.
4. **Evaluation:** Show `results/metrics.json`. Mention the held-out image count and measured mAP@0.5. Keep that separate from the three targeted examples in REVISION.md. This is a dataset-level score, not the probability that a given box is correct.
5. **Limits:** No detection does not mean everyone wore a helmet. Small, blurred or hidden heads may be missed. A human reviews all results.

**Why YOLOv8n?** It is small and detects multiple objects in one image. Pretraining gives it useful visual features before fine-tuning on two worksite classes.

**What is mAP@0.5?** Compute the precision-recall average precision for each class when a correctly classified prediction overlaps the target at IoU ≥ 0.5, then average the class AP values. It measures more than the share of correct classifications.

**Why separate validation and test sets?** Validation chooses the checkpoint; a held-out test set estimates performance after selection.

**What would you improve?** Collect more cameras and genuinely independent sites, measure no-helmet recall, then add short-video input before considering live alerts.
