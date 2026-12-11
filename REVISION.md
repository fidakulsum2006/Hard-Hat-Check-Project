# Hard Hat Check: dashboard and detection revision

## What changed

The app still runs on your computer at `http://127.0.0.1:8501`. The new dashboard replaces Streamlit with a Flask interface, drag-and-drop uploads, two scan modes, expandable photo evidence, an individual-detection list, and PNG/CSV exports. No upload is sent to an external service.

**Quick** uses one image pass. **Detailed** (default) uses several scales, a mirrored pass, and overlapping crops. It also uses a second YOLOv8n checkpoint only for confident large hard hats. That checkpoint was fine-tuned for one completed epoch on 680 training images, with 120 for development validation, from the same Construction-PPE source. The three screenshots were not added to the training set.

## Before and after on the supplied examples

| Case | Original single pass | Revised Detailed mode |
|---|---:|---:|
| Two close-up helmets | 0/2 | 2/2 |
| Crowd: four clearly visible helmets and one bare head | 3/5 | 5/5 |
| Brick worksite: three bare heads, including the worker facing away | 3/3 | 3/3 |

The tests use cropped photo panes from the screenshots, not the original full-resolution uploads. The comparison uses a 25% threshold and manual reference boxes; a prediction had to match the class and overlap the reference by at least 0.30 IoU. The partially shown helmet at the far right of the crowd photo was not scored. The replay of the original mode is separate from what appeared in the original screenshots. These results are targeted checks, not a general accuracy score. Unseen and occluded cases can still be missed.

The original checkpoint's held-out mAP@0.5 was 45.3% on 110 images. That number does not measure the revised multi-pass pipeline.

## Version 2.1: duplicate boxes and false alerts

Helmet boxes and boxes in the matching face position are reconciled instead of counted separately. Nested boxes from overlapping crops are merged. A red alert must align with the top of an independently detected person; a candidate clipped by the photo edge is not raised as a red alert. This is intentionally conservative: a blocked or cropped person can be missed. A photo with no red boxes is not a safety clearance.

The person check uses the bundled [Ultralytics YOLOv8n COCO detection model](https://docs.ultralytics.com/models/yolov8/) restricted to the person class. Inference remains on the user's computer. The person model is included, so it does not download on first scan.

On the two new cropped screenshot replays, Detailed mode at 25% retained the helmeted foreground worker and the bareheaded background worker but removed the equipment alert in the first photo. In the group photo it returned four helmet boxes and no bare-head alerts. It also retained the ten scored detections from the three earlier examples at the same setting. These five examples do not establish overall accuracy.
