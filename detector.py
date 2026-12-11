"""Decode an image and render two-class YOLO detections with OpenCV."""
from dataclasses import dataclass
from math import ceil
import cv2
import numpy as np

@dataclass(frozen=True)
class Detection:
    kind: int
    confidence: float
    xyxy: tuple[int, int, int, int]

STYLES = {0: ("Helmet", (66, 155, 31)), 1: ("No helmet", (45, 54, 217))}

def decode(blob: bytes) -> np.ndarray:
    if not blob or len(blob) > 15 * 1024 * 1024:
        raise ValueError("Use a JPEG, PNG or WebP image under 15 MB.")
    try:
        image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        raise ValueError("That file could not be decoded as an image.")
    height, width = image.shape[:2]
    if max(height, width) > 1600:
        r = 1600 / max(height, width)
        image = cv2.resize(image, (max(1, round(width*r)), max(1, round(height*r))),
                           interpolation=cv2.INTER_AREA)
    return image

def _read_predictions(result, width, mirrored=False, dx=0, dy=0):
    if result.boxes is None:
        return []
    items = []
    for kind, score, bounds in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                                    result.boxes.xyxy.tolist()):
        if int(kind) not in STYLES:
            continue
        a,b,c,d = (round(v) for v in bounds)
        if mirrored:
            a,c = width-c,width-a
        items.append(Detection(int(kind), float(score), (a+dx,b+dy,c+dx,d+dy)))
    return items

def _iou(a, b):
    x1, y1, x2, y2 = a
    X1, Y1, X2, Y2 = b
    overlap = max(0, min(x2,X2)-max(x1,X1)) * max(0, min(y2,Y2)-max(y1,Y1))
    return overlap / max(1, (x2-x1)*(y2-y1) + (X2-X1)*(Y2-Y1) - overlap)

def _contained_overlap(a, b):
    left, top, right, bottom = a
    x, y, X, Y = b
    area = max(0, min(right, X)-max(left, x)) * max(0, min(bottom, Y)-max(top, y))
    return area / max(1, min((right-left)*(bottom-top), (X-x)*(Y-y)))

def _dedupe(items):
    kept = []
    for d in sorted(items, key=lambda it: it.confidence, reverse=True):
        if not any(k.kind == d.kind and (
                _iou(k.xyxy, d.xyxy) >= .42 or _contained_overlap(k.xyxy, d.xyxy) >= .74) for k in kept):
            kept.append(d)
    return kept

def _hat_over_head(hat, head):
    x, y, X, Y = hat.xyxy
    a, b, A, B = head.xyxy
    w, h, fw, fh = X-x, Y-y, A-a, B-b
    centered = abs((a+A-x-X)/2) <= w*.48
    if not centered:
        return False
    on_same_head = .24*w <= fw <= 1.45*w and y-.15*h <= b <= Y+.40*fh
    faces_downward = (b+B)/2 <= Y+.75*fh and (b+B)/2 >= y+.18*h
    return on_same_head and faces_downward

def _person_match(head, people):
    a, b, A, B = head.xyxy
    w, h = A-a, B-b
    cx = (A+a)/2
    candidates = []
    for n, person in enumerate(people):
        x, y, X, Y = person.xyxy
        span, tall = X-x, Y-y
        if w <= 0 or h <= 0 or span <= 0 or tall < 1.38*h:
            continue
        if not x-.08*w <= cx <= X+.08*w or not .12*span <= w <= 1.22*span:
            continue
        # A plausible head starts close to the top of the person, not lower
        # down on their body, on nearby equipment or on a cropped shoulder.
        if not -.55*h <= b-y <= min(.60*h, .27*tall):
            continue
        if min(A,X)-max(a,x) < .52*w:
            continue
        cost = abs(b-y)/h + .30*abs(cx-(x+X)/2)/span - .20*person.confidence
        candidates.append((cost, n))
    return min(candidates)[1] if candidates else None

def _verified_findings(items, image, person_model):
    items = _dedupe(items)
    raw_heads = [d for d in items if d.kind == 1]
    hats = [d for d in items if d.kind == 0 and not (
        d.confidence < .42 and any(
            a.confidence >= max(.68, d.confidence+.30) and _contained_overlap(a.xyxy, d.xyxy) >= .80
            for a in raw_heads))]
    height, width = image.shape[:2]
    heads = []
    for d in items:
        if d.kind != 1:
            continue
        x,y,X,Y = d.xyxy
        if min(x,y,width-X,height-Y) < 2:
            continue
        if any(h.confidence >= .42 and _hat_over_head(h, d) for h in hats):
            continue
        heads.append(d)
    if not heads or person_model is None:
        return sorted(hats + heads, key=lambda it: it.confidence, reverse=True)
    # Verify each bare-head alert using independent, full-frame person boxes.
    # The extra mirrored view is only needed if a proposal was not matched.
    def persons(src, size, mirrored=False):
        res = person_model.predict(src, imgsz=size, conf=.30, classes=[0], iou=.5, verbose=False)[0]
        return _read_predictions(res, width, mirrored)
    primary = persons(image, 640)
    if any(_person_match(d, primary) is None for d in heads):
        alternatives = persons(cv2.flip(image, 1), 448, True)
        # A small occluded worker may sit inside a foreground worker's larger
        # box, so containment alone must not merge these person hypotheses.
        primary += [a for a in alternatives if not any(_iou(a.xyxy, b.xyxy) >= .60 for b in primary)]
    approved = []
    seen = set()
    for head in heads:
        person = _person_match(head, primary)
        if person is not None and person not in seen:
            approved.append(head)
            seen.add(person)
    return sorted(hats + approved, key=lambda it: it.confidence, reverse=True)

def predict(model, image: np.ndarray, confidence: float, size: int = 416, *, detailed=False,
            closeup_model=None, person_model=None) -> list[Detection]:
    height, width = image.shape[:2]
    def infer(src, imgsz=size):
        return model.predict(src, imgsz=imgsz, conf=confidence, iou=.50, verbose=False)[0]
    items = _read_predictions(infer(image), width)
    if not detailed:
        return _verified_findings(items, image, person_model)
    if closeup_model is not None:
        # Supplement only high-confidence large hard hats; keep the main model
        # responsible for bare heads and small objects.
        result = closeup_model.predict(image, imgsz=160, conf=max(.55, confidence), iou=.5, verbose=False)[0]
        for d in _read_predictions(result, width):
            left, top, right, bottom = d.xyxy
            if d.kind == 0 and (right-left)*(bottom-top) >= width*height*.055:
                items.append(d)
    # A lower effective resolution can recover unusually large, near-camera hats.
    for d in _read_predictions(infer(image, 160), width):
        left, top, right, bottom = d.xyxy
        if d.kind == 0 and d.confidence >= max(.55, confidence) and (right-left)*(bottom-top) >= width*height*.07:
            items.append(d)
    pad_x, pad_y = max(1,width//4), max(1,height//4)
    padded = cv2.copyMakeBorder(image, pad_y,pad_y,pad_x,pad_x,cv2.BORDER_CONSTANT,
                                value=(114,114,114))
    for d in _read_predictions(infer(padded, 256), padded.shape[1], dx=-pad_x,dy=-pad_y):
        left,top,right,bottom = d.xyxy
        if 0 <= (left+right)/2 < width and 0 <= (top+bottom)/2 < height and d.confidence >= max(.30, confidence):
            items.append(Detection(d.kind,d.confidence,(max(0,left),max(0,top),min(width,right),min(height,bottom))))
    # Whole-frame plus mirrored passes help when pose or viewing direction is unusual.
    large = max(size, 640)
    items.extend(_read_predictions(infer(image, large), width))
    items.extend(_read_predictions(infer(cv2.flip(image, 1), large), width, mirrored=True))
    # Overlapping crops preserve small heads in crowded scenes.
    tile_w = min(width, max(96, ceil(width * .64)))
    tile_h = min(height, max(96, ceil(height * .64)))
    for y in sorted({0,height-tile_h}):
        for x in sorted({0,width-tile_w}):
            tile = image[y:y+tile_h,x:x+tile_w]
            if tile_w == width and tile_h == height:
                continue
            for det in _read_predictions(infer(tile, max(size, 512)), tile_w, dx=x, dy=y):
                left, top, right, bottom = det.xyxy
                if (x and left < x+5) or (y and top < y+5):
                    continue
                if (x+tile_w < width and right > x+tile_w-5) or (y+tile_h < height and bottom > y+tile_h-5):
                    continue
                items.append(det)
    return _verified_findings(items, image, person_model)

def annotate(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    for det in detections:
        name, color = STYLES[det.kind]
        a, b, c, d = det.xyxy
        x1, x2 = [min(w-1, max(0, x)) for x in (a, c)]
        y1, y2 = [min(h-1, max(0, y)) for y in (b, d)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {det.confidence:.0%}"
        scale = max(.4, min(.7, w/1100))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        tx, ty = min(x1, max(0, w-tw-7)), max(th+7, y1)
        cv2.rectangle(out, (tx, ty-th-7), (min(w-1, tx+tw+7), ty), color, -1)
        cv2.putText(out, label, (tx+3, ty-4), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out
