"""One prediction function for notebook 06 and Tab 1 of the app.

Works with all three approaches:
  "single"   -> one class + one box per image (custom CNN, MobileNetV2)
  "detector" -> every vehicle in the image (RetinaNet)
"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PALETTE = [(37, 125, 224), (244, 114, 48), (0, 184, 148), (242, 166, 0), (238, 127, 172), (0, 138, 23),
           (106, 76, 226), (236, 70, 71), (20, 160, 200), (150, 90, 40), (110, 110, 110)]  # RGB, one per class


def load_detector(path, kind):
    """Load a saved model ready for prediction."""
    import keras
    if kind == "detector":
        import coco_retinanet  # noqa: F401  (registers the detector classes with Keras)
    model = keras.models.load_model(path, compile=False)
    if kind == "detector":
        model.jit_compile = True       # compiles the box filtering too: 0.7 s per image instead of 2.9 s
    return model


def load_best_model(root=ROOT):
    """Return (model, info, class_names). info says which kind of model was chosen in Subtask 27."""
    info = json.loads((root / "outputs/best_model.json").read_text())
    model = load_detector(root / "models/best_model.keras", info["kind"])
    return model, info, json.loads((root / "outputs/class_names.json").read_text())


def read_image(source):
    """Path or raw bytes -> RGB uint8 array. Grayscale and transparent PNGs become 3-channel."""
    data = np.frombuffer(source, np.uint8) if isinstance(source, (bytes, bytearray)) else np.fromfile(source, np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError("This file could not be read as an image.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def raw_predictions(model, kind, size, image):
    """Boxes (pixels of the original image), class ids and scores, best first."""
    h, w = image.shape[:2]
    batch = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)[None].astype("float32")
    out = model.predict(batch, verbose=0)
    if kind == "single":
        probs, box = (out["class"], out["box"]) if isinstance(out, dict) else out
        ids = np.array([probs[0].argmax()])
        scores, boxes = probs[0][ids], box[0][None]
    else:
        n = int(out["num_detections"][0])
        ids, scores, boxes = out["labels"][0][:n], out["confidence"][0][:n], out["boxes"][0][:n] / size
    boxes = np.clip(np.asarray(boxes, dtype="float64"), 0, 1) * [w, h, w, h]
    order = np.argsort(-np.asarray(scores))
    return boxes[order], np.asarray(ids)[order].astype(int), np.asarray(scores)[order]


def draw_boxes(image, detections, class_names):
    canvas = image.copy()
    scale = max(0.45, min(image.shape[:2]) / 900)
    thick = max(1, round(scale * 2.5))
    for d in detections:
        color = PALETTE[class_names.index(d["class"]) % len(PALETTE)]
        x1, y1, x2, y2 = (int(round(d[k])) for k in ("xmin", "ymin", "xmax", "ymax"))
        text = d["class"] + (f" {d['confidence']:.0%}" if "confidence" in d else "")
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        top = max(y1, th + base + 2)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick)
        cv2.rectangle(canvas, (x1, top - th - base - 2), (x1 + tw + 2, top), color, -1)
        cv2.putText(canvas, text, (x1 + 1, top - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return canvas


def predict_image(source, model, info, class_names, threshold=0.5):
    """Path or bytes in -> (annotated RGB image, list of detections) out."""
    image = read_image(source)
    boxes, ids, scores = raw_predictions(model, info["kind"], info["input_size"], image)
    detections = [dict(zip(("xmin", "ymin", "xmax", "ymax"), map(float, b)), confidence=float(s))
                  | {"class": class_names[i]} for b, i, s in zip(boxes, ids, scores) if s >= threshold]
    return draw_boxes(image, detections, class_names), detections
