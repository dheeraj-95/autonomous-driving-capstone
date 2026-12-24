"""Shared training code for notebooks 01 to 05, so all three approaches use the same split and the same rules."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

try:   # Intel CPUs with AMX train two to three times faster in bfloat16; other machines are not affected
    if "amx_bf16" in Path("/proc/cpuinfo").read_text():
        tf.config.optimizer.set_experimental_options({"auto_mixed_precision_onednn_bfloat16": True})
except OSError:
    pass

ROOT = Path(__file__).resolve().parent
SIZE, BATCH = 224, 32
BOX = ["xmin", "ymin", "xmax", "ymax"]


def load_project():
    """Split tables (one row per image), every valid box, and the class list, all saved by notebook 01."""
    splits = {s: pd.read_csv(ROOT / f"data/splits/{s}.csv") for s in ("train", "val", "test")}
    boxes = pd.read_csv(ROOT / "data/splits/all_boxes.csv")
    return splits, boxes, json.loads((ROOT / "outputs/class_names.json").read_text())


def class_weights(train, n_classes, cap=5.0):
    """Softened class weights: the square root of sklearn's balanced weights, capped.

    Full balancing gives a pedestrian image over 100 times the weight of an average one (there are only 3),
    which swamps training. The square root still favours rare classes without that.
    """
    from sklearn.utils.class_weight import compute_class_weight
    present = np.unique(train["class_id"])
    weights = np.ones(n_classes, dtype="float32")
    weights[present] = np.sqrt(compute_class_weight("balanced", classes=present, y=train["class_id"]))
    return np.minimum(weights, cap)


def make_dataset(table, n_classes, training=False, weights=None, size=SIZE, batch=BATCH):
    """tf.data pipeline: raw 0-255 pixels in, {"class": one-hot, "box": 0-1 box} out.

    Pixel scaling lives inside each model, so the app never needs extra preprocessing code.
    `weights` adds per-image class weights, because Keras's class_weight does not support two outputs.
    """
    def read(path, class_id, box):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, (size, size), method="area")
        return tf.cast(tf.round(image), tf.uint8), class_id, box       # uint8 keeps the cache four times smaller

    def augment(image, class_id, box):
        image = tf.cast(image, tf.float32)
        if training:
            if tf.random.uniform(()) < 0.5:
                image = tf.image.flip_left_right(image)
                box = tf.stack([1 - box[2], box[1], 1 - box[0], box[3]])   # mirror the box too
            image = tf.image.random_brightness(image, 25)
            image = tf.clip_by_value(tf.image.random_contrast(image, 0.8, 1.2), 0, 255)
        targets = {"class": tf.one_hot(class_id, n_classes), "box": box}
        if weights is None:
            return image, targets
        return image, targets, {"class": tf.gather(tf.constant(weights), class_id), "box": 1.0}

    paths = [str(ROOT / "data/images" / p) for p in table["path"]]
    ds = tf.data.Dataset.from_tensor_slices((paths, table["class_id"].values.astype("int32"),
                                             table[BOX].values.astype("float32")))
    ds = ds.map(read, tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(table), seed=42)
    return ds.map(augment, tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)


def callbacks(model_name, log_name, append=False, best_so_far=None, patience=5):
    from keras import callbacks as cb
    return [cb.EarlyStopping("val_loss", patience=patience, restore_best_weights=True),
            cb.ReduceLROnPlateau("val_loss", factor=0.3, patience=2),
            cb.ModelCheckpoint(ROOT / "models" / model_name, "val_loss", save_best_only=True,
                               initial_value_threshold=best_so_far),
            cb.CSVLogger(ROOT / "outputs" / log_name, append=append)]


def plot_history(history, metrics, title, file_name, stage_break=None):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 3.6))
    for ax, m in zip(np.atleast_1d(axes), metrics):
        epochs = range(1, len(history[m]) + 1)
        ax.plot(epochs, history[m], label="training")
        ax.plot(epochs, history[f"val_{m}"], label="validation")
        if stage_break:
            ax.axvline(stage_break + 0.5, color="grey", ls="--", lw=1)
        ax.set(title=m, xlabel="epoch"); ax.legend()
    fig.suptitle(title); fig.tight_layout()
    fig.savefig(ROOT / "outputs/figures" / file_name, dpi=130)
    plt.show()


def log_run(approach, history, start, model):
    """Add or replace this approach's row in outputs/training_summary.csv (Subtask 22)."""
    path = ROOT / "outputs/training_summary.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["approach"])
    row = {"approach": approach, "epochs": len(history["loss"]), "best_val_loss": round(min(history["val_loss"]), 4),
           "minutes": round((time.time() - start) / 60, 1), "parameters": model.count_params()}
    rows = old[old["approach"] != approach].to_dict("records") + [row]
    table = pd.DataFrame(rows).sort_values("approach")
    table.to_csv(path, index=False)
    return table


def iou(a, b):
    """Overlap of matching rows of two box arrays, 0 to 1."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    wh = np.clip(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0, None)
    inter = wh[:, 0] * wh[:, 1]
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def save_for_deployment(model, path):
    """Save without optimizer state and with 16-bit kernels. Returns the size in MB.

    Biases and normalisation values stay 32-bit: they are a tiny share of the file, and rounding them changes predictions.
    """
    import io
    import zipfile

    import h5py
    full = Path(path).with_name("_full.keras")
    model.save(full)
    with zipfile.ZipFile(full) as src, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as dst:
        for name in src.namelist():
            data = src.read(name)
            if name.endswith(".weights.h5"):
                buffer = io.BytesIO()
                with h5py.File(io.BytesIO(data)) as old, h5py.File(buffer, "w") as new:
                    def copy(key, item):
                        if isinstance(item, h5py.Dataset):
                            if not key.startswith("optimizer"):
                                half = item.dtype == np.float32 and item.ndim > 1
                                new.create_dataset(key, data=item[()].astype("float16") if half else item[()])
                                new[key].attrs.update(item.attrs)
                        else:
                            new.require_group(key).attrs.update(item.attrs)
                    old.visititems(copy)
                data = buffer.getvalue()
            dst.writestr(name, data)
    full.unlink()
    return Path(path).stat().st_size / 1e6
