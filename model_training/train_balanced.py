"""
Train MobileNetV2 with a proper 70% train / 15% validation / 15% test split,
then make graphs and a report that compare training, validation and test accuracy.

Run inside D:\\projects\\leaf_training with the training venv active:
    pip install matplotlib
    python train_split.py

Everything is written to the "results" folder.
How the three sets are used:
  - train (70%): the model learns from these images
  - validation (15%): used while training to watch progress and pick the best epoch
  - test (15%): used ONCE at the end, never seen during training or epoch selection
"""
import json
import os
import random
import time

import numpy as np

DATA = "dataset_224"
OUT = "results_balanced"
IMG = 224
BATCH = 16
SEED = 42
EPOCHS_HEAD = 5
EPOCHS_FINE = 5
FINE_TUNE_LAYERS = 30
IMAGE_EXT = (".jpg", ".jpeg", ".png")


# ----------------------------------------------------------------------------
# Split: stratified (every class is split 70/15/15 on its own)
# ----------------------------------------------------------------------------
def make_split(data_dir, seed):
    rng = random.Random(seed)
    classes = sorted(d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)))
    split = {"train": [], "val": [], "test": []}
    for ci, name in enumerate(classes):
        folder = os.path.join(data_dir, name)
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT))
        rng.shuffle(files)
        n = len(files)
        n_train = int(round(n * 0.70))
        n_val = int(round(n * 0.15))
        parts = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }
        for key, names in parts.items():
            split[key] += [(os.path.join(folder, f), ci) for f in names]
    return classes, split


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_scores(cm):
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1, support


def crop_of(class_name):
    return class_name.split("_")[0]


def crop_level(y_true, y_pred, classes):
    crops_true = np.array([crop_of(classes[i]) for i in y_true])
    crops_pred = np.array([crop_of(classes[i]) for i in y_pred])
    same = crops_true == crops_pred
    crop_acc = float(same.mean())
    within = float((y_true[same] == y_pred[same]).mean()) if same.any() else 0.0
    return crop_acc, within


def evaluate_set(probs, y_true, classes):
    y_pred = probs.argmax(axis=1)
    acc = float((y_pred == y_true).mean())
    loss = float(-np.log(probs[np.arange(len(y_true)), y_true] + 1e-12).mean())
    cm = confusion(y_true, y_pred, len(classes))
    precision, recall, f1, support = per_class_scores(cm)
    crop_acc, within = crop_level(y_true, y_pred, classes)
    return {
        "images": int(len(y_true)),
        "accuracy": acc,
        "loss": loss,
        "macro_f1": float(f1.mean()),
        "crop_accuracy": crop_acc,
        "within_crop_accuracy": within,
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.tolist(),
        "confusion": cm.tolist(),
    }


# ----------------------------------------------------------------------------
# Graphs
# ----------------------------------------------------------------------------
def make_plots(history, results, classes, out_dir, head_epochs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = list(range(1, len(history["accuracy"]) + 1))

    # 1) Accuracy per epoch
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [a * 100 for a in history["accuracy"]], marker="o", label="Train (with augmentation)")
    plt.plot(epochs, [a * 100 for a in history["val_accuracy"]], marker="o", label="Validation")
    plt.axvline(head_epochs + 0.5, color="gray", linestyle="--", label="Fine-tuning starts")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training vs validation accuracy")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "1_accuracy_curve.png"), dpi=150)
    plt.close()

    # 2) Loss per epoch
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["loss"], marker="o", label="Train (with augmentation)")
    plt.plot(epochs, history["val_loss"], marker="o", label="Validation")
    plt.axvline(head_epochs + 0.5, color="gray", linestyle="--", label="Fine-tuning starts")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs validation loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "2_loss_curve.png"), dpi=150)
    plt.close()

    # 3) Final accuracy: train vs validation vs test
    names = ["Train", "Validation", "Test"]
    values = [results["train"]["accuracy"] * 100, results["val"]["accuracy"] * 100, results["test"]["accuracy"] * 100]
    plt.figure(figsize=(6, 5))
    bars = plt.bar(names, values, color=["#2D6A4F", "#52B788", "#B7E4C7"], edgecolor="#1B4332")
    for bar, v in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, v + 0.3, "%.2f%%" % v, ha="center", fontweight="bold")
    plt.ylim(max(0, min(values) - 10), 101)
    plt.ylabel("Accuracy (%)")
    plt.title("Final accuracy (no augmentation)")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "3_final_accuracy.png"), dpi=150)
    plt.close()

    # 4) Per-class test accuracy (recall)
    recall = np.array(results["test"]["recall"]) * 100
    support = results["test"]["support"]
    order = np.argsort(recall)
    plt.figure(figsize=(9, 8))
    plt.barh([classes[i] + " (%d)" % support[i] for i in order], recall[order], color="#52B788")
    for pos, i in enumerate(order):
        plt.text(recall[i] + 0.3, pos, "%.1f" % recall[i], va="center", fontsize=8)
    plt.xlim(0, 105)
    plt.xlabel("Test accuracy per class (%)  [number of test images]")
    plt.title("Per-class accuracy on the test set")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "4_per_class_test_accuracy.png"), dpi=150)
    plt.close()

    # 5) Confusion matrix on the test set (row-normalised)
    cm = np.array(results["test"]["confusion"], dtype=float)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    plt.figure(figsize=(12, 10))
    plt.imshow(cm_norm, cmap="Greens", vmin=0, vmax=1)
    plt.colorbar(label="Share of true class")
    plt.xticks(range(len(classes)), classes, rotation=90, fontsize=7)
    plt.yticks(range(len(classes)), classes, fontsize=7)
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.title("Confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "5_confusion_matrix.png"), dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# Text report
# ----------------------------------------------------------------------------
def write_report(path, classes, split, results, best_epoch, minutes):
    tr, va, te = results["train"], results["val"], results["test"]
    total = tr["images"] + va["images"] + te["images"]
    lines = []
    lines.append("DATA SPLIT (stratified, seed %d)" % SEED)
    lines.append("  train      : %d images (%.1f%%)" % (tr["images"], 100.0 * tr["images"] / total))
    lines.append("  validation : %d images (%.1f%%)" % (va["images"], 100.0 * va["images"] / total))
    lines.append("  test       : %d images (%.1f%%)" % (te["images"], 100.0 * te["images"] / total))
    lines.append("  classes    : %d" % len(classes))
    lines.append("")
    lines.append("Best epoch (chosen by validation accuracy): %d" % best_epoch)
    lines.append("Training time: %.1f minutes" % minutes)
    lines.append("")
    lines.append("ACCURACY (no augmentation, final model)")
    lines.append("  Train      : %.2f%%   loss %.4f" % (tr["accuracy"] * 100, tr["loss"]))
    lines.append("  Validation : %.2f%%   loss %.4f" % (va["accuracy"] * 100, va["loss"]))
    lines.append("  Test       : %.2f%%   loss %.4f" % (te["accuracy"] * 100, te["loss"]))
    lines.append("")
    lines.append("GAPS (percentage points)")
    lines.append("  Train - Validation : %+.2f" % ((tr["accuracy"] - va["accuracy"]) * 100))
    lines.append("  Validation - Test  : %+.2f" % ((va["accuracy"] - te["accuracy"]) * 100))
    lines.append("  Train - Test       : %+.2f" % ((tr["accuracy"] - te["accuracy"]) * 100))
    lines.append("")
    lines.append("TEST SET DETAILS")
    lines.append("  Macro F1                      : %.3f" % te["macro_f1"])
    lines.append("  Right crop picked             : %.2f%%" % (te["crop_accuracy"] * 100))
    lines.append("  Right disease (given right crop): %.2f%%" % (te["within_crop_accuracy"] * 100))
    lines.append("")
    lines.append("PER-CLASS TEST RESULTS")
    lines.append("%-30s %7s %10s %8s %6s" % ("class", "images", "precision", "recall", "F1"))
    for i, name in enumerate(classes):
        lines.append("%-30s %7d %10.3f %8.3f %6.3f" % (
            name, int(te["support"][i]), te["precision"][i], te["recall"][i], te["f1"][i]))
    lines.append("")
    lines.append("MOST COMMON TEST MISTAKES (true -> predicted)")
    cm = np.array(te["confusion"])
    pairs = []
    for t in range(len(classes)):
        for p in range(len(classes)):
            if t != p and cm[t, p] > 0:
                pairs.append((cm[t, p], classes[t], classes[p]))
    pairs.sort(reverse=True)
    for n, t, p in pairs[:10]:
        lines.append("  %s -> %s : %d" % (t, p, n))
    text = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    started = time.time()
    os.makedirs(OUT, exist_ok=True)
    keras.utils.set_random_seed(SEED)

    classes, split = make_split(DATA, SEED)
    print("Classes (%d): %s" % (len(classes), classes))
    for key in ("train", "val", "test"):
        print("%-5s : %d images" % (key, len(split[key])))

    with open(os.path.join(OUT, "split.csv"), "w", encoding="utf-8") as f:
        f.write("set,path,label\n")
        for key in ("train", "val", "test"):
            for path, label in split[key]:
                f.write("%s,%s,%s\n" % (key, path, classes[label]))

    def load(path, label):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        img = tf.image.resize(img, (IMG, IMG))
        return img, label

    def make_ds(items, training):
        paths = [p for p, _ in items]
        labels = [l for _, l in items]
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if training:
            ds = ds.shuffle(len(items), seed=SEED, reshuffle_each_iteration=True)
        return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(2)

    train_ds = make_ds(split["train"], True)
    val_ds = make_ds(split["val"], False)

    aug = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])
    rescale = layers.Rescaling(1 / 127.5, offset=-1)  # MobileNetV2 expects -1..1

    base = keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
    base.trainable = False

    gap = layers.GlobalAveragePooling2D()
    drop = layers.Dropout(0.3)
    dense = layers.Dense(len(classes), activation="softmax")

    inp = keras.Input((IMG, IMG, 3))
    x = aug(inp)
    x = rescale(x)
    x = base(x, training=False)
    x = drop(gap(x))
    model = keras.Model(inp, dense(x))

    # Same weights, but without augmentation/dropout: used for the final fair evaluation
    inp2 = keras.Input((IMG, IMG, 3))
    y = rescale(inp2)
    y = base(y, training=False)
    export = keras.Model(inp2, dense(gap(y)))

    class KeepBest(keras.callbacks.Callback):
        """Remembers the weights of the epoch with the best validation accuracy."""
        def __init__(self):
            super().__init__()
            self.best = -1.0
            self.weights = None
            self.best_epoch = 0
            self.count = 0

        def on_epoch_end(self, epoch, logs=None):
            self.count += 1
            value = (logs or {}).get("val_accuracy", 0.0)
            if value > self.best:
                self.best = value
                self.best_epoch = self.count
                self.weights = self.model.get_weights()

    keep = KeepBest()

    # Class balancing: classes with fewer training images get a larger weight
    counts = np.bincount([l for _, l in split["train"]], minlength=len(classes))
    class_weight = {i: len(split["train"]) / (len(classes) * int(c)) for i, c in enumerate(counts)}

    print("\n=== Phase 1: training the new top layer (base frozen) ===")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, callbacks=[keep], class_weight=class_weight)

    print("\n=== Phase 2: fine-tuning the last %d layers ===" % FINE_TUNE_LAYERS)
    base.trainable = True
    for layer in base.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-5),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE, callbacks=[keep], class_weight=class_weight)

    history = {k: [float(v) for v in h1.history[k] + h2.history[k]] for k in h1.history}
    with open(os.path.join(OUT, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print("\nBest epoch by validation accuracy: %d (%.2f%%)" % (keep.best_epoch, keep.best * 100))
    model.set_weights(keep.weights)

    print("\n=== Final evaluation (no augmentation) ===")
    results = {}
    for key in ("train", "val", "test"):
        items = split[key]
        y_true = np.array([l for _, l in items])
        probs = export.predict(make_ds(items, False), verbose=0)
        results[key] = evaluate_set(probs, y_true, classes)
        print("%-5s accuracy: %.2f%%" % (key, results[key]["accuracy"] * 100))

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"classes": classes, "best_epoch": keep.best_epoch, "results": results}, f)

    make_plots(history, results, classes, OUT, EPOCHS_HEAD)
    export.save(os.path.join(OUT, "leaf_export_split.keras"))
    text = write_report(os.path.join(OUT, "results.txt"), classes, split, results,
                        keep.best_epoch, (time.time() - started) / 60.0)

    print("\n" + text)
    print("\nDone. Open the 'results_balanced' folder: 5 graphs (.png) and results.txt")


if __name__ == "__main__":
    main()