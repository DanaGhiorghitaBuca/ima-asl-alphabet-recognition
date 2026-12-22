"""Quantize the trained model (FP16 and INT8) with ONNX Runtime and measure accuracy, size and speed

Run:    python3 src/quantization.py         (same --limit/--seed/--val-frac as training_model.py)

  fp32  exported model, the reference. Default for ONNX export.
  fp16  weights stored as 16-bit floats (half the size; on a CPU it is usually NOT faster)
  int8  weights AND activations in 8 bits, calibrated on training images (static QDQ quantisation)

"""

import argparse
import csv
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

from transforms import DEFAULT_SOURCE, DEFAULT_MODEL, MEAN, STD, ROOT , build_loaders, load_trained_model
from output import Wrapped

QDIR = ROOT / "models" / "quantization"



def export_fp32(model, size, path):
    wrapped = Wrapped(model).eval()
    example = torch.rand(1, 3, size, size)
    kw = dict(input_names=["image"], output_names=["logits"], opset_version=17,
              dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    try:                                 
        torch.onnx.export(wrapped, example, str(path), dynamo=False, **kw)
    except TypeError:                     
        torch.onnx.export(wrapped, example, str(path), **kw)
    onnx.save(onnx.load(str(path)), str(path), save_as_external_data=False)


def to_plain_images(loader, n):
    """Batches from a loader back to plain 0..1 images (undo Normalize), as float32 numpy."""
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    xs, ys, got = [], [], 0
    for x, y in loader:
        xs.append((x * std + mean).clamp(0, 1).numpy().astype(np.float32))
        ys.append(y.numpy())
        got += len(y)
        if n and got >= n:
            break
    x, y = np.concatenate(xs), np.concatenate(ys)
    return (x[:n], y[:n]) if n else (x, y)


class Reader(CalibrationDataReader):
    def __init__(self, images, input_name):
        self.items = iter([{input_name: images[i:i + 1]} for i in range(len(images))])

    def get_next(self):
        return next(self.items, None)


def make_fp16(src, dst):
    from onnxconverter_common import float16
    onnx.save(float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True), str(dst))


def make_int8(src, dst, calib_images):
    pre = src
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        pre = src.with_name(src.stem + "_pre.onnx")
        quant_pre_process(str(src), str(pre))
    except Exception as e:
        print("  (pre-processing skipped:", e, ")")
        pre = src
    name = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).get_inputs()[0].name
    quantize_static(str(pre), str(dst), Reader(calib_images, name),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8, per_channel=True)



def run_predictions(sess, x, batch=64):
    name = sess.get_inputs()[0].name
    out = [sess.run(None, {name: x[i:i + batch]})[0].argmax(1) for i in range(0, len(x), batch)]
    return np.concatenate(out)


def latency_ms(sess, x, runs, warmup=10):
    name = sess.get_inputs()[0].name
    one = {name: x[:1]}
    for _ in range(warmup):
        sess.run(None, one)
    t = []
    for _ in range(runs):
        s = time.perf_counter()
        sess.run(None, one)
        t.append((time.perf_counter() - s) * 1000)
    return float(np.median(t)), float(np.percentile(t, 95))



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_SOURCE))
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--n", type=int, default=0, help="validation images to score (0 = all)")
    ap.add_argument("--calib", type=int, default=200, help="training images used to calibrate INT8")
    ap.add_argument("--runs", type=int, default=200, help="timing runs per variant (batch size 1)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
 
    QDIR.mkdir(parents=True, exist_ok=True)
    model, classes, size = load_trained_model(args.model, torch.device("cpu"))
    train_loader, val_loader, _ = build_loaders(args.data, size, 64, args.workers,
                                                args.val_frac, args.seed, args.limit)
    x_val, y_val = to_plain_images(val_loader, args.n)
    x_cal, _ = to_plain_images(train_loader, args.calib)      # calibrate on TRAINING images
    print(f"{len(y_val)} validation images, {len(x_cal)} calibration images, "
          f"onnxruntime {ort.__version__} on {ort.get_device()}")
 
    paths = {"fp32": QDIR / "asl_fp32.onnx", "fp16": QDIR / "asl_fp16.onnx", "int8": QDIR / "asl_int8.onnx"}
    export_fp32(model, size, paths["fp32"])
    for name, fn in [("fp16", lambda: make_fp16(paths["fp32"], paths["fp16"])),
                     ("int8", lambda: make_int8(paths["fp32"], paths["int8"], x_cal))]:
        try:
            fn()
        except Exception as e:
            print(f"{name} skipped: {e}")
            paths.pop(name)
 
    rows, ref = [], None
    for name, p in paths.items():
        try:
            sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            pred = run_predictions(sess, x_val)
            med, p95 = latency_ms(sess, x_val, args.runs)
        except Exception as e:
            print(f"{name} could not run: {e}")
            continue
        ref = pred if ref is None else ref
        base = rows[0]["median_ms"] if rows else med
        rows.append({
            "variant": name,
            "accuracy_%": round((pred == y_val).mean() * 100, 2),
            "same_as_fp32_%": round((pred == ref).mean() * 100, 2),
            "size_MB": round(p.stat().st_size / 1e6, 2),
            "median_ms": round(med, 2),
            "p95_ms": round(p95, 2),
            "speedup": round(base / med, 2),
        })
 
    cols = list(rows[0])
    print("\n" + "  ".join(f"{c:>16}" for c in cols))
    for r in rows:
        print("  ".join(f"{str(r[c]):>16}" for c in cols))
 
    out = ROOT / "reports"
    with open(out / "quantization_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
 
    names = [r["variant"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, key, title in zip(axes, ["accuracy_%", "size_MB", "median_ms"],
                              ["Accuracy (%)", "Model size (MB)", "Latency, 1 image (ms, lower is better)"]):
        vals = [r[key] for r in rows]
        bars = ax.bar(names, vals, color=["#8a8a8a"] + ["#2a7de1"] * (len(names) - 1))
        ax.bar_label(bars, fmt="%.2f", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        if key == "accuracy_%":
            lo = min(vals)
            ax.set_ylim(max(0, lo - 5), 100.5)
    fig.tight_layout()
    fig.savefig(out / "quantization_comparison.png", dpi=130)
    print("\nsaved reports/quantization_comparison.csv and reports/quantization_comparison.png")
 
 
if __name__ == "__main__":
    main()
 

