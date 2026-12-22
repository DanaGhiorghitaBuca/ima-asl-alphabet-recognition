"""
Export the trained model for mobile. Normalisation is baked in, so the app
only feeds an RGB image scaled to 0..1

Run:  python src/output.py --format torchscript
      python src/output.py --format onnx
"""

import argparse
import torch
import torch.nn as nn

from transforms import DEFAULT_MODEL, MEAN, ROOT, load_trained_model

class Wrapped(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("--model", default=str(DEFAULT_MODEL))
    argument_parser.add_argument("--format", choices=["torchscript", "onnx"], default="onnx")
    args = argument_parser.parse_args()

    model, classes, size = load_trained_model(args.model, torch.device("cpu"))
    wrapped = Wrapped(model).eval()
    example = torch.rand(1, 3, size, size)
    out_dir = ROOT / "output"
    (out_dir / "labels.txt").write_text("\n".join(classes))

    if args.format == "torchscript":
        traced = torch.jit.trace(wrapped, example)
        traced.save(str(out_dir / "asl_mobilenetv3.torchscript.pt"))
    elif args.format == "onnx":
        # enable full graph optimizations. Combine operators (like Conv + BatchNorm + HardSwish) to speed up execution.
        torch.onnx.GraphOptimizationLevel.ORT_ENABLE_ALL
        torch.onnx.export(wrapped, example, str(out_dir / "asl_mobilenetv3.onnx"),
                          input_names=["image"], output_names=["logits"], opset_version=17)
    else:
        print(f"Unknown format {args.format}. Use torchscript or onnx.")    
    print("exported to output/")


if __name__ == "__main__":
    main()
