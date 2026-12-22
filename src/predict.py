"""
Predict for one image or every image in a folder.
Run:  python3 src/predict.py path/to/photo.jpg
      python3 src/predict.py data/asl_alphabet_test
"""

import argparse
import torch

from PIL import Image
from pathlib import Path

from transforms import DEFAULT_MODEL, evaluation_transform, get_device, load_trained_model, resolve_data_dir

EXTENSION = {".jpg", ".jpeg", ".png"}

def main():
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument("path", help="image file or folder of images")
    argument_parser.add_argument("--model", default=str(DEFAULT_MODEL))
    argument_parser.add_argument("--top", type=int, default=3) # guesses the top 3 letters with the highest probabilities
    args = argument_parser.parse_args()

    device = get_device()
    model, classes, size = load_trained_model(args.model, device) # get trained model. he 29 class names and the image size it was trained with
    eval_tf = evaluation_transform(size)

    # Build a list of files to predict. If the path is a file, use it. If it's a folder, use all images in it.    
    p = Path(args.path)
    files = [p] if p.is_file() else sorted(
        f for f in resolve_data_dir(p).iterdir() if f.suffix.lower() in EXTENSION)

    # Predict each image.
    # Opens the image, forces 3 RGB channels, applies the transform 
    # and adds a batch dimension with unsqueeze(0) (from [3, H, W] to [1, 3, H, W]), since the model expects a batch. Then it moves it to the device.
    for f in files:
        # It opens the image, forces 3 RGB channels, applies the transform 
        # and adds a batch dimension with unsqueeze(0) (from [3, H, W] to [1, 3, H, W]), since the model expects a batch. Then it moves it to the device.
        x = eval_tf(Image.open(f).convert("RGB")).unsqueeze(0).to(device)
        # The model gives 29 raw scores. [0] takes the first (only) image 
        # and softmax turns the scores into probabilities that sum to 1.
        with torch.no_grad():
            probs = torch.softmax(model(x)[0], dim=0)
        # topk returns the highest probabilities(guesses) and their class numbers. The print shows the file name,
        # left-aligned in 20 characters, then the top letters with percentages, 
        # for example A_test.jpg A 97.3% S 1.9% E 0.4%.
        top = torch.topk(probs, args.top)
        print(f"{f.name:<20} " + "  ".join(
            f"{classes[i]} {v * 100:5.1f}%" for v, i in zip(top.values.tolist(), top.indices.tolist())))

if __name__ == "__main__":
    main()
    