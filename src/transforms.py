
import torch
import torch.nn as nn

from pathlib import Path 
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models
from torchvision.transforms import v2


# The standard average pixel intensity (mean brightness) across the ImageNet dataset is [0.485, 0.456, 0.406] for the Red, Green, and Blue channels on a normalized [0, 1] scale.
MEAN = [0.485, 0.456, 0.406]

# Is how much the values typically spread around that average, per channel.
STD = [0.229, 0.224, 0.225] 

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "sources" / "asl_alphabet_train"
DEFAULT_MODEL = ROOT / "models" / "asl_mobilenetv3.pt"


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps") #Metal Performance Shaders (MPS) is a framework that provides high-performance image processing and machine learning capabilities on Apple devices.
    if torch.cuda.is_available():
        return torch.device("cuda") #NVIDIA's parallel computing platform and application programming interface (API) model that allows developers to use GPUs for general-purpose processing.
    return torch.device("cpu") #CPU device

def resolve_data_dir(path):
    """Sources to asl_alphabet_train/asl_alphabet_train/<A..Z>; descend if needed."""
    path = Path(path)
    nested = path / path.name
    return nested if nested.is_dir() else path


# It means preparing images for checking or using the model, 
# as opposed to training it.
def evaluation_transform(img_size):
    return v2.Compose([
        v2.Resize((img_size, img_size)), 
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True), #immage to tensor number[0,1,2,3...]
        v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),# scale
    ])

def train_transform(img_size):
    # No horizontal flip: it turns a right hand into a left hand.
    return v2.Compose([
        v2.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        v2.RandomRotation(15),
        v2.ColorJitter(0.3, 0.3, 0.3),#adding small, controlled random variations to colour properties—such as hue, saturation, brightness, or contrast
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

#Parameter	Meaning
#data_dir	Folder with the class subfolders (A/, B/, ...).
#img_size	Every image is resized to this many pixels per side (224, or 128 to run faster).
#batch_size	How many images the model processes per step.
#workers	How many background processes load images in parallel. Use 0 if you hit multiprocessing errors.
#val_frac=0.1	The share of images held out for validation, here 10%.
#seed=42	Fixes the random shuffle so the split is identical every run.
#limit=0	If above 0, use only that many images (for quick tests). 0 means all.

def build_loaders(data_dir, img_size, batch_size, workers, val_frac=0.1, seed=42, limit=0):
    """Deterministic train/val split (same seed => same split in train_model.py and evaluate.py)."""
    data_dir = resolve_data_dir(data_dir)
    train_full = datasets.ImageFolder(data_dir, transform=train_transform(img_size))
    evaluation_full = datasets.ImageFolder(data_dir, transform=evaluation_transform(img_size))

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_full), generator=generator).tolist()
    if limit:
        perm = perm[:limit]
    n_val = int(len(perm) * val_frac)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    kw = dict(batch_size=batch_size, num_workers=workers, persistent_workers=workers > 0)
    train_loader = DataLoader(Subset(train_full, train_idx), shuffle=True, **kw)
    val_loader = DataLoader(Subset(evaluation_full, val_idx), shuffle=False, **kw)
    return train_loader, val_loader, train_full.classes


# CNN - MobileNetV3 network 
# num_classes is the number of output classes for the classification task. Kaggle dataset has 29 classes (A-Z, space, delete, nothing).
# pretrained=True starts from weights already trained on ImageNet.
def build_model(arch, num_classes, pretrained=True):
    if arch == "small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    elif arch == "large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
    else:
        raise ValueError(f"unknown arch {arch}")
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model

# Rebuilds the trained model from the .pt file that train_model.py saved. Predict, evaluate, preview and export all use it.
def load_trained_model(path, device):
    trained_model = torch.load(path, map_location=device)
    model = build_model(trained_model["arch"], len(trained_model["classes"]), pretrained=False)
    model.load_state_dict(trained_model["model"])
    return model.to(device).eval(), trained_model["classes"], trained_model["img_size"]