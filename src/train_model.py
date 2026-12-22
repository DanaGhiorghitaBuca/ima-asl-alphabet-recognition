""" Training script for ASL alphabet recognition 
    MobileNetV3 model

Run command :  python3 src/train_model.py  
"""


import argparse
import torch
from torch import nn
from transforms import DEFAULT_MODEL, DEFAULT_SOURCE, build_loaders, build_model, get_device


# measures how good the model currently is on images it isn’t training on. It returns the average loss and the accuracy over a loader, normally val_loader. It changes no weights.
@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += criterion(out, y).item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += x.size(0)
    return total_loss / n, correct / n

def make_optimizer(model, frozen, lr_head, lr_full):
    for p in model.features.parameters():
        p.requires_grad = not frozen
    if frozen:
        return torch.optim.AdamW(model.classifier.parameters(), lr=lr_head)
    return torch.optim.AdamW(model.parameters(), lr=lr_full)


def main():
    argumentParser = argparse.ArgumentParser()
    argumentParser.add_argument("--data", default=str(DEFAULT_SOURCE))
    argumentParser.add_argument("--arch", choices=["small", "large"], default="small")
    argumentParser.add_argument("--epochs", type=int, default=8)
    argumentParser.add_argument("--warmup", type=int, default=2, help="epochs with the backbone frozen")
    argumentParser.add_argument("--batch", type=int, default=64)
    argumentParser.add_argument("--img-size", type=int, default=224)
    argumentParser.add_argument("--workers", type=int, default=4)
    argumentParser.add_argument("--val-frac", type=float, default=0.1)
    argumentParser.add_argument("--lr-head", type=float, default=1e-3)
    argumentParser.add_argument("--lr-full", type=float, default=1e-4)
    argumentParser.add_argument("--sched", choices=["none", "cosine"], default="none",
                    help="none = constant lr (original behaviour); cosine = decay lr-full to ~0 after the warmup")
    argumentParser.add_argument("--seed", type=int, default=42)
    argumentParser.add_argument("--limit", type=int, default=0, help="use only N images (quick test)")
    argumentParser.add_argument("--out", default=str(DEFAULT_MODEL))
    args = argumentParser.parse_args()

    torch.manual_seed(args.seed)   # same starting weights for the new classifier head in every run
  
    device = get_device()
    print("device:", device)

    train_loader, val_loader, classes = build_loaders(
        args.data, args.img_size, args.batch, args.workers, args.val_frac, args.seed, args.limit)
    print(f"{len(classes)} classes: {classes}")
    print(f"train batches: {len(train_loader)}  val batches: {len(val_loader)}")

    # The model is MobileNetV3 with a 29-output head, moved to the device
    model = build_model(args.arch, len(classes)).to(device)

    # criterion is the loss function: how wrong the model’s scores are for the true letter
    # label_smoothing=0.05 softens the target a little, so the model isn’t pushed to be 100% sure
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_validation_accuracy, opt, sched = 0.0, None, None
    for epoch in range(args.epochs):
        if epoch == 0 or epoch == args.warmup:
            opt = make_optimizer(model, epoch < args.warmup, args.lr_head, args.lr_full)
            sched = None
            if args.sched == "cosine" and epoch >= args.warmup:
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=max(1, (args.epochs - args.warmup) * len(train_loader)),
                    eta_min=args.lr_full * 0.01)

        model.train()
        running, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            if sched:
                sched.step()
            running += loss.item() * x.size(0)
            seen += x.size(0)

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"epoch {epoch + 1}/{args.epochs}  lr {opt.param_groups[0]['lr']:.2e}  train_loss {running / seen:.4f}  "
              f"val_loss {val_loss:.4f}  val_acc {val_acc * 100:.2f}%")

        if val_acc > best_validation_accuracy:
            best_validation_accuracy = val_acc
            torch.save({"model": model.state_dict(), "classes": classes,
                        "arch": args.arch, "img_size": args.img_size}, args.out)
            print(f"  saved best model -> {args.out}")

    print(f"best best_validation_accuracy: {best_validation_accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()
  
        


    