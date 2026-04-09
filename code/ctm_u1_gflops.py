import sys
sys.path.insert(0, '/home/aman.kumar/aman/CTM/continuous-thought-machines')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import numpy as np
from astroNN.datasets import load_galaxy10

from models.ctm import ContinuousThoughtMachine
from utils.losses import image_classification_loss

# ✅ NEW: fvcore
from fvcore.nn import FlopCountAnalysis, parameter_count_table

torch.backends.cudnn.benchmark = True
torch.manual_seed(42)

# ------------------------------------------------------------
# FLOPs UTILS
# ------------------------------------------------------------
def compute_forward_gflops(model, device):
    model.eval()
    dummy = torch.randn(1, 3, 69, 69).to(device)

    with torch.no_grad():
        flops = FlopCountAnalysis(model, dummy)
        flops.unsupported_ops_warnings(False)

    return flops.total() / 1e9


def compute_train_test_gflops(iterations, device):
    model = get_model(iterations=iterations).to(device)
    model.eval()

    dummy = torch.randn(1, 3, 69, 69).to(device)
    model(dummy)  # warmup (important for CTM)

    forward_gflops = compute_forward_gflops(model, device)

    # Training FLOPs ≈ forward + backward + optimizer
    train_gflops = forward_gflops * 3.0

    return forward_gflops, train_gflops


# ------------------------------------------------------------
# 1. Load and Split
# ------------------------------------------------------------
print("Loading Galaxy10 once...")

images, labels = load_galaxy10()
images = torch.tensor(images).permute(0,3,1,2).float() / 255.0
labels = torch.tensor(labels).long()

perm = torch.randperm(len(images))
images = images[perm]
labels = labels[perm]

split = int(0.9 * len(images))
train_images, test_images = images[:split], images[split:]
train_labels, test_labels = labels[:split], labels[split:]


# ------------------------------------------------------------
# 2. Dataset
# ------------------------------------------------------------
class Galaxy10Dataset(Dataset):
    def __init__(self, imgs, labels, transform=None):
        self.data = imgs
        self.targets = labels
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.targets[idx]
        if self.transform:
            x = self.transform(x)
        return x, y


train_tf = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(180),
])

test_tf = T.Compose([])

train_ds = Galaxy10Dataset(train_images, train_labels, train_tf)
test_ds  = Galaxy10Dataset(test_images,  test_labels,  test_tf)


# ------------------------------------------------------------
# 3. DataLoaders
# ------------------------------------------------------------
train_loader = DataLoader(
    train_ds,
    batch_size=256,
    shuffle=True,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4
)

test_loader = DataLoader(
    test_ds,
    batch_size=256,
    shuffle=False,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4
)


# ------------------------------------------------------------
# 4. Model
# ------------------------------------------------------------
def get_model(iterations):
    config = {
        "iterations": iterations,
        "d_model": 128,
        "d_input": 128,
        "heads": 8,
        "n_synch_out": 32,
        "n_synch_action": 32,
        "synapse_depth": 2,
        "memory_length": 10,
        "deep_nlms": True,
        "memory_hidden_dims": 32,
        "do_layernorm_nlm": False,
        "backbone_type": "resnet18-2",
        "positional_embedding_type": "none",
        "out_dims": 10,
        "dropout": 0.1,
        "prediction_reshaper": [-1]
    }
    return ContinuousThoughtMachine(**config)


# ------------------------------------------------------------
# 5. Device
# ------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------
# 🔥 FLOPs REPORT (IMPORTANT)
# ------------------------------------------------------------
print("\n===== FLOPs REPORT =====")

for iters in [2, 5]:
    test_gflops, train_gflops = compute_train_test_gflops(iters, device)

    print(f"\nIterations: {iters}")
    print(f"Inference (test) GFLOPs: {test_gflops:.4f}")
    print(f"Training GFLOPs:        {train_gflops:.4f}")

print("\n========================\n")


# ------------------------------------------------------------
# 6. Training Setup
# ------------------------------------------------------------
model = get_model(iterations=2).to(device)

dummy = torch.randn(1,3,69,69).to(device)
model(dummy)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 60)

scaler = torch.cuda.amp.GradScaler()


# ------------------------------------------------------------
# 7. Training Loop
# ------------------------------------------------------------
def run_epoch(loader, train=True):
    model.train() if train else model.eval()

    total, correct, loss_sum = 0, 0, 0

    with torch.set_grad_enabled(train):
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.cuda.amp.autocast():
                preds, certs, _ = model(imgs)
                loss, _ = image_classification_loss(
                    preds, certs, labels, use_most_certain=True
                )

            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            loss_sum += loss.item()

            most_certain_t = certs[:,1,:].argmax(dim=1)
            idx_expanded = most_certain_t.view(-1,1,1).expand(-1,10,1)
            selected_logits = preds.gather(2, idx_expanded).squeeze(2)
            p = selected_logits.argmax(dim=1)

            correct += (p == labels).sum().item()
            total += labels.size(0)

    return loss_sum/len(loader), 100*correct/total


# ------------------------------------------------------------
# 8. Main Training
# ------------------------------------------------------------
EPOCHS = 100

for epoch in range(EPOCHS):
    if epoch == 5:
        train_ds.transform = train_tf

    if epoch == 20:
        print("Switching CTM iterations to 5")

        new_model = get_model(iterations=5).to(device)
        new_model.load_state_dict(model.state_dict(), strict=False)
        model = new_model

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS-epoch)
        scaler = torch.cuda.amp.GradScaler()

    train_loss, train_acc = run_epoch(train_loader, train=True)
    test_loss, test_acc = run_epoch(test_loader, train=False)

    scheduler.step()

    print(f"Epoch {epoch+1:02d} | "
          f"Train Loss {train_loss:.3f} Acc {train_acc:.2f}% | "
          f"Test Loss {test_loss:.3f} Acc {test_acc:.2f}%")


# ------------------------------------------------------------
# 9. Save
# ------------------------------------------------------------
torch.save({
    'model': model.state_dict()
}, "ctm_gz10_fast.pt")

print("Done. Model saved.")