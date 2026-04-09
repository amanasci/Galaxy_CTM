import sys
sys.path.insert(0, '/home/aman.kumar/aman/CTM/continuous-thought-machines')

import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF
import numpy as np
from astroNN.datasets import load_galaxy10

from models.ctm import ContinuousThoughtMachine
from utils.losses import image_classification_loss

torch.backends.cudnn.benchmark = True
torch.manual_seed(42)


# ------------------------------------------------------------
# 1. Load once (no leakage)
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

class Galaxy10Dataset(Dataset):
    def __init__(self, imgs, labels):
        self.data = imgs
        self.targets = labels
        self.angles = [0, 45, 90, 135]
        self.current_angle = 0

    def set_epoch(self, epoch):
        # change rotation every epoch
        self.current_angle = self.angles[epoch % len(self.angles)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.targets[idx]

        x = TF.rotate(x, self.current_angle)

        if (idx + self.current_angle) % 2 == 0:
            x = TF.hflip(x)

        return x, y


train_ds = Galaxy10Dataset(train_images, train_labels)
test_ds  = Galaxy10Dataset(test_images,  test_labels)


train_loader = DataLoader(
    train_ds,
    batch_size=64,
    shuffle=True,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True
)

test_loader = DataLoader(
    test_ds,
    batch_size=64,
    shuffle=False,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True
)


# ------------------------------------------------------------
# 3. Model
# ------------------------------------------------------------
def get_model():
    config = {
        "iterations": 8,  # CTM thought steps
        "d_model": 128,
        "d_input": 128,
        "heads": 4,
        "n_synch_out": 32,
        "n_synch_action": 32,
        "synapse_depth": 3,
        "memory_length": 15,
        "deep_nlms": True,
        "memory_hidden_dims": 32,
        "do_layernorm_nlm": False,
        "backbone_type": "resnet18-1",
        "positional_embedding_type": "none",
        "out_dims": 10,
        "dropout": 0.1,
        "prediction_reshaper": [-1]
    }
    return ContinuousThoughtMachine(**config)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = get_model().to(device)

# Lazy init (IMPORTANT: normal 4D input)
dummy = torch.randn(1,3,69,69).to(device)
model(dummy)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 80)
scaler = torch.cuda.amp.GradScaler()


# ------------------------------------------------------------
# 4. Accuracy helper
# ------------------------------------------------------------
def compute_acc(preds, certs, labels):
    most_certain_t = certs[:,1,:].argmax(dim=1)
    idx = most_certain_t.view(-1,1,1).expand(-1,10,1)
    selected_logits = preds.gather(2, idx).squeeze(2)
    p = selected_logits.argmax(dim=1)
    return (p == labels).sum().item(), labels.size(0)


# ------------------------------------------------------------
# 5. Training
# ------------------------------------------------------------
EPOCHS = 300

for epoch in range(EPOCHS):
    train_ds.set_epoch(epoch)
    test_ds.set_epoch(epoch)

    # ---- TRAIN ----
    model.train()
    total_correct, total = 0, 0

    for imgs, labels in train_loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            preds, certs, _ = model(imgs)
            loss, _ = image_classification_loss(
                preds, certs, labels, use_most_certain=True
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        c, t = compute_acc(preds, certs, labels)
        total_correct += c
        total += t

    train_acc = 100 * total_correct / total

    # ---- TEST ----
    model.eval()
    total_correct, total = 0, 0

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device,non_blocking=True)
            labels =  labels.to(device, non_blocking=True)

            preds, certs, _ = model(imgs)
            c, t = compute_acc(preds, certs, labels)
            total_correct += c
            total += t

    test_acc = 100 * total_correct / total
    scheduler.step()

    print(f"Epoch {epoch+1:03d} | Train {train_acc:.2f}% | Test {test_acc:.2f}%")

# ------------------------------------------------------------
# 6. Save
# ------------------------------------------------------------
torch.save(model.state_dict(), "ctm_gz10_equivariant.pt")
print("Model saved.")