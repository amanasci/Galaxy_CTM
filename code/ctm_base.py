import sys
sys.path.insert(0, '/home/aman.kumar/aman/CTM/continuous-thought-machines')

print("'/home/aman.kumar/aman/CTM/continuous-thought-machines' added to sys.path.")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
import os

# --- Imports from your provided files ---
from models.ctm import ContinuousThoughtMachine
from utils.losses import image_classification_loss

# --- 1. Galaxy Zoo 10 Dataset Loader ---
class Galaxy10Dataset(Dataset):
    def __init__(self, train=True, transform=None):
        self.transform = transform
        self.data = None
        self.targets = None

        try:
            from astroNN.datasets import load_galaxy10
            print("Loading Galaxy10 dataset via astroNN...")
            images, labels = load_galaxy10()

            # GZ10 images are 69x69. We permute to (N, C, H, W) and normalize.
            images = torch.tensor(images).permute(0, 3, 1, 2).float() / 255.0
            labels = torch.tensor(labels).long()

            # Shuffle dataset with seed for reproducibility
            #torch.manual_seed(18444158006592254684)
            torch.manual_seed(42)  # FIX: Added seed for reproducibility
            print(f"torch.initial_seed(): {torch.initial_seed()}")
            perm = torch.randperm(len(images))
            images = images[perm]
            labels = labels[perm]

            # 90/10 Train/Test Split
            split_idx = int(0.9 * len(images))
            if train:
                self.data = images[:split_idx]
                self.targets = labels[:split_idx]
            else:
                self.data = images[split_idx:]
                self.targets = labels[split_idx:]

        except ImportError:
            print("⚠️ astroNN not installed. Generating DUMMY data for testing code logic.")
            # Generate dummy data for testing
            self.data = torch.randn(100, 3, 69, 69)
            self.targets = torch.randint(0, 10, (100,))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.targets[idx]
        if self.transform:
            x = self.transform(x)
        return x, y

# --- 2. Training Setup ---

def train():
    # Configuration for GZ10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    BATCH_SIZE = 64
    EPOCHS = 60
    LR = 1e-4

    # CTM Hyperparameters (Adapted for GZ10 image size 69x69)
    model_config = {
        "iterations": 5,              # Number of 'thought' steps
        "d_model": 128,               # Number of neurons (D)
        "d_input": 128,               # Attention dimension
        "heads": 4,                   # Attention heads
        "n_synch_out": 32,            # Neurons used for output sync
        "n_synch_action": 32,         # Neurons used for attention sync
        "synapse_depth": 2,           # Depth of U-Net mixer
        "memory_length": 10,          # History length (M)
        "deep_nlms": True,            # Use MLP for neurons
        "memory_hidden_dims": 32,
        "do_layernorm_nlm": False,
        "backbone_type": "resnet18-2",# Lightweight ResNet for smaller images
        "positional_embedding_type": "none",  # FIX: Added required parameter
        "out_dims": 10,               # 10 Galaxy Classes
        "dropout": 0.1,
        "prediction_reshaper": [-1]   # FIX: Moved here as dict parameter
    }

    # Initialize Dataset
    train_dataset = Galaxy10Dataset(train=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_dataset = Galaxy10Dataset(train=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Initialize Model
    model = ContinuousThoughtMachine(**model_config).to(device)

    # Initialize Lazy Layers (Run a dummy pass) - FIX: Use correct image size
    print("Initializing lazy layers...")
    dummy_input = torch.randn(1, 3, 69, 69).to(device)  # FIX: Changed to 69x69
    model(dummy_input)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    # --- 3. Training Loop ---
    print("Starting Training Loop...")

    for epoch in range(EPOCHS):
        # ===== TRAINING PHASE =====
        model.train()  # Set to training mode
        total_loss = 0
        correct_most_certain = 0
        total_samples = 0

        for batch_idx, (imgs, labels) in enumerate(train_loader):
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()

            # Forward Pass
            predictions, certainties, _ = model(imgs)

            # Compute Loss
            loss, best_step_indices = image_classification_loss(
                predictions,
                certainties,
                labels,
                use_most_certain=True
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

            # Calculate Accuracy (using "Most Certain" step)
            most_certain_t = certainties[:, 1, :].argmax(dim=1)  # [B]
            idx_expanded = most_certain_t.view(-1, 1, 1).expand(-1, 10, 1)
            selected_logits = predictions.gather(2, idx_expanded).squeeze(2)  # [B, 10]

            preds = selected_logits.argmax(dim=1)
            correct_most_certain += (preds == labels).sum().item()
            total_samples += labels.size(0)

            if batch_idx % 10 == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx} | Loss: {loss.item():.4f}")

        # Training epoch stats
        avg_loss = total_loss / len(train_loader)
        acc = 100 * correct_most_certain / total_samples
        print(f"=== Epoch {epoch+1} Training Complete ===")
        print(f"Avg Loss: {avg_loss:.4f} | Training Accuracy (Most Certain): {acc:.2f}%")
        print("=============================")

        # ===== TESTING PHASE =====
        model.eval()  # FIX: Set to evaluation mode
        # FIX: Reset variables for test loop
        total_loss = 0
        correct_most_certain = 0
        total_samples = 0

        with torch.no_grad():  # FIX: Added no_grad context
            for batch_idx, (imgs, labels) in enumerate(test_loader):
                imgs, labels = imgs.to(device), labels.to(device)

                predictions, certainties, _ = model(imgs)

                loss, best_step_indices = image_classification_loss(
                    predictions,
                    certainties,
                    labels,
                    use_most_certain=True
                )

                total_loss += loss.item()

                most_certain_t = certainties[:, 1, :].argmax(dim=1)  # [B]
                idx_expanded = most_certain_t.view(-1, 1, 1).expand(-1, 10, 1)
                selected_logits = predictions.gather(2, idx_expanded).squeeze(2)  # [B, 10]

                preds = selected_logits.argmax(dim=1)
                correct_most_certain += (preds == labels).sum().item()
                total_samples += labels.size(0)

        # Test epoch stats
        avg_loss = total_loss / len(test_loader)
        acc = 100 * correct_most_certain / total_samples
        print(f"=== Epoch {epoch+1} Test Set ===")
        print(f"Avg Loss: {avg_loss:.4f} | Test Accuracy (Most Certain): {acc:.2f}%")
        print("=============================")
    
    # Save Model
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'args': model_config,
    }
    torch.save(checkpoint, "ctm_gz10_checkpoint_3.pt")
    print("Model saved to ctm_gz10_checkpoint_3.pt")

if __name__ == "__main__":
    train()