
import os
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from models.wafer_cnn import WaferCNN


# Configuration
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")
torch.set_num_threads(4)

os.makedirs("models", exist_ok=True)

# Load dataset
print("Loading dataset...", flush=True)

data = np.load("datasets/processed/wafer_split.npz")

X_train = data["X_train"]
X_val = data["X_val"]

y_train = data["y_train"]
y_val = data["y_val"]

classes = data["classes"]

print("Training images:", len(X_train), flush=True)
print("Validation images:", len(X_val), flush=True)
print("Classes:", classes, flush=True)


# Dataset preparation
class WaferDataset(Dataset):

    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        image = torch.from_numpy(
            self.images[index].copy()
        ).float().unsqueeze(0) / 2.0

        label = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return image, label


train_dataset = WaferDataset(X_train, y_train)
val_dataset = WaferDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# Class imbalance handling
counts = np.bincount(
    y_train,
    minlength=len(classes)
)

class_weights = np.sqrt(
    len(y_train) / (len(classes) * counts)
)

class_weights = class_weights / class_weights.mean()

weights = torch.tensor(
    class_weights,
    dtype=torch.float32
)


# Create model
print("\nCreating CNN model...", flush=True)

model = WaferCNN(
    num_classes=len(classes)
).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)


# Training
best_val_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    print(
        f"\nEpoch [{epoch + 1}/{EPOCHS}] Training started...",
        flush=True
    )

    for batch_index, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        train_correct += (
            predictions == labels
        ).sum().item()

        train_total += labels.size(0)

        if (batch_index + 1) % 500 == 0:
            print(
                f"Training batches: {batch_index + 1}/{len(train_loader)}",
                flush=True
            )

    train_loss /= len(train_loader)

    train_accuracy = (
        100 * train_correct / train_total
    )


    # Validation
    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += labels.size(0)

    val_loss /= len(val_loader)

    val_accuracy = (
        100 * val_correct / val_total
    )

    scheduler.step(val_loss)

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")


    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "classes": classes.tolist()
            },
            "models/wafer_cnn_best.pth"
        )

        print("Best model saved!", flush=True)


print("\nTRAINING COMPLETED!", flush=True)
print("Best validation loss:", best_val_loss)
