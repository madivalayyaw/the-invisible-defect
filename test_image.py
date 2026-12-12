
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

from models.wafer_cnn import WaferCNN

# Configuration
DEVICE = torch.device("cpu")
BATCH_SIZE = 64
torch.set_num_threads(4)

# Load test dataset
print("Loading test dataset...")

data = np.load("datasets/processed/wafer_split.npz")

X_test = data["X_test"]
y_test = data["y_test"]
classes = data["classes"]

print("Test images:", len(X_test))
print("Classes:", classes)

# Dataset
class WaferDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = torch.tensor(
            self.images[index],
            dtype=torch.float32
        ).unsqueeze(0) / 2.0

        label = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return image, label

test_dataset = WaferDataset(X_test, y_test)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Load trained model
print("\nLoading trained CNN model...")

checkpoint = torch.load(
    "models/wafer_cnn_best.pth",
    map_location=DEVICE,
    weights_only=False
)

model = WaferCNN(
    num_classes=len(classes)
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Model loaded successfully!")

# Test predictions
all_predictions = []
all_labels = []

print("\nTesting started...")

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())

# Accuracy
accuracy = accuracy_score(all_labels, all_predictions)

print("\n========== TEST RESULTS ==========")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(classes))),
    target_names=[str(c) for c in classes],
    zero_division=0
))

# Confusion Matrix
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(classes)))
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.title("Wafer Defect Classification - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig("models/confusion_matrix.png", dpi=300)
plt.show()

print("\nConfusion matrix saved successfully!")
print("TESTING COMPLETED!")
