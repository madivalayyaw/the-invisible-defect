
import numpy as np
import torch
import matplotlib.pyplot as plt

from models.wafer_cnn import WaferCNN

# Device
device = torch.device("cpu")

# Load dataset
data = np.load("datasets/processed/wafer_split.npz")

X_test = data["X_test"]
y_test = data["y_test"]
classes = data["classes"]

# Load trained model
checkpoint = torch.load(
    "models/wafer_cnn_best.pth",
    map_location=device
)

model = WaferCNN(num_classes=len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

# Select one test wafer image
index = 0
image = X_test[index]

# Prepare image
input_tensor = torch.from_numpy(
    image.copy()
).float().unsqueeze(0).unsqueeze(0) / 2.0

# Predict
with torch.no_grad():
    output = model(input_tensor)
    probabilities = torch.softmax(output, dim=1)
    predicted_index = output.argmax(dim=1).item()

predicted_class = classes[predicted_index]
actual_class = classes[int(y_test[index])]
confidence = probabilities[0][predicted_index].item() * 100

print("\n===== WAFER DEFECT PREDICTION =====")
print("Predicted Defect:", predicted_class)
print("Actual Defect:", actual_class)
print(f"Confidence: {confidence:.2f}%")

# Display wafer map
plt.figure(figsize=(6, 6))
plt.imshow(image, cmap="gray", interpolation="nearest")
plt.title(f"Predicted: {predicted_class}")
plt.axis("off")
plt.tight_layout()
plt.savefig("models/sample_prediction.png")
plt.show()
