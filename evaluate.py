import torch
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from models.model import DocumentCNN
from test_loader import test_loader

# -----------------------
# Device
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# Model
# -----------------------
model = DocumentCNN(num_classes=4)
model.load_state_dict(torch.load("outputs/best_model.pth", map_location=device))
model = model.to(device)
model.eval()

print("Model Loaded Successfully")

# -----------------------
# Store results
# -----------------------
y_true = []
y_pred = []

# -----------------------
# Evaluation loop
# -----------------------
with torch.no_grad():
    for i, (images, labels) in enumerate(test_loader):

        if i % 50 == 0:
            print(f"Processing batch {i}")

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

# -----------------------
# FINAL RESULTS (THIS WAS MISSING)
# -----------------------
print("\n======================")
print("FINAL RESULTS")
print("======================")

acc = accuracy_score(y_true, y_pred)
print("Accuracy:", acc)

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

# -----------------------
# Confusion Matrix
# -----------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/confusion_matrix.png")
plt.show()

print("\nSaved confusion_matrix.png ✔")