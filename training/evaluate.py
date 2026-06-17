import torch
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)
import seaborn as sns
import matplotlib.pyplot as plt

from models.model import DocumentCNN
from utils.dataset_loader import get_dataloaders

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

train_loader, test_loader, classes = get_dataloaders()

model = DocumentCNN(
    num_classes=len(classes)
)

model.load_state_dict(
    torch.load(
        "outputs/best_model.pth",
        map_location=device
    )
)

model.to(device)
model.eval()

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted.cpu().numpy())

acc = accuracy_score(y_true, y_pred)

print(f"\nTest Accuracy: {acc*100:.2f}%\n")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=classes
    )
)

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=classes,
    yticklabels=classes
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig(
    "outputs/confusion_matrix.png"
)

plt.show()