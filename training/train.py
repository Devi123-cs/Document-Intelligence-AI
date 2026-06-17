import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from models.model import DocumentCNN
from utils.dataset_loader import get_dataloaders
from utils.visualization import plot_curves

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data
train_loader, test_loader, classes = get_dataloaders()

# Model
model = DocumentCNN(num_classes=len(classes)).to(device)

# Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Epochs
epochs = 10

# Store metrics
train_losses = []
train_accs = []

for epoch in range(epochs):

    model.train()

    running_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = outputs.max(1)

        total += labels.size(0)

        correct += predicted.eq(labels).sum().item()

    acc = 100 * correct / total

    train_losses.append(running_loss)
    train_accs.append(acc)

    print(
        f"Epoch {epoch+1}/{epochs} "
        f"Loss: {running_loss:.4f} "
        f"Accuracy: {acc:.2f}%"
    )

# Save model
torch.save(
    model.state_dict(),
    "outputs/best_model.pth"
)

print("Model Saved!")

# Save graphs
plot_curves(train_losses, train_accs)

print("Graphs Saved!")