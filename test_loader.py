from utils.dataset_loader import get_dataloaders

train_loader, test_loader, classes = get_dataloaders()

print("Classes:", classes)

images, labels = next(iter(train_loader))

print("Image Shape:", images.shape)
print("Labels Shape:", labels.shape)