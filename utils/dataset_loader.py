import os
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

# Allowed classes only
CLASSES = ['email', 'invoice', 'memo', 'resume']

class CustomDocDataset(Dataset):

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        for label_idx, class_name in enumerate(CLASSES):
            class_path = os.path.join(root_dir, class_name)

            if not os.path.exists(class_path):
                continue

            for img_name in os.listdir(class_path):
                img_path = os.path.join(class_path, img_name)

                if img_name.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                    self.samples.append((img_path, label_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


def get_dataloaders(batch_size=16):

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    train_dataset = CustomDocDataset("data/rvl-cdip/train", transform)
    test_dataset = CustomDocDataset("data/rvl-cdip/test", transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, CLASSES