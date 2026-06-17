import torch
from PIL import Image
from torchvision import transforms

from models.model import DocumentCNN

classes = [
    "email",
    "invoice",
    "memo",
    "resume"
]

device = torch.device("cpu")

model = DocumentCNN(num_classes=4)

model.load_state_dict(
    torch.load(
        "outputs/best_model.pth",
        map_location=device
    )
)

model.eval()

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

image_path = "sample.tif"

img = Image.open(image_path)

img = transform(img)

img = img.unsqueeze(0)

with torch.no_grad():

    output = model(img)

    pred = output.argmax(1).item()

print("Prediction:", classes[pred])