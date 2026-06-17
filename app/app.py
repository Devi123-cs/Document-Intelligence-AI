import torch
import torchvision.transforms as transforms
from PIL import Image
import gradio as gr

from models.model import DocumentCNN

# classes (must match training)
classes = ["email", "invoice", "memo", "resume"]

# device
device = torch.device("cpu")

# load model
model = DocumentCNN(num_classes=4)
model.load_state_dict(torch.load("outputs/best_model.pth", map_location=device))
model.eval()

# image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# prediction function
def predict(img):

    img = img.convert("RGB")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(img)
        pred = torch.argmax(output, dim=1).item()

    return classes[pred]

# UI
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Document Intelligence AI",
    description="Upload a document image to classify it"
)

demo.launch(server_name="0.0.0.0", server_port=7860)