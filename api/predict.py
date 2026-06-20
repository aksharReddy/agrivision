import json
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import timm

IMG_SIZE = 380
DEVICE = torch.device("cpu")  # CPU for serving; swap for cuda if available

with open("classes.json") as f:
    CLASSES = json.load(f)


def _load_model() -> nn.Module:
    model = timm.create_model("efficientnet_b4", pretrained=False, num_classes=len(CLASSES))
    state = torch.load("agrivision_model.pth", map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


_model = _load_model()

_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def predict_disease(image: Image.Image) -> dict:
    tensor = _transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = _model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        top_prob, top_idx = probs.max(0)

    label = CLASSES[top_idx.item()]
    return {
        "disease": label,
        "confidence": round(top_prob.item(), 4),
        "top5": [
            {"disease": CLASSES[i], "confidence": round(probs[i].item(), 4)}
            for i in probs.topk(5).indices.tolist()
        ],
    }
