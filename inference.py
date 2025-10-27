import json
import sys
import torch
from PIL import Image
import torchvision.transforms as transforms

CLASS_NAMES = [
    "fabric", 
    "foliage", 
    "glass", 
    "leather", 
    "metal", 
    "paper", 
    "plastic", 
    "stone", 
    "water", 
    "wood"]

def classify_image(image_path):
    device = torch.device("cpu")

    model = torch.jit.load("best_model.pt", map_location=device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)

    return {
        "class": CLASS_NAMES[predicted_idx.item()],
        "confidence": float(confidence.item())
    }

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python inference.py <image_path>")
        sys.exit(1)

    result = classify_image(sys.argv[1])
    print(json.dumps(result))