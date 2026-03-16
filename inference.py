import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

def predict_image(image_path, model_path='image_classifier.pth', classes=['cats', 'dogs']):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(classes))
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model = model.to(device)
        model.eval()
    except FileNotFoundError:
        print(f"Model file {model_path} not found. Please train the model first.")
        return
        
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    try:
        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(device)
    except Exception as e:
        print(f"Error loading image: {e}")
        return
        
    with torch.no_grad():
        outputs = model(input_tensor)
        _, preds = torch.max(outputs, 1)
        
    print(f"Predicted class for {image_path}: {classes[preds[0]]}")

if __name__ == '__main__':
    test_img = 'test_image.jpg'
    img = Image.new('RGB', (224, 224), color=(255, 0, 0))
    img.save(test_img)
    print("Testing inference on a generated dummy image...")
    predict_image(test_img)
