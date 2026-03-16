import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from PIL import Image
import random

def create_dummy_data(base_dir, classes=['cats', 'dogs'], num_images=10):
    for split in ['train', 'val']:
        for cls_name in classes:
            folder_path = os.path.join(base_dir, split, cls_name)
            os.makedirs(folder_path, exist_ok=True)
            for i in range(num_images):
                img = Image.new('RGB', (224, 224), color=(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)))
                img.save(os.path.join(folder_path, f'img_{i}.jpg'))

def train_model():
    data_dir = 'dataset'
    if not os.path.exists(data_dir):
        print("Creating dummy dataset...")
        create_dummy_data(data_dir)

    # Data augmentation and normalization for training
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(), # Data augmentation
            transforms.RandomRotation(15),     # Data augmentation
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x]) for x in ['train', 'val']}
    dataloaders = {x: DataLoader(image_datasets[x], batch_size=4, shuffle=True, num_workers=0) for x in ['train', 'val']}
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    class_names = image_datasets['train'].classes
    num_classes = len(class_names)

    # Using pre-trained model for transfer learning
    # Due to recent PyTorch updates, use 'weights' instead of 'pretrained=True'
    print("Loading pre-trained ResNet18 model...")
    model_ft = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    
    # Freeze earlier layers
    for param in model_ft.parameters():
        param.requires_grad = False
        
    # Replace the last layer
    num_ftrs = model_ft.fc.in_features
    model_ft.fc = nn.Linear(num_ftrs, num_classes)
    
    model_ft = model_ft.to(device)
    criterion = nn.CrossEntropyLoss()
    
    # Optimize only the classifier parameters
    optimizer_ft = optim.Adam(model_ft.fc.parameters(), lr=0.001)

    print("Starting training...")
    num_epochs = 3
    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model_ft.train()
            else:
                model_ft.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer_ft.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model_ft(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer_ft.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(image_datasets[phase])
            epoch_acc = running_corrects.double() / len(image_datasets[phase])

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

    torch.save(model_ft.state_dict(), 'image_classifier.pth')
    print("Training complete. Model saved as image_classifier.pth")

if __name__ == '__main__':
    train_model()
