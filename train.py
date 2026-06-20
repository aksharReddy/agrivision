"""
EfficientNet-B4 fine-tuning on PlantVillage dataset.

Usage:
    python train.py

Dataset: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
Place the dataset under data/plantvillage/ with class subdirectories.
"""

import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import timm

DATA_DIR = "data/plantvillage"
MODEL_PATH = "agrivision_model.pth"
CLASSES_PATH = "classes.json"
BATCH_SIZE = 32
EPOCHS = 15
IMG_SIZE = 380  # EfficientNet-B4 native resolution
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def build_model(num_classes: int) -> nn.Module:
    model = timm.create_model("efficientnet_b4", pretrained=True, num_classes=num_classes)
    return model


def main():
    print(f"Using device: {DEVICE}")

    full_dataset = datasets.ImageFolder(DATA_DIR, transform=get_transforms(train=True))
    n_train = int(0.8 * len(full_dataset))
    n_val = len(full_dataset) - n_train
    train_ds, val_ds = random_split(full_dataset, [n_train, n_val])
    val_ds.dataset.transform = get_transforms(train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=4)

    num_classes = len(full_dataset.classes)
    print(f"Classes: {num_classes} | Train: {n_train} | Val: {n_val}")

    with open(CLASSES_PATH, "w") as f:
        json.dump(full_dataset.classes, f)

    model = build_model(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                preds = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        acc = correct / total
        scheduler.step()
        print(f"Epoch {epoch}/{EPOCHS} | Loss: {running_loss/len(train_loader):.4f} | Val Acc: {acc*100:.2f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"\nBest Val Accuracy: {best_acc*100:.2f}%  — model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
