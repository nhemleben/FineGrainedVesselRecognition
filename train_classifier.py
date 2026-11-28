
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import timm

# Configuration
ROOT = Path(__file__).parent
IMAGE_DIR = ROOT / "data" / "images"
METADATA = ROOT / "metadata.json"

MODEL_NAME = "vit_small_patch16_224"
BATCH_SIZE = 16
EPOCHS = 50
LR = 0.002
SEED = 42
NUM_WORKERS = 4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Device:", DEVICE)
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name())


class VesselDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        image = Image.open(path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


def main():
    with open(METADATA) as f:
        annotations = json.load(f)

    classes = sorted(set(x["class"] for x in annotations))
    class_to_idx = {name: i for i, name in enumerate(classes)}

    samples = []

    for item in annotations:
        path = IMAGE_DIR / f"{item['image_id']}.jpg"

        if path.exists():
            samples.append((
                path,
                class_to_idx[item["class"]]
            ))

    print("Images found:", len(samples))
    print("Classes:", len(classes))

    labels = [label for _, label in samples]

    train_samples, temp_samples = train_test_split(
        samples,
        test_size=0.30,
        random_state=SEED,
        stratify=labels
    )

    temp_labels = [label for _, label in temp_samples]

    val_samples, test_samples = train_test_split(
        temp_samples,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_labels
    )

    print("Train:", len(train_samples))
    print("Validation:", len(val_samples))
    print("Test:", len(test_samples))

    # ImageNet normalization for pretrained ViT
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )
    ])

    train_loader = DataLoader(
        VesselDataset(train_samples, train_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        VesselDataset(val_samples, eval_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    test_loader = DataLoader(
        VesselDataset(test_samples, eval_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=len(classes)
    )

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LR,
        momentum=0.9,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE == "cuda")
    )

    best_val_accuracy = 0.0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for images, labels in tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{EPOCHS}"
        ):
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(DEVICE == "cuda")
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        scheduler.step()

        train_accuracy = correct / total
        train_loss /= total

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=(DEVICE == "cuda")
                ):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                val_loss += loss.item() * labels.size(0)
                val_correct += (
                    outputs.argmax(1) == labels
                ).sum().item()
                val_total += labels.size(0)

        val_accuracy = val_correct / val_total
        val_loss /= val_total

        print(
            f"Epoch {epoch+1:02d} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train acc: {train_accuracy:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val acc: {val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy

            torch.save({
                "model": model.state_dict(),
                "classes": classes,
                "epoch": epoch + 1,
                "val_accuracy": val_accuracy,
            }, ROOT / "best_classifier.pth")

        print("Best validation accuracy:", best_val_accuracy)

    # Final held-out test evaluation
    checkpoint = torch.load(
        ROOT / "best_classifier.pth",
        map_location=DEVICE,
        weights_only=False
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(DEVICE == "cuda")
            ):
                outputs = model(images)

            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    print(f"\nFinal test accuracy: {correct / total:.4%}")


if __name__ == "__main__":
    main()
