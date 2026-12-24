import random
import cv2
import numpy as np
import platform
import copy

from pathlib import Path
from PIL import Image
from torchvision import transforms, models
import torchvision
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import torch
import torch.nn.functional as F


from config import (IMG_MEAN, IMG_STD, DATASETS_PATH, CLASSES, NUM_CLASSES,
                    BATCH_SIZE, EPOCHS, LR, SEED, TOPK, MODELS_DIR)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RandomThickness:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):                       # PIL image
        if random.random() > self.p:
            return img
        a, kernel = np.array(img), np.ones((3, 3), np.uint8)
        # ink is black on white: erode = thicker ink, dilate = thinner ink
        a = cv2.erode(a, kernel) if random.random() < 0.5 else cv2.dilate(a, kernel)
        return Image.fromarray(a)


def get_transforms(train):

    if not train:
        return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=IMG_MEAN, std=IMG_STD)])

    return transforms.Compose([
        # Rotate by multiples of 90 degrees
        transforms.RandomChoice([
            transforms.RandomRotation((0, 0)),
            transforms.RandomRotation((90, 90)),
            transforms.RandomRotation((180, 180)),
            transforms.RandomRotation((270, 270))
        ]),
        # Small random rotation
        transforms.RandomRotation(
            degrees=10,
            fill=255
        ),

        # Small scale and translation changes
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.9, 1.1),
            fill=255
        ),

        # Slight blur
        transforms.GaussianBlur(
            kernel_size=3,
            sigma=(0.1, 1.0)
        ),

        # Change ink thickness
        RandomThickness(p=0.5),

        # Convert to tensor
        transforms.ToTensor(),

        # Normalize
        transforms.Normalize(
            mean=IMG_MEAN,
            std=IMG_STD
        )
    ])


def make_loaders(root, batch_size):

    # paths :
    root = Path(root)
    train_dataset_path = root / "train"
    val_dataset_path = root / "val"
    test_dataset_path = root / "test"

    # data loading (the transform is given to ImageFolder, so each item is already a tensor) :
    train_dataset = torchvision.datasets.ImageFolder(str(train_dataset_path), transform=get_transforms(train=True))
    val_dataset = torchvision.datasets.ImageFolder(str(val_dataset_path), transform=get_transforms(train=False))
    test_dataset = torchvision.datasets.ImageFolder(str(test_dataset_path), transform=get_transforms(train=False))

    # the train dataset must have exactly the 7 classes, in the same order as CLASSES :
    assert train_dataset.classes == CLASSES, (
        f"Expected classes {CLASSES}, got {train_dataset.classes}"
    )

    # number of images per class (a list in class order, class_weights indexes it by position) :
    train_counts = np.bincount(train_dataset.targets, minlength=NUM_CLASSES).tolist()

    # number of workers (0 on Windows, 2 elsewhere) :
    if platform.system() == "Windows":
        num_workers = 0
    else:
        num_workers = 2

    # data loaders :
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_dataloader, val_dataloader, test_dataloader, train_counts


def class_weights(counts):
    # total number of training samples , number of classes k :
    total = sum(counts)
    k = len(counts)
    # calculating the classes weights depending on the classes order :
    weights = []
    for i in range(k):
        if counts[i] == 0:
            raise ValueError(f"Class {i} has zero training samples.")
        w_c = total / (k * counts[i])
        weights.append(w_c)

    return torch.tensor(weights, dtype=torch.float32)


def build_model(kind, lr=LR):

    def create_cnn():
        # block 01 :
        block1 = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(16),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d(kernel_size=2, stride=2)
        )
        # block 02 :
        block2 = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d(kernel_size=2, stride=2)
        )
        # block 03 :
        block3 = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Classification head
        classifier = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(64, len(CLASSES))
        )

        # Complete model
        model = torch.nn.Sequential(
            block1,
            block2,
            block3,
            classifier
        )

        return model

    if kind in ("resnet18", "resnet18_ft"):

        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)

        # Freeze all parameters
        for parameter in model.parameters():
            parameter.requires_grad = False

        # Replace final layer (new layers are trainable by default)
        model.fc = torch.nn.Linear(512, len(CLASSES))

        # Fine-tuning variant: also train the last residual stage
        if kind == "resnet18_ft":
            for parameter in model.layer4.parameters():
                parameter.requires_grad = True

    elif kind == "scratch":
        model = create_cnn()
    else:
        raise ValueError("Invalid kind value.")

    # optimizer over the trainable parameters only
    if kind == "resnet18_ft":
        # gentle learning rate on pretrained layer4, normal one on the new fc layer
        optimizer = torch.optim.Adam([
            {"params": list(model.layer4.parameters()), "lr": lr * 0.1},
            {"params": list(model.fc.parameters()), "lr": lr},
        ])
    else:
        params = [p for p in model.parameters() if p.requires_grad]  # resnet18: just fc
        optimizer = torch.optim.Adam(params, lr=lr)

    return model, optimizer

def set_train_mode(model, kind):

    model.train()

    if kind in ("resnet18", "resnet18_ft"):
        # frozen backbone: keep BatchNorm statistics fixed
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()

    return model


def evaluate(model, loader):

    predictions = []
    labels = []

    model.eval()

    with torch.no_grad():

        for images, targets in loader:

            images = images.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs = model(images)

            preds = torch.argmax(outputs, dim=1)

            predictions.extend(preds.cpu().tolist())
            labels.extend(targets.cpu().tolist())

    macro_f1 = f1_score(labels, predictions, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0)

    return macro_f1, predictions, labels


def fit(kind, epochs=EPOCHS):

    # 1. Set random seeds
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # 2. Data, model, optimizer and weighted loss (equation 3 with class weights)
    train_loader, val_loader, _, train_counts = make_loaders(DATASETS_PATH, BATCH_SIZE)
    model, optimizer = build_model(kind)
    model = model.to(DEVICE)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights(train_counts).to(DEVICE))

    # 3. Initialize best validation score
    best_val_f1 = -1.0
    best_state = None

    # 4. Training loop
    for epoch in range(epochs):

        set_train_mode(model, kind)

        running_loss = 0.0

        for images, targets in train_loader:

            images = images.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, targets)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # 5. Evaluate on validation set
        val_f1, _, _ = evaluate(model, val_loader)

        avg_loss = running_loss / len(train_loader)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {avg_loss:.4f} "
            f"Val Macro-F1: {val_f1:.4f}"
        )

        # 6. Keep best model state
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())

    # 7. Restore best model
    model.load_state_dict(best_state)

    # 8. Save checkpoint
    checkpoint = {
        "state": best_state,
        "classes": CLASSES,
        "kind": kind
    }

    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(checkpoint, MODELS_DIR / f"{kind}.pt")

    return model, best_val_f1


def crops_to_tensor(crops):
    """crops: list of uint8 (H, W) arrays from preprocess. Same result as get_transforms(False)."""
    x = torch.from_numpy(np.stack(crops)).float() / 255.0         # (B, H, W)
    x = x.unsqueeze(1).repeat(1, 3, 1, 1)                         # grayscale -> 3 channels
    mean = torch.tensor(IMG_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMG_STD).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def predict_top3(model, crops):

    model.eval()

    inputs = crops_to_tensor(crops).to(DEVICE)

    p = torch.softmax(model(inputs), dim=1)

    vals, idx = p.topk(TOPK, dim=1)

    return [
        [(CLASSES[i], float(v)) for v, i in zip(vr, ir)]
        for vr, ir in zip(vals, idx)
    ]


@torch.no_grad()
def topk_accuracy(model, loader, k=TOPK):
    # fraction of samples whose true class is among the k guesses (what the beam search relies on)
    model.eval()
    hit = n = 0
    for x, y in loader:
        top = model(x.to(DEVICE)).topk(k, dim=1).indices.cpu()
        hit += (top == y.unsqueeze(1)).any(dim=1).sum().item()
        n += len(y)
    return hit / n


def grad_cam(model, x, class_idx):

    model.eval()

    feats, grads = [], []

    def fwd(m, i, o):
        feats.append(o)
        o.register_hook(lambda g: grads.append(g))

    h = model.layer4.register_forward_hook(fwd)

    x = x.clone().requires_grad_(True)

    model.zero_grad()

    model(x)[0, class_idx].backward()

    h.remove()

    w = grads[0].mean(dim=(2, 3), keepdim=True)

    cam = torch.relu((w * feats[0]).sum(1, keepdim=True))

    cam = F.interpolate(
        cam,
        size=x.shape[2:],
        mode="bilinear",
        align_corners=False
    )[0, 0]

    cam = cam - cam.min()

    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()


def report(model, loader):

    # Get predictions and labels
    macro_f1, predictions, labels = evaluate(model, loader)

    # Classification report
    print("Classification Report:")
    print(
        classification_report(
            labels,
            predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASSES,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        labels,
        predictions,
        labels=list(range(NUM_CLASSES))
    )

    print("Confusion Matrix:")
    print(cm)

    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Top-{TOPK} accuracy: {topk_accuracy(model, loader):.4f}")

    return cm, macro_f1