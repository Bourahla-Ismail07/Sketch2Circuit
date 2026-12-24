import pytest
import torch
import torch.nn as nn
import numpy as np

from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from config import CLASSES, NUM_CLASSES, TOPK
from s2c.cnn import (
    build_model,
    class_weights,
    predict_top3,
    crops_to_tensor,
    get_transforms,
    grad_cam,
    set_train_mode,
    DEVICE,
)


DATA_ROOT = Path("data/symbols")


def random_crop():
    """Random 224x224 uint8 grayscale crop, the same format preprocess produces."""
    return np.random.randint(0, 256, (224, 224), dtype=np.uint8)


@pytest.mark.parametrize("kind", ["resnet18", "resnet18_ft", "scratch"])
def test_build_model_output_shape(kind):

    model, optimizer = build_model(kind)
    model = model.to(DEVICE)
    model.eval()

    x = torch.zeros(2, 3, 224, 224).to(DEVICE)

    with torch.no_grad():
        output = model(x)

    assert output.shape == (2, NUM_CLASSES)


def test_resnet18_trainable_parameters():

    model, optimizer = build_model("resnet18")

    trainable = [
        name for name, param in model.named_parameters()
        if param.requires_grad
    ]

    assert set(trainable) == {"fc.weight", "fc.bias"}


def test_class_weights():

    counts = [10, 90]

    weights = class_weights(counts)

    assert weights.shape == (2,)

    # Rare class must receive a higher weight
    assert weights[0] > weights[1]

    # Weighted sample counts must be equal
    assert weights[0].item() * 10 == pytest.approx(
        weights[1].item() * 90
    )


def test_class_weights_rejects_empty_class():

    with pytest.raises(ValueError):
        class_weights([10, 0, 5])


def test_predict_top3():

    model, optimizer = build_model("scratch")
    model = model.to(DEVICE)

    crops = [random_crop() for _ in range(3)]

    results = predict_top3(model, crops)

    assert len(results) == 3

    for predictions in results:

        assert len(predictions) == TOPK

        predicted_classes = [
            class_name for class_name, probability in predictions
        ]

        probabilities = [
            probability for class_name, probability in predictions
        ]

        # Classes must be unique
        assert len(set(predicted_classes)) == TOPK

        # Probabilities must be descending
        assert probabilities == sorted(
            probabilities, reverse=True
        )

        # Probabilities must be valid
        assert all(0 <= p <= 1 for p in probabilities)


def test_preprocessing_consistency():

    crop = random_crop()

    # ImageFolder opens a PNG as RGB, so the eval transform sees the same thing
    expected = get_transforms(train=False)(Image.fromarray(crop).convert("RGB"))

    actual = crops_to_tensor([crop])[0]

    assert torch.allclose(
        expected.cpu(),
        actual.cpu(),
        atol=1e-6
    )


def test_grad_cam():

    model, optimizer = build_model("resnet18")
    model = model.to(DEVICE)

    x = torch.randn(1, 3, 224, 224).to(DEVICE)

    cam = grad_cam(model, x, class_idx=0)

    assert cam.shape == (224, 224)

    assert np.isfinite(cam).all()

    assert cam.min() == pytest.approx(0.0, abs=1e-5)

    assert cam.max() == pytest.approx(1.0, abs=1e-5)


def test_overfit_tiny_batch():

    train_path = DATA_ROOT / "train"

    if not train_path.exists():
        pytest.skip("Training dataset not found.")

    train_ds = datasets.ImageFolder(
        train_path,
        transform=get_transforms(train=False)
    )

    # Select 2 real images per class (ImageFolder sorts by class, so range(16) would be one class only)
    rng = np.random.default_rng(0)
    targets_all = np.array(train_ds.targets)
    indices = []
    for c in range(NUM_CLASSES):
        class_idx = np.where(targets_all == c)[0]
        if len(class_idx) < 2:
            pytest.skip(f"Class {CLASSES[c]} has fewer than 2 images.")
        indices.extend(int(i) for i in rng.choice(class_idx, 2, replace=False))

    subset = Subset(train_ds, indices)

    loader = DataLoader(
        subset,
        batch_size=len(indices),
        shuffle=False,
        num_workers=0
    )

    images, targets = next(iter(loader))

    images = images.to(DEVICE)
    targets = targets.to(DEVICE)

    model, optimizer = build_model("scratch")
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    # Initial loss
    model.eval()

    with torch.no_grad():
        initial_loss = criterion(
            model(images), targets
        ).item()

    # Train repeatedly on the same images
    losses = []
    for step in range(100):

        set_train_mode(model, "scratch")

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, targets)

        loss.backward()

        optimizer.step()

        losses.append(loss.item())

    # Final loss, measured in the same mode the model was trained in
    final_loss = float(np.mean(losses[-5:]))

    print(f"Initial loss: {initial_loss:.4f}")
    print(f"Final loss (train mode, last 5 steps): {final_loss:.4f}")
    print(f"Loss every 20 steps: {[round(l, 3) for l in losses[::20]]}")

    assert final_loss < losses[0] * 0.5, (
        "Model failed to overfit the tiny batch."
    )


def test_dataset_classes():

    train_path = DATA_ROOT / "train"

    if not train_path.exists():
        pytest.skip("Training dataset not found.")

    train_ds = datasets.ImageFolder(train_path)

    assert train_ds.classes == CLASSES


def test_resnet18_ft_trainable_parameters():

    model, optimizer = build_model("resnet18_ft")

    trainable = [name for name, param in model.named_parameters() if param.requires_grad]

    assert all(n.startswith(("layer4.", "fc.")) for n in trainable)
    assert any(n.startswith("layer4.") for n in trainable)
    assert len(optimizer.param_groups) == 2