"""Train the model and keep its best version in model.pt.    Run: python train.py"""
import random
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from model import CLASSES, build_model, eval_transform, save_model

# Your settings: change them, and write down what each change gives.
MODEL = "efficientnet_b0"       # mobilenet_v3_small | resnet18 | efficientnet_b0
EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# TO_DO 5: data augmentation. With 100 images per class, this matters.
#   For now, training images are not changed at all. Build your own T.Compose([...]) with random changes,
#   and end it with the same ToTensor and Normalize as eval_transform (see model.py).
train_transform = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0)),
    T.RandomHorizontalFlip(),
    T.TrivialAugmentWide(),                       # augmentation automatique et variée
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    T.RandomErasing(p=0.25),                      # cache un morceau : force à regarder tout l'objet
])


def make_loaders(val_share=0.2, seed=2):
    """Keep 20% of each class for validation: images the model never trains on.
    That is only 100 images: a difference of 2 or 3 points between two trainings may be luck."""
    train_set = ImageFolder("data/train", transform=train_transform)
    val_set = ImageFolder("data/train", transform=eval_transform)
    assert train_set.classes == CLASSES, "data/train must contain exactly the 5 class folders"
    rng, train_ids, val_ids = random.Random(seed), [], []
    for c in range(len(CLASSES)):
        ids = [i for i, y in enumerate(train_set.targets) if y == c]
        rng.shuffle(ids)
        n = int(len(ids) * val_share)
        val_ids += ids[:n]
        train_ids += ids[n:]
    return (DataLoader(Subset(train_set, train_ids), BATCH_SIZE, shuffle=True),
            DataLoader(Subset(val_set, val_ids), BATCH_SIZE))


def train_one_epoch(model, loader, optimizer, loss_fn):
    """One pass over the training images. Return the average loss."""
    model.train()
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 3: one training step.
        #   Reset the gradients, compute the outputs and the loss, backpropagate, update the weights.
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        total += loss.item() * len(images)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    """Return the accuracy on the loader, between 0 and 1."""
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 4: add to `correct` the number of images whose highest output is the right class.
        correct += (model(images).argmax(dim=1) == labels).sum().item()

    return correct / len(loader.dataset)


def main():
    torch.manual_seed(0)
    train_loader, val_loader = make_loaders()
    model = build_model(MODEL).to(DEVICE)

    # fine-tuning complet : la tête apprend vite, les anciennes couches 10x plus lentement
    for p in model.parameters():
        p.requires_grad = True
    head = model.fc if MODEL == "resnet18" else model.classifier
    head_ids = {id(p) for p in head.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    print(f"{MODEL} on {DEVICE}: {sum(p.numel() for p in model.parameters()):,} parameters to train")
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": LEARNING_RATE / 10},
        {"params": head.parameters(), "lr": LEARNING_RATE},
    ], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best = -1.0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        scheduler.step()
        accuracy = evaluate(model, val_loader)
        kept = ""
        if accuracy > best:
            best, kept = accuracy, "  <- saved"
            save_model(model, MODEL)
        print(f"epoch {epoch}/{EPOCHS}  loss {loss:.3f}  validation accuracy {accuracy:.1%}  ({time.time() - start:.0f} s){kept}")
    print(f"Best validation accuracy: {best:.1%}. Now try it: streamlit run app.py")


if __name__ == "__main__":
    main()
