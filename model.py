"""The model: which network, how images enter it, how it is saved."""
import torch
import torchvision
from torch import nn
from torchvision import transforms as T

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]       # keep this order
MODELS = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]      # the only three allowed
IMAGE_SIZE = 224

# What every image goes through before entering the network (validation, test, app).
eval_transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_model(name, pretrained=True):
    """Return the network `name` with 5 outputs, one per class."""
    if name not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    model = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)

    # 1) geler tout le réseau pré-entraîné
    for p in model.parameters():
        p.requires_grad = False

    # 2) nouvelle dernière couche à 5 sorties
    if name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    else:  # mobilenet_v3_small et efficientnet_b0
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, len(CLASSES))

    # 3) libérer la tête et les derniers blocs pour qu'ils s'adaptent aux déchets
    if name == "resnet18":
        for p in model.layer4.parameters():
            p.requires_grad = True
    else:
        for p in model.classifier.parameters():
            p.requires_grad = True
        for p in model.features[-3:].parameters():
            p.requires_grad = True

    return model


@torch.no_grad()
def predict(model, images):
    """images: list of PIL images. Return a tensor (number of images, 5) of probabilities."""
    model.eval()

    # TO_DO 2: images -> probabilities.
    #   a) Apply eval_transform to each image and stack the results into one batch.
    #   b) Give the batch to the model, then turn its outputs into probabilities that sum to 1 for each image.
    batch = torch.stack([eval_transform(img.convert("RGB")) for img in images])
    # TTA : moyenne des prédictions sur l'image et sur son miroir
    p1 = torch.softmax(model(batch), dim=1)
    p2 = torch.softmax(model(torch.flip(batch, dims=[3])), dim=1)
    return (p1 + p2) / 2

def save_model(model, name, path="model.pt"):
    torch.save({"name": name, "weights": model.state_dict()}, path)


def load_model(path="model.pt"):
    saved = torch.load(path, map_location="cpu")
    model = build_model(saved["name"], pretrained=False)
    model.load_state_dict(saved["weights"])
    return model.eval()
