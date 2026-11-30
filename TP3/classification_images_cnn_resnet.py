"""TP3 Deep Learning. Classifier quatre classes d'images avec PyTorch."""

import argparse
import csv
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib


import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset, random_split
from torchvision import datasets, transforms
from torchvision.datasets.folder import IMG_EXTENSIONS
from torchvision.models import ResNet50_Weights, resnet50


ANIMAL_CLASSES = {"Humans", "cats", "dogs", "horses"}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
ADAM = "Adam"
RESNET = "ResNet-50 gelé + Adam"


def image_transform():
    """Redimensionner puis normaliser chaque canal RGB."""
    return transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def extract_animals(archive, target):
    """Extraire les images utiles dans un dossier temporaire."""
    target.mkdir()
    with ZipFile(archive) as source:
        for member in source.infolist():
            parts = PurePosixPath(member.filename).parts
            if len(parts) != 3 or parts[0] != "data_animals" or parts[1] not in ANIMAL_CLASSES:
                continue
            _, label, filename = parts
            if Path(filename).suffix.lower() not in IMG_EXTENSIONS or any(c in filename for c in "\\:/"):
                continue
            directory = target / label
            directory.mkdir(exist_ok=True)
            with source.open(member) as input_file, (directory / filename).open("wb") as output_file:
                shutil.copyfileobj(input_file, output_file)


def make_dataset(root, output_dir):
    """Charger les classes et afficher la première image."""
    dataset = datasets.ImageFolder(root, transform=image_transform())
    if len(dataset.classes) != 4:
        raise ValueError(f"Quatre classes attendues, classes trouvées : {dataset.classes}")
    print(f"Classes : {dataset.classes}")
    print(f"Identifiants : {dataset.class_to_idx}")
    first_image, label = dataset[0]
    # Inverser Normalize et convertir (canaux, hauteur, largeur) en (hauteur, largeur, canaux).
    pixels = first_image * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]
    fig, ax = plt.subplots(figsize=(3.3, 3.5), layout="constrained")
    ax.imshow(pixels.permute(1, 2, 0).clamp(0, 1), interpolation="nearest")
    ax.set_title(f"Première image · {dataset.classes[label]} (classe {label})")
    ax.axis("off")
    fig.savefig(output_dir / "apercu_image_du_dataset.png", dpi=150)
    plt.show()
    plt.close(fig)
    return dataset


def make_loaders(dataset, train_indices, val_indices, args):
    """Former des lots aléatoires sur le découpage commun."""
    train = DataLoader(Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=True,
                       generator=torch.Generator().manual_seed(args.seed))
    val = DataLoader(Subset(dataset, val_indices), batch_size=args.batch_size, shuffle=True,
                     generator=torch.Generator().manual_seed(args.seed + 1))
    return train, val


class Net(nn.Module):
    """Deux convolutions suivies d'une tête de classification."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 20, kernel_size=4)
        self.conv2 = nn.Conv2d(20, 50, kernel_size=4)
        # Largeur/hauteur : 64 -> 61 -> 30 -> 27 -> 13 (partie entière au pooling).
        self.fc = nn.Linear(50 * 13 * 13, 4)

    def forward(self, images):
        images = images.contiguous(memory_format=torch.channels_last)
        x = F.max_pool2d(F.relu(self.conv1(images)), kernel_size=3, stride=2)
        x = F.max_pool2d(F.relu(self.conv2(x)), kernel_size=3, stride=2)
        return F.log_softmax(self.fc(torch.flatten(x, start_dim=1)), dim=1)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """Calculer la perte moyenne par image et la fraction de bonnes prédictions."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            scores = model(images)
            loss = loss_fn(scores, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.numel()
            correct += (scores.argmax(dim=1) == labels).sum().item()
            count += labels.numel()
    return total_loss / count, correct / count


def train(model, loaders, optimizer, epochs, device, name):
    """Entraîner et mesurer la validation à chaque époque."""
    loss_fn = nn.NLLLoss()
    train_loader, val_loader = loaders
    history = []
    print(f"\n{name}", flush=True)
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "train_acc": train_acc, "val_acc": val_acc})
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"{epoch:2}/{epochs} | train {train_loss:.4f}, {train_acc:.2%} "
                  f"| val {val_loss:.4f}, {val_acc:.2%}", flush=True)
    best = max(history, key=lambda row: row["val_acc"])
    print(f"Meilleure précision de validation : {best['val_acc']:.2%} à l'époque {best['epoch']}.",
          flush=True)
    return history


def save_results(histories, output_dir, filename, title):
    """Sauvegarder les quatre courbes et leurs valeurs."""
    with (output_dir / f"mesures_{filename}.csv").open("w", newline="", encoding="utf-8") as table:
        writer = csv.DictWriter(table, ["experience", "epoch", "train_loss", "val_loss",
                                        "train_acc", "val_acc"])
        writer.writeheader()
        for name, history in histories.items():
            writer.writerows({"experience": name, **row} for row in history)

    panels = (("train_loss", "Perte · entraînement"), ("val_loss", "Perte · validation"),
              ("train_acc", "Précision · entraînement"), ("val_acc", "Précision · validation"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    for ax, (key, label) in zip(axes.flat, panels):
        accuracy = key.endswith("acc")
        ylabel = "%" if accuracy else "NLL moyenne"
        # Un pic de perte peut écraser visuellement les courbes des autres optimiseurs.
        if not accuracy and max(row[key] for history in histories.values() for row in history) > 10:
            ax.set_yscale("symlog", linthresh=1)
            ylabel += " (échelle symlog)"
        for name, history in histories.items():
            values = [row[key] * (100 if accuracy else 1) for row in history]
            ax.plot([row["epoch"] for row in history], values, label=name, linewidth=1.6)
        ax.set(title=label, xlabel="Époque", ylabel=ylabel)
        if accuracy:
            ax.set_ylim(0, 103)
        ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=15)
    fig.legend(handles, labels, loc="outside lower center", ncol=min(3, len(labels)), frameon=False)
    fig.savefig(output_dir / f"courbes_{filename}.png", dpi=150)
    plt.close(fig)


def train_cnn(dataset, train_indices, val_indices, args, device):
    """Repartir des mêmes poids et des mêmes lots pour chaque optimiseur."""
    # Le prétraitement est déterministe. Le calculer une fois évite de relire les JPEG à chaque époque.
    sample_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    batches = list(sample_loader)
    tensors = TensorDataset(torch.cat([images for images, _ in batches]),
                            torch.cat([labels for _, labels in batches]))
    del batches
    configurations = (
        (ADAM, torch.optim.Adam, {}),
        ("SGD (lr=0.5)", torch.optim.SGD, {"lr": 0.5}),
        ("SGD (lr=0.1)", torch.optim.SGD, {"lr": 0.1}),
        ("SGD (lr=0.01)", torch.optim.SGD, {"lr": 0.01}),
        ("SGD (lr=0.1, momentum=0.5)", torch.optim.SGD, {"lr": 0.1, "momentum": 0.5}),
    )
    histories = {}
    for name, optimizer_class, options in configurations:
        torch.manual_seed(args.seed)
        model = Net().to(device=device, memory_format=torch.channels_last)
        loaders = make_loaders(tensors, train_indices, val_indices, args)
        optimizer = optimizer_class(model.parameters(), **options)
        histories[name] = train(model, loaders, optimizer, args.epochs, device, name)
    save_results({ADAM: histories[ADAM]}, args.output_dir, "cnn_avec_adam", "CNN entraîné avec Adam")
    save_results(histories, args.output_dir, "comparatives_optimiseurs_cnn", "Cinq optimiseurs pour le CNN")
    return histories[ADAM]


def train_resnet(dataset, train_indices, val_indices, args, device):
    """Entraîner une nouvelle tête sur les caractéristiques de ResNet-50."""
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    print("\nCouches ResNet-50 : " + ", ".join(name for name, _ in model.named_children()))
    print(f"Dernière couche originale : fc = {model.fc}", flush=True)
    model.requires_grad_(False)
    torch.manual_seed(args.seed)
    model.fc = nn.Sequential(nn.Linear(model.fc.in_features, 4), nn.LogSoftmax(dim=1))
    model.to(device=device, memory_format=torch.channels_last)
    model.eval()

    # Tout le tronc est gelé, BatchNorm inclus. Ses sorties restent donc identiques entre époques.
    feature_extractor = nn.Sequential(*list(model.children())[:-1], nn.Flatten(start_dim=1))
    resnet_images = datasets.ImageFolder(dataset.root, transform=weights.transforms())
    images_loader = DataLoader(resnet_images, batch_size=args.batch_size, shuffle=False)
    features, targets = [], []
    with torch.no_grad():
        print("Calcul des caractéristiques ResNet-50 avec le prétraitement ImageNet…", flush=True)
        for number, (images, labels) in enumerate(images_loader, 1):
            images = images.to(device=device, memory_format=torch.channels_last)
            features.append(feature_extractor(images).cpu())
            targets.append(labels)
            if number % 10 == 0 or number == len(images_loader):
                print(f"Lots encodés : {number}/{len(images_loader)}", flush=True)

    encoded = TensorDataset(torch.cat(features), torch.cat(targets))
    loaders = make_loaders(encoded, train_indices, val_indices, args)
    optimizer = torch.optim.Adam(model.fc.parameters())
    return train(model.fc, loaders, optimizer, args.epochs, device, RESNET)


def run(root, args, device):
    dataset = make_dataset(root, args.output_dir)
    train_set, val_set = random_split(dataset, [0.75, 0.25],
                                     generator=torch.Generator().manual_seed(args.seed))
    print(f"{len(dataset)} images : {len(train_set)} entraînement / {len(val_set)} validation | {device}",
          flush=True)
    print("CNN : 64 → 61 → 30 → 27 (conv2) → 13 (pool2) ; couche dense 8 450 → 4.", flush=True)
    adam = train_cnn(dataset, train_set.indices, val_set.indices, args, device)
    resnet = train_resnet(dataset, train_set.indices, val_set.indices, args, device)
    save_results({"CNN + Adam": adam, RESNET: resnet}, args.output_dir,
                 "comparatives_cnn_resnet", "CNN et ResNet-50 sur la même validation")


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=base / "images_animaux_et_humains.zip",
                        help="Archive images_animaux_et_humains.zip ou dossier contenant directement les quatre classes.")
    parser.add_argument("--output-dir", type=Path, default=base / "resultats")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4, help="Nombre de threads PyTorch sur CPU.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("Le nombre d'époques, la taille des lots et le nombre de threads doivent être positifs.")
    if not args.data.exists():
        parser.error(f"Données introuvables : {args.data}. Indiquer leur chemin avec --data.")

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.data.is_dir():
        run(args.data, args, device)
    else:
        with TemporaryDirectory(prefix="tp3_animals_") as temp:
            root = Path(temp) / "data_animals"
            extract_animals(args.data, root)
            run(root, args, device)
    print(f"\nFigures et mesures : {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
