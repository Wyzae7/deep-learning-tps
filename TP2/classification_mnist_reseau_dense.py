"""TP2 de deep learning. Entraîner deux implémentations du même MLP sur MNIST."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def make_loaders(data_dir, batch_size, seed):
    """Convertir les images et construire les lots MNIST."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(torch.flatten),
    ])
    train_set = datasets.MNIST(data_dir, train=True, transform=transform, download=True)
    test_set = datasets.MNIST(data_dir, train=False, transform=transform, download=True)
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def make_sequential():
    """Construire le réseau 784 → 30 → 20 → 10 du TP1."""
    return nn.Sequential(
        nn.Linear(784, 30),
        nn.Sigmoid(),
        nn.Linear(30, 20),
        nn.Sigmoid(),
        nn.Linear(20, 10),
    )


def autograd_example():
    """Calculer la valeur et les gradients d'une fonction avec autograd."""
    w = torch.zeros(5, requires_grad=True)
    b = torch.tensor(1.0, requires_grad=True)
    j = torch.arange(w.numel())
    value = (j * (w.sin() + b).square()).sum()
    value.backward()
    return value.item(), w.grad.tolist(), b.grad.item()


def epoch(net, loader, loss_fn, optimizer):
    """Mettre à jour le réseau une fois par lot."""
    net.train()
    total_loss = 0.0
    examples = 0
    for images, labels in loader:
        optimizer.zero_grad()
        loss = loss_fn(net(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.numel()
        examples += labels.numel()
    return total_loss / examples


def accuracy(net, loader):
    """Mesurer la proportion de bonnes prédictions."""
    net.eval()
    correct = 0
    examples = 0
    with torch.no_grad():
        for images, labels in loader:
            predictions = net(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            examples += labels.numel()
    return correct / examples


def train(net, train_loader, test_loader, epochs, momentum):
    """Entraîner et suivre la perte et l'accuracy."""
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1, momentum=momentum)
    print(f"Avant entraînement | accuracy test {accuracy(net, test_loader):.2%}", flush=True)
    for number in range(1, epochs + 1):
        loss = epoch(net, train_loader, loss_fn, optimizer)
        score = accuracy(net, test_loader)
        print(f"Époque {number:2}/{epochs} | perte train {loss:.4f} | accuracy test {score:.2%}",
              flush=True)


class Net(nn.Module):
    """Déclarer les mêmes couches dans un module personnalisé."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 30)
        self.fc2 = nn.Linear(30, 20)
        self.fc3 = nn.Linear(20, 10)

    def forward(self, images):
        hidden1 = torch.sigmoid(self.fc1(images))
        hidden2 = torch.sigmoid(self.fc2(hidden1))
        return self.fc3(hidden2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--momentum", type=float, default=0.0)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Le nombre d'époques et la taille des lots doivent être positifs.")
    if not 0 <= args.momentum < 1:
        parser.error("Le momentum doit appartenir à [0, 1[.")

    torch.set_num_threads(1)
    value, grad_w, grad_b = autograd_example()
    print(f"Autograd | f={value:g} | df/dw={grad_w} | df/db={grad_b:g}", flush=True)

    for title, build_model in (("nn.Sequential", make_sequential), ("Net(nn.Module)", Net)):
        # Les deux modèles démarrent avec les mêmes poids et le même ordre de lots.
        torch.manual_seed(args.seed)
        net = build_model()
        train_loader, test_loader = make_loaders(args.data_dir, args.batch_size, args.seed)
        print(f"\n{title} | MNIST {len(train_loader.dataset)} train / {len(test_loader.dataset)} test")
        for name, parameter in net.named_parameters():
            print(f"  {name:<12} {str(tuple(parameter.shape)):<12} {parameter.numel():>5}")
        print(f"  Total des paramètres {sum(p.numel() for p in net.parameters()):,}")
        train(net, train_loader, test_loader, args.epochs, args.momentum)


if __name__ == "__main__":
    main()
