"""TP4 de deep learning — Analyse des sentiments sur les critiques IMDB.

Lancer : python TP4.py
Dépendances : torch, pandas, numpy, nltk, matplotlib.
Les ressources manquantes sont téléchargées dans resultats_tp4/ressources.
Pour réutiliser des fichiers locaux : --csv fichier.csv --glove glove.6B.zip
Par défaut : 20 époques de référence, puis comparaisons à 3 époques.
"""
import argparse
import csv
import html
import re
import shutil
import string
import time
import warnings
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import torch
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from nltk.tokenize import word_tokenize
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

IMDB_URL = "https://box.ec-nantes.fr/index.php/s/HM9dKFCc97BwAXL/download"
GLOVE_URL = "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip"
EXEMPLE = "It’s definitely the WORST movie I have ever seen (and I have seen a lot of worst movies - believe me)"
CONTRACTIONS = {"n't": "not", "'s": "is", "'ve": "have", "'re": "are",
                "'ll": "will", "'d": "would", "'m": "am"}
STEM = lru_cache(maxsize=100_000)(PorterStemmer().stem)
PONCTUATION = set(string.punctuation + "…–—“”‘’")
BALISE = re.compile(r"<[^>]+>")


@lru_cache(maxsize=1)
def mots_vides():
    return frozenset(stopwords.words("english"))


def text_to_tokens(texte, etape=6):
    """etape permet d'observer chaque transformation séparément."""
    texte = html.unescape(BALISE.sub(" ", texte)).replace("’", "'")
    mots = word_tokenize(texte, language="english", preserve_line=True)
    if etape >= 2:
        mots = [mot.lower() for mot in mots]
    if etape >= 3:
        # Treebank découpe can't et won't en ca/wo + n't.
        bases = {"ca": "can", "wo": "will", "sha": "shall"}
        mots = [bases.get(mot, mot) if mots[i+1:i+2] == ["n't"]
                else CONTRACTIONS.get(mot, mot) for i, mot in enumerate(mots)]
    if etape >= 4:
        mots = [mot for mot in mots if not all(c in PONCTUATION for c in mot)]
    if etape >= 5:
        mots = [mot for mot in mots if mot not in mots_vides()]
    if etape >= 6:
        mots = [STEM(mot) for mot in mots]
    return mots


def obtenir(fichier, url):
    if not fichier.exists():
        provisoire = fichier.with_suffix(".part")
        with urlopen(url, timeout=90) as source, provisoire.open("wb") as cible:
            shutil.copyfileobj(source, cible)
        provisoire.replace(fichier)
    return fichier


def tokens_to_indices(tokens, indices):
    """Ignorer les termes inconnus et signaler une critique vide."""
    resultat = [indices[mot] for mot in tokens if mot in indices]
    if not resultat:
        warnings.warn("Aucun token de cette critique dans le corpus.", stacklevel=2)
    return resultat


def pad(indices, longueur=150, garder_fin=False):
    """Le zéro est réservé au remplissage à gauche."""
    if longueur < 1:
        raise ValueError("La longueur doit être positive.")
    selection = indices[-longueur:] if garder_fin else indices[:longueur]
    return [0] * (longueur - len(selection)) + selection


def pad_all(listes, longueur=150, garder_fin=False):
    """Une ligne de tenseur par critique."""
    return torch.tensor([pad(x, longueur, garder_fin) for x in listes],
                        dtype=torch.long).reshape(-1, longueur)


def preparer(fichier, sortie, graine):
    # Tirage stratifié et reproductible, identique pour les variantes.
    df = pd.read_csv(fichier)
    y = df["sentiment"].map({"negative": 0, "positive": 1})
    if y.isna().any() or df["review"].isna().any():
        raise ValueError("Critique manquante ou étiquette inconnue.")
    print("Première critique :", df.iloc[0]["sentiment"], df.iloc[0]["review"], flush=True)
    rng = np.random.default_rng(graine)
    train, test = [], []
    for classe in (0, 1):
        ids = rng.permutation(np.flatnonzero(y == classe))
        n = int(0.8 * len(ids))
        train.extend(ids[:n])
        test.extend(ids[n:])
    rng.shuffle(train)
    rng.shuffle(test)
    labels = [torch.tensor(y.iloc[ids].to_numpy(), dtype=torch.long) for ids in (train, test)]

    # Seul l'entraînement décide des 2 000 termes retenus.
    listes = [text_to_tokens(t) for t in df.review.iloc[train]]
    frequences = Counter(mot for critique in listes for mot in critique)
    corpus = [mot for mot, _ in frequences.most_common(2000)]
    indices = {mot: i for i, mot in enumerate(corpus, start=1)}
    seq_train = [tokens_to_indices(t, indices) for t in listes]
    del listes
    seq_test = [tokens_to_indices(text_to_tokens(t), indices) for t in df.review.iloc[test]]
    longueurs = np.array([len(x) for x in seq_train])
    print("Entraînement / test :", len(train), len(test), "vocabulaire", len(corpus),
          "top 5", corpus[:5], "moyenne", longueurs.mean(), "médiane", np.median(longueurs),
          "plus de 150", np.sum(longueurs > 150), flush=True)
    fig, ax = plt.subplots()
    ax.hist(longueurs, bins=60)
    ax.axvline(150, color="darkred", label="Longueur retenue (150)")
    ax.set(xlabel="Nombre de tokens connus par critique", ylabel="Nombre de critiques")
    ax.legend()
    fig.tight_layout()
    fig.savefig(sortie / "histogramme.png")
    plt.close(fig)
    return corpus, (seq_train, seq_test), labels


class SentimentNet(nn.Module):
    """Entrée (batch, 150), sortie (batch,)."""
    def __init__(self, vocabulaire, caches=3, tous=False, lstm=False):
        super().__init__()
        self.embedding = nn.Embedding(vocabulaire + 1, 50, padding_idx=0)
        self.recurrent = (nn.LSTM if lstm else nn.RNN)(50, caches, batch_first=True)
        self.tous = tous
        self.dense = nn.Linear(caches * 150 if tous else caches, 1)
        self.activation = nn.Sigmoid()

    def forward(self, x):
        sequence, _ = self.recurrent(self.embedding(x))
        representation = sequence.flatten(1) if self.tous else sequence[:, -1, :]
        return self.activation(self.dense(representation)).squeeze(-1)


@contextmanager
def lignes_glove(fichier):
    if fichier.suffix.lower() == ".zip":
        with ZipFile(fichier) as archive:
            nom = next(n for n in archive.namelist() if n.endswith("glove.6B.50d.txt"))
            with archive.open(nom) as flux:
                yield flux
    else:
        with fichier.open("rb") as flux:
            yield flux


def charger_glove(modele, corpus, fichier):
    """Utiliser la moyenne des vecteurs des mots de même racine Porter."""
    indices = {mot: i for i, mot in enumerate(corpus, 1)}
    sommes = np.zeros((len(corpus) + 1, 50), dtype=np.float64)
    comptes = np.zeros(len(corpus) + 1, dtype=int)
    with lignes_glove(fichier) as flux:
        for ligne in flux:
            mot, valeurs = ligne.split(maxsplit=1)
            i = indices.get(STEM(mot.decode("utf-8")))
            if i is not None:
                sommes[i] += np.fromstring(valeurs, sep=" ")
                comptes[i] += 1
    connus = np.flatnonzero(comptes)
    with torch.no_grad():
        modele.embedding.weight[connus] = torch.tensor(
            sommes[connus] / comptes[connus, None], dtype=torch.float32)
    print(f"GloVe : {len(connus)}/{len(corpus)} racines initialisées par GloVe.", flush=True)


def passage(modele, chargeur, perte, appareil, optimiseur=None):
    """Somme des BCE individuelles et proportion de bonnes prédictions."""
    modele.train(optimiseur is not None)
    total, correct = 0., 0
    with torch.set_grad_enabled(optimiseur is not None):
        for x, y in chargeur:
            x, y = x.to(appareil), y.to(appareil)
            if optimiseur is not None:
                optimiseur.zero_grad()
            p = modele(x)
            cout = perte(p, y.float())
            if optimiseur is not None:
                cout.backward()
                optimiseur.step()
            total += cout.item() * y.numel()
            correct += ((p >= 0.5) == y).sum().item()
    return total, correct / len(chargeur.dataset)


def experience(nom, corpus, sequences, labels, args, journal, fichier_glove=None):
    torch.manual_seed(args.graine)
    caches = 32 if nom == "lstm32" else 3
    modele = SentimentNet(len(corpus), caches, nom == "tous", nom.startswith("lstm"))
    if nom == "glove":
        charger_glove(modele, corpus, fichier_glove)
    appareil = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modele.to(appareil)
    chargeurs = []
    for k, (seq, y) in enumerate(zip(sequences, labels)):
        # Un générateur indépendant pour chaque chargeur.
        ds = TensorDataset(pad_all(seq, garder_fin=nom == "fin"), y)
        chargeurs.append(DataLoader(ds, batch_size=64, shuffle=True,
                           generator=torch.Generator().manual_seed(args.graine + k)))
    optimiseur = torch.optim.Adam(modele.parameters())
    perte = nn.BCELoss()
    epochs = args.epochs if nom == "reference" else args.bonus_epochs
    for epoch in range(1, epochs + 1):
        debut = time.perf_counter()
        lt, at = passage(modele, chargeurs[0], perte, appareil, optimiseur)
        lv, av = passage(modele, chargeurs[1], perte, appareil)
        duree = time.perf_counter() - debut
        ligne = [nom, epoch, lt, at, lv, av, duree]
        with journal.open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(ligne)
        print(f"{nom} {epoch:02d}/{epochs} | train BCE totale {lt:.1f}, {at:.2%}"
              f" | test {lv:.1f}, {av:.2%} | {duree:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--glove", type=Path)
    parser.add_argument("--sortie", type=Path, default=Path(__file__).resolve().parent / "resultats_tp4")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--bonus-epochs", type=int, default=3)
    parser.add_argument("--graine", type=int, default=42)
    parser.add_argument("--experiences", nargs="+", default=["reference", "tous", "fin", "lstm3", "lstm32", "glove"],
                        choices=["reference", "tous", "fin", "lstm3", "lstm32", "glove"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    ressources = args.sortie / "ressources"
    ressources.mkdir(parents=True, exist_ok=True)
    nltk.data.path.insert(0, str(ressources))
    try:
        mots_vides()
    except LookupError:
        nltk.download("stopwords", download_dir=str(ressources), raise_on_error=True)
    for etape in range(1, 7):
        print(f"Étape de prétraitement {etape} :", text_to_tokens(EXEMPLE, etape))
    fichier = args.csv or obtenir(ressources / "IMDB.csv", IMDB_URL)
    corpus, seq, labels = preparer(fichier, args.sortie, args.graine)
    journal = args.sortie / "mesures.csv"
    with journal.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(["modele", "epoch", "bce_totale_train", "accuracy_train",
                                "bce_totale_test", "accuracy_test", "secondes"])
    for nom in args.experiences:
        glove = args.glove
        if nom == "glove" and glove is None:
            glove = obtenir(ressources / "glove.6B.zip", GLOVE_URL)
        experience(nom, corpus, seq, labels, args, journal, glove)


if __name__ == "__main__":
    main()
