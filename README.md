# Travaux pratiques de deep learning

| TP | Sujet | Script |
| --- | --- | --- |
| [TP2](TP2) | Reconnaissance des chiffres MNIST avec un réseau dense PyTorch | [classification_mnist_reseau_dense.py](TP2/classification_mnist_reseau_dense.py) |
| [TP3](TP3) | Classification d’images avec un CNN et ResNet-50 | [classification_images_cnn_resnet.py](TP3/classification_images_cnn_resnet.py) |
| [TP4](TP4) | Analyse de sentiments sur les avis IMDb avec des LSTM et GloVe | [analyse_sentiments_imdb_lstm.py](TP4/analyse_sentiments_imdb_lstm.py) |

Les énoncés sont dans leurs dossiers respectifs. Le TP3 inclut le jeu d’images et les [résultats d’entraînement](TP3/resultats).

## Lancer les scripts

Installer les dépendances avec `pip install torch torchvision matplotlib nltk numpy pandas`, puis lancer depuis la racine du dépôt.

```sh
python TP2/classification_mnist_reseau_dense.py
python TP3/classification_images_cnn_resnet.py
python TP4/analyse_sentiments_imdb_lstm.py
```

Le TP2 télécharge MNIST au premier lancement. Le TP3 utilise l’archive incluse et télécharge les poids de ResNet-50. Le TP4 peut télécharger IMDb et GloVe, ou utiliser des fichiers fournis avec `--csv` et `--glove`.
