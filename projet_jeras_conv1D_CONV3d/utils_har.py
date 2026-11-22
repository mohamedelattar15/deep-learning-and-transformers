"""Utilitaires partagés (parties A et C) : chargement UCI HAR, split par sujet, normalisation."""
import os
import zipfile
import urllib.request

import numpy as np

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
SIGNALS = [f"{a}_{ax}" for a in ("body_acc", "body_gyro", "total_acc") for ax in "xyz"]  # 9 canaux
CLASSES = ["WALKING", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]


def load_har(root="data"):
    """Télécharge (si besoin) et charge UCI HAR.

    Retourne ((Xtr, ytr, subj_tr), (Xte, yte, subj_te)) avec X de forme (N, 128, 9) (channels_last),
    y dans 0..5 et subj = identifiant du sujet (1..30).
    """
    os.makedirs(root, exist_ok=True)
    d = os.path.join(root, "UCI HAR Dataset")
    if not os.path.isdir(d):
        z = os.path.join(root, "har.zip")
        urllib.request.urlretrieve(URL, z)
        with zipfile.ZipFile(z) as f:
            f.extractall(root)
        inner = os.path.join(root, "UCI HAR Dataset.zip")  # archive imbriquée
        if os.path.exists(inner):
            with zipfile.ZipFile(inner) as f:
                f.extractall(root)

    def split(s):
        X = np.stack(
            [np.loadtxt(f"{d}/{s}/Inertial Signals/{n}_{s}.txt") for n in SIGNALS], axis=-1
        ).astype("float32")  # (N, 128, 9)
        y = np.loadtxt(f"{d}/{s}/y_{s}.txt").astype(int) - 1  # classes 0..5
        subj = np.loadtxt(f"{d}/{s}/subject_{s}.txt").astype(int)
        return X, y, subj

    return split("train"), split("test")


def subject_split(subj, n_val=4, seed=42):
    """Met de côté n_val sujets entiers pour la validation (aucun sujet partagé avec l'apprentissage)."""
    rng = np.random.default_rng(seed)
    val_subjects = rng.choice(np.unique(subj), size=n_val, replace=False)
    is_va = np.isin(subj, val_subjects)
    return ~is_va, is_va, val_subjects


def fit_norm(X):
    """Statistiques par canal (à calculer UNIQUEMENT sur l'apprentissage)."""
    mu = X.mean(axis=(0, 1), keepdims=True)
    std = X.std(axis=(0, 1), keepdims=True) + 1e-8
    return mu, std


def apply_norm(X, mu, std):
    return ((X - mu) / std).astype("float32")
