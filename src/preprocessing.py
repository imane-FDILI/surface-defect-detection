"""Jour 2 - Chargement + prétraitement (chap. 2 : filtrage)."""
import glob, os
import cv2

# Les 6 classes du dataset NEU-DET (scratches en premier = classe "défaut" de référence)
CLASSES = ["scratches", "inclusion", "patches", "crazing", "pitted_surface", "rolled-in_scale"]

DOSSIER_TRAIN = "NEU-DET/train/images"
DOSSIER_TEST = "NEU-DET/validation/images"


def charger_dataset(dossier=DOSSIER_TRAIN, classes=CLASSES, n_par_classe=None):
    """Retourne (images, labels, noms). Chaque classe = un sous-dossier de `dossier`.
    n_par_classe=None -> toutes les images de chaque classe."""
    images, labels = [], []
    for k, c in enumerate(classes):
        fichiers = []
        for ext in ("bmp", "jpg", "jpeg", "png"):
            fichiers += glob.glob(os.path.join(dossier, c, f"*.{ext}"))
        fichiers = sorted(fichiers)
        if n_par_classe is not None:
            fichiers = fichiers[:n_par_classe]
        for f in fichiers:
            img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)  # niveaux de gris
            if img is not None:
                images.append(cv2.resize(img, (200, 200)))
                labels.append(k)
    return images, labels, classes


def lisser(img, methode="gauss"):
    """Lissage avant détection de contours (étape 1 du chap. 3)."""
    if methode == "median":
        return cv2.medianBlur(img, 5)
    return cv2.GaussianBlur(img, (5, 5), 1.0)