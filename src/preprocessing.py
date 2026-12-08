"""Jour 2 - Chargement + prétraitement (chap. 2 : filtrage)."""
import glob, os
import cv2

CLASSES = ["scratches", "inclusion", "patches"]  # à adapter selon tes dossiers dans data/


def charger_dataset(dossier="data", classes=CLASSES, n_par_classe=60):
    """Retourne (images, labels, noms). Chaque classe = un sous-dossier de data/."""
    images, labels = [], []
    for k, c in enumerate(classes):
        fichiers = []
        for ext in ("bmp", "jpg", "jpeg", "png"):
            fichiers += glob.glob(os.path.join(dossier, c, f"*.{ext}"))
        for f in sorted(fichiers)[:n_par_classe]:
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
