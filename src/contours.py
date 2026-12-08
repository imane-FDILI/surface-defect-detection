"""Jour 3 - Détection de contours par gradient (chap. 3) : Prewitt, Sobel, Roberts."""
import numpy as np
import cv2

# Noyaux du cours
PREWITT_H = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], np.float32)
PREWITT_V = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
SOBEL_H = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], np.float32)
SOBEL_V = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
ROBERTS_H = np.array([[1, 0], [0, -1]], np.float32)
ROBERTS_V = np.array([[0, 1], [-1, 0]], np.float32)

FILTRES = {
    "Prewitt": (PREWITT_H, PREWITT_V),
    "Sobel": (SOBEL_H, SOBEL_V),
    "Roberts": (ROBERTS_H, ROBERTS_V),
}


def gradient(img, nom="Sobel"):
    """Norme du gradient G = sqrt(Gh^2 + Gv^2), normalisée entre 0 et 1."""
    h, v = FILTRES[nom]
    f = img.astype(np.float32) / 255.0
    gh = cv2.filter2D(f, -1, h)
    gv = cv2.filter2D(f, -1, v)
    g = np.sqrt(gh ** 2 + gv ** 2)
    return g / (g.max() + 1e-9)


def contours_binaires(img, nom="Sobel", seuil=0.2):
    """Seuillage de la norme du gradient : point contour si ||grad|| >= seuil."""
    return (gradient(img, nom) >= seuil).astype(np.uint8)
