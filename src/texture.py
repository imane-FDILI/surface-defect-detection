"""Jour 4-5 - Analyse de texture par matrice de cooccurrence (chap. 6, Haralick)."""
import numpy as np
from skimage.feature import graycomatrix, graycoprops

ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]  # 0, 45, 90, 135 degrés
NOMS = ["energie", "contraste", "correlation", "homogeneite", "entropie"]


def descripteurs_glcm(img, niveaux=32, distance=1):
    """Vecteur [énergie, contraste, corrélation, homogénéité, entropie]
    moyenné sur les 4 directions."""
    q = (img.astype(np.float32) / 256 * niveaux).astype(np.uint8)  # quantification
    P = graycomatrix(q, [distance], ANGLES, levels=niveaux, symmetric=True, normed=True)
    energie = graycoprops(P, "ASM").mean()
    contraste = graycoprops(P, "contrast").mean()
    correlation = graycoprops(P, "correlation").mean()
    homogeneite = graycoprops(P, "homogeneity").mean()
    p = P[:, :, 0, :]
    entropie = np.mean([-np.sum(m[m > 0] * np.log2(m[m > 0])) for m in np.moveaxis(p, 2, 0)])
    return np.array([energie, contraste, correlation, homogeneite, entropie])
