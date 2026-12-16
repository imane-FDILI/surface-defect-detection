"""Jour 4-5 - Analyse de texture : matrice de cooccurrence (Haralick) + LBP."""
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src.preprocessing import lisser

ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]  # 0, 45, 90, 135 degrés
NOMS = ["energie", "contraste", "correlation", "homogeneite", "entropie"]

# LBP "uniforme" à 8 voisins sur un rayon 1 -> 10 motifs possibles (P + 2)
LBP_P, LBP_R = 8, 1
NOMS_LBP = [f"lbp_{i}" for i in range(LBP_P + 2)]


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


def descripteurs_lbp(img, P=LBP_P, R=LBP_R):
    """Histogramme normalisé des motifs binaires locaux (LBP uniformes).
    Chaque pixel est comparé à ses P voisins -> code binaire -> motif de micro-texture."""
    codes = local_binary_pattern(img, P, R, method="uniform")
    hist, _ = np.histogram(codes, bins=P + 2, range=(0, P + 2), density=True)
    return hist


def descripteurs_texture(img, avec_lbp=True):
    """Vecteur complet : 5 descripteurs GLCM (image lissée) + 10 bins LBP (image brute).
    Le LBP est calculé sans lissage car il décrit justement les micro-détails."""
    glcm = descripteurs_glcm(lisser(img))
    if not avec_lbp:
        return glcm
    return np.concatenate([glcm, descripteurs_lbp(img)])