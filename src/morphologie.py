"""Jour 4 - Seuillage (chap. 3) + morphologie mathématique (chap. 4)."""
import numpy as np
import cv2
from skimage.filters import threshold_otsu


def seuillage_otsu(img):
    """Seuillage global d'Otsu. Retourne le masque binaire (0/1)."""
    t = threshold_otsu(img)
    return (img > t).astype(np.uint8), t


def ouverture(masque, taille=3):
    """Ouverture = érosion puis dilatation : supprime le bruit."""
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (taille, taille))
    return cv2.morphologyEx(masque, cv2.MORPH_OPEN, se)


def fermeture(masque, taille=5):
    """Fermeture = dilatation puis érosion : rebouche les trous."""
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (taille, taille))
    return cv2.morphologyEx(masque, cv2.MORPH_CLOSE, se)


def segmenter_defaut(contours):
    """Défaut = contours (gradient) nettoyés par une fermeture 5x5 (boucher les trous)
    puis une ouverture 3x3 (supprimer le bruit)."""
    m = fermeture(contours, taille=5)
    m = ouverture(m, taille=3)
    return m
