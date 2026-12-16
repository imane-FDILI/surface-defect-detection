"""Détection de défauts sur surface industrielle - analyse de texture + classification.

1. Pipeline de traitement d'image (lissage, gradient, morphologie, Otsu) -> results/pipeline.png
2. Comparaison des filtres Prewitt / Sobel / Roberts                     -> results/comparaison_filtres.png
3. Descripteurs de texture GLCM + LBP, comparaison k-moyennes / RF / SVM  -> results/comparaison_modeles.png
4. Matrice de confusion du meilleur modèle                                -> results/matrice_confusion.png
5. Sauvegarde du modèle SVM                                               -> results/modele_svm.joblib
"""
import os
import time

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.preprocessing import charger_dataset, lisser, DOSSIER_TRAIN, DOSSIER_TEST
from src.contours import gradient, contours_binaires, FILTRES
from src.morphologie import seuillage_otsu, segmenter_defaut
from src.texture import descripteurs_texture, NOMS
from src.classification import MODELES, evaluer, svm

os.makedirs("results", exist_ok=True)

# ---------- Chargement : train et test SÉPARÉS ----------
img_train, y_train, classes = charger_dataset(DOSSIER_TRAIN)
img_test, y_test, _ = charger_dataset(DOSSIER_TEST)
assert img_train and img_test, f"Aucune image trouvée : vérifie {DOSSIER_TRAIN}/<classe>/*.jpg"
y_train, y_test = np.array(y_train), np.array(y_test)
k = len(classes)
print(f"Train : {len(img_train)} images | Test : {len(img_test)} images | Classes : {classes}")

# ---------- 1. Pipeline de traitement d'image (1 image par classe) ----------
fig, ax = plt.subplots(k, 6, figsize=(16, 3 * k))
for c in range(k):
    img = img_train[list(y_train).index(c)]
    lis = lisser(img)
    cont = contours_binaires(lis, "Sobel", seuil=0.2)
    seg = segmenter_defaut(lis, cont)
    otsu, t = seuillage_otsu(lis)
    panneaux = [(img, "Original"), (lis, "Lissée"),
                (gradient(lis, "Sobel"), "Gradient Sobel"),
                (cont, "Contours (seuil)"), (seg, "Morphologie"), (otsu, f"Otsu t={t:.0f}")]
    for j, (im, titre) in enumerate(panneaux):
        ax[c, j].imshow(im, cmap="gray"); ax[c, j].set_title(f"{classes[c]}\n{titre}", fontsize=8)
        ax[c, j].axis("off")
plt.tight_layout(); plt.savefig("results/pipeline.png", dpi=110); plt.close()

# ---------- 2. Comparaison Prewitt / Sobel / Roberts sur une rayure ----------
img = lisser(img_train[list(y_train).index(0)])
fig, ax = plt.subplots(1, 3, figsize=(10, 3.5))
for a, nom in zip(ax, FILTRES):
    a.imshow(contours_binaires(img, nom, 0.2), cmap="gray"); a.set_title(nom); a.axis("off")
plt.savefig("results/comparaison_filtres.png", dpi=120); plt.close()

# ---------- 3. Descripteurs de texture ----------
t0 = time.time()
X_train = np.array([descripteurs_texture(im) for im in img_train])
X_test = np.array([descripteurs_texture(im) for im in img_test])
print(f"Descripteurs calculés en {time.time() - t0:.1f} s ({X_train.shape[1]} par image : 5 GLCM + 10 LBP)")

print("\nDescripteurs GLCM moyens par classe :")
for c, nom in enumerate(classes):
    moy = X_train[y_train == c, :5].mean(0)
    print(f"  {nom:16s}", "  ".join(f"{n}={v:.3f}" for n, v in zip(NOMS, moy)))

# ---------- 4. Comparaison des modèles (GLCM seule vs GLCM + LBP) ----------
jeux = {"GLCM": slice(0, 5), "GLCM + LBP": slice(0, None)}
resultats = {}
print("\nPrécision sur le jeu de TEST (images jamais vues) :")
print(f"  {'Modèle':28s}" + "".join(f"{j:>14s}" for j in jeux))
for nom_m, fabrique in MODELES.items():
    ligne = []
    for nom_j, cols in jeux.items():
        modele = fabrique(k).fit(X_train[:, cols], y_train)
        acc = (modele.predict(X_test[:, cols]) == y_test).mean()
        resultats[(nom_m, nom_j)] = acc
        ligne.append(acc)
    print(f"  {nom_m:28s}" + "".join(f"{a:>14.1%}" for a in ligne))

fig, ax = plt.subplots(figsize=(8, 4))
largeur = 0.35
x = np.arange(len(MODELES))
for i, nom_j in enumerate(jeux):
    vals = [resultats[(m, nom_j)] * 100 for m in MODELES]
    barres = ax.bar(x + (i - 0.5) * largeur, vals, largeur, label=nom_j)
    ax.bar_label(barres, fmt="%.1f%%", fontsize=8)
ax.set_xticks(x, list(MODELES)); ax.set_ylabel("Précision test (%)"); ax.set_ylim(0, 105)
ax.set_title(f"Comparaison des méthodes — NEU-DET, {k} classes"); ax.legend()
plt.tight_layout(); plt.savefig("results/comparaison_modeles.png", dpi=120); plt.close()

# ---------- 5. Meilleur modèle : SVM + GLCM + LBP ----------
modele = svm().fit(X_train, y_train)
pred = modele.predict(X_test)
conf, acc, pd, pfa = evaluer(y_test, pred, k, classe_defaut=0)
print(f"\n=== Modèle retenu : SVM + GLCM + LBP ===")
print("Matrice de confusion (lignes = vraies classes) :\n", conf)
print(f"Précision globale : {acc:.2%}")
print(f"Probabilité de détection ({classes[0]}) : {pd:.2%}")
print(f"Probabilité de fausse alarme : {pfa:.2%}")

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.imshow(conf, cmap="Blues")
for i in range(k):
    for j in range(k):
        ax.text(j, i, conf[i, j], ha="center", va="center",
                color="white" if conf[i, j] > conf.max() / 2 else "black")
ax.set_xticks(range(k), classes, rotation=45, ha="right"); ax.set_yticks(range(k), classes)
ax.set_xlabel("Classe prédite"); ax.set_ylabel("Vraie classe")
ax.set_title(f"SVM + GLCM + LBP — précision {acc:.1%}")
plt.tight_layout(); plt.savefig("results/matrice_confusion.png", dpi=120); plt.close()

joblib.dump({"modele": modele, "classes": classes, "precision": acc,
             "p_detection": pd, "p_fausse_alarme": pfa, "confusion": conf,
             "comparaison": {f"{m}|{j}": float(a) for (m, j), a in resultats.items()},
             "n_train": len(img_train), "n_test": len(img_test)},
            "results/modele_svm.joblib")
print("\nModèle sauvegardé dans results/modele_svm.joblib — figures dans results/")