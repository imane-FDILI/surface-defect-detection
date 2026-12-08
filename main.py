"""Détection de défauts sur surface industrielle - pipeline 100% cours M3510."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.preprocessing import charger_dataset, lisser
from src.contours import gradient, contours_binaires, FILTRES
from src.morphologie import seuillage_otsu, segmenter_defaut
from src.texture import descripteurs_glcm, NOMS
from src.classification import kmeans_classes, apparier, evaluer

images, labels, classes = charger_dataset("data", n_par_classe=60)
assert len(images) > 0, "Aucune image trouvée : vérifie data/<classe>/*.bmp"
print(f"{len(images)} images chargées, classes : {classes}")

# --- Jours 2-4 : figure de démonstration (1 image par classe) ---
fig, ax = plt.subplots(len(classes), 6, figsize=(16, 3 * len(classes)))
for k in range(len(classes)):
    img = images[labels.index(k)]
    lis = lisser(img)
    cont = contours_binaires(lis, "Sobel", seuil=0.2)
    seg = segmenter_defaut(lis, cont)
    otsu, t = seuillage_otsu(lis)
    panneaux = [(img, "Original"), (lis, "Lissée"),
                (gradient(lis, "Sobel"), "Gradient Sobel"),
                (cont, "Contours (seuil)"), (seg, "Morphologie"), (otsu, f"Otsu t={t:.0f}")]
    for j, (im, titre) in enumerate(panneaux):
        ax[k, j].imshow(im, cmap="gray"); ax[k, j].set_title(f"{classes[k]}\n{titre}", fontsize=8)
        ax[k, j].axis("off")
plt.tight_layout(); plt.savefig("results/pipeline.png", dpi=120)

# --- Jour 3 : comparaison Prewitt / Sobel / Roberts sur une rayure ---
img = lisser(images[labels.index(0)])
fig, ax = plt.subplots(1, 3, figsize=(10, 3.5))
for a, nom in zip(ax, FILTRES):
    a.imshow(contours_binaires(img, nom, 0.2), cmap="gray"); a.set_title(nom); a.axis("off")
plt.savefig("results/comparaison_filtres.png", dpi=120)

# --- Jours 4-5 : texture GLCM + k-moyennes ---
X = np.array([descripteurs_glcm(lisser(im)) for im in images])
print("Descripteurs moyens par classe :")
for k, c in enumerate(classes):
    print(f"  {c:12s}", dict(zip(NOMS, X[np.array(labels) == k].mean(0).round(3))))

clusters = kmeans_classes(X, len(classes))
pred = apparier(labels, clusters, len(classes))
conf, acc, pd, pfa = evaluer(labels, pred, len(classes), classe_defaut=0)
print("\nMatrice de confusion (lignes = vraies classes) :\n", conf)
print(f"Précision globale : {acc:.2%}")
print(f"Probabilité de détection ({classes[0]}) : {pd:.2%}")
print(f"Probabilité de fausse alarme : {pfa:.2%}")
