
# Détection de défauts sur surface industrielle


Objectif : identifier des rayures et d'autres défauts sur des images de surfaces d'acier, à partir d'une analyse de texture.

## Dataset

NEU-DET (Northeastern University) : images de bandes d'acier laminé à chaud, 200×200 pixels, niveaux de gris, 6 classes de défauts :

- scratches (rayures)
- inclusion
- patches (taches)
- crazing (craquelures)
- pitted_surface (surface piquée)
- rolled-in_scale (calamine incrustée)

Répartition utilisée : 1440 images d'entraînement (`NEU-DET/train`) et 360 images de test (`NEU-DET/validation`).

## Méthode

1. Prétraitement : conversion en niveaux de gris, lissage gaussien.
2. Localisation du défaut : gradient (Sobel, Prewitt ou Roberts), seuillage des contours, morphologie (fermeture puis ouverture), seuillage d'Otsu.
3. Analyse de texture : 5 descripteurs d'Haralick calculés sur la matrice de cooccurrence (énergie, contraste, corrélation, homogénéité, entropie) et histogramme LBP (10 valeurs).
4. Classification : SVM à noyau gaussien, comparé aux k-moyennes vues en cours.

## Résultats (images de test)

| Classifieur | Précision |
|---|---|
| K-moyennes | 70,0 % |
| SVM | 98,3 % |

Pour la classe rayures : taux de détection 100 %, taux de fausse alarme 1,3 %.

Les figures sont dans le dossier `results/` (pipeline, comparaison des filtres, matrice de confusion).

## Organisation du code

```
src/preprocessing.py   chargement des images et lissage
src/contours.py        gradient et contours (Sobel, Prewitt, Roberts)
src/morphologie.py     morphologie et seuillage d'Otsu
src/texture.py         descripteurs GLCM et LBP
src/classification.py  k-moyennes, SVM et évaluation
main.py                entraînement, évaluation et figures
app.py                 interface Streamlit
```

## Lancer le projet

```bash
pip install -r requirements.txt
python main.py
streamlit run app.py
```

`main.py` doit être lancé avant l'interface : il crée le modèle (`results/modele_svm.joblib`) et les figures.
