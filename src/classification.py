"""Jour 5 - Regroupement par k-moyennes (chap. 6) + évaluation."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment


def kmeans_classes(X, k):
    Xn = StandardScaler().fit_transform(X)
    return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Xn)


def apparier(labels, clusters, k):
    """Associe chaque cluster à la classe la plus cohérente (méthode hongroise)."""
    M = np.zeros((k, k), int)
    for l, c in zip(labels, clusters):
        M[l, c] += 1
    lig, col = linear_sum_assignment(-M)
    corresp = {c: l for l, c in zip(lig, col)}
    return np.array([corresp[c] for c in clusters])


def evaluer(labels, pred, k, classe_defaut=0):
    labels, pred = np.array(labels), np.array(pred)
    conf = np.zeros((k, k), int)
    for l, p in zip(labels, pred):
        conf[l, p] += 1
    precision_globale = (labels == pred).mean()
    # Comme dans l'exercice du cours : détection / fausses alarmes pour la classe "défaut"
    p_detection = ((pred == classe_defaut) & (labels == classe_defaut)).sum() / max((labels == classe_defaut).sum(), 1)
    p_fausse_alarme = ((pred == classe_defaut) & (labels != classe_defaut)).sum() / max((labels != classe_defaut).sum(), 1)
    return conf, precision_globale, p_detection, p_fausse_alarme
