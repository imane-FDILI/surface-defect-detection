"""Jour 5 - Classification : k-moyennes (non supervisé, chap. 6) vs SVM / Random Forest (supervisé)."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.optimize import linear_sum_assignment


# ---------- Non supervisé : k-moyennes ----------
class KMeansClassifieur:
    """K-moyennes entraîné sur le train, puis chaque cluster est associé à une classe
    par la méthode hongroise. N'utilise PAS les étiquettes pour former les groupes."""

    def __init__(self, k):
        self.k = k
        self.scaler = StandardScaler()
        self.km = KMeans(n_clusters=k, n_init=10, random_state=0)

    def fit(self, X, y):
        clusters = self.km.fit_predict(self.scaler.fit_transform(X))
        M = np.zeros((self.k, self.k), int)
        for l, c in zip(y, clusters):
            M[l, c] += 1
        lig, col = linear_sum_assignment(-M)
        self.corresp = {c: l for l, c in zip(lig, col)}
        return self

    def predict(self, X):
        clusters = self.km.predict(self.scaler.transform(X))
        return np.array([self.corresp[c] for c in clusters])


# ---------- Supervisé ----------
def svm():
    """SVM à noyau gaussien (RBF) sur descripteurs normalisés."""
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale", random_state=0))


def random_forest():
    return RandomForestClassifier(n_estimators=300, random_state=0)


MODELES = {
    "K-moyennes (non supervisé)": lambda k: KMeansClassifieur(k),
    "Random Forest": lambda k: random_forest(),
    "SVM (RBF)": lambda k: svm(),
}


# ---------- Évaluation ----------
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