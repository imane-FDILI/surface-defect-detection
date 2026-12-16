"""Interface Streamlit - SurfaceInspect : détection de défauts sur surface industrielle.

Lancer depuis la racine du projet :  streamlit run app.py
(Lance d'abord `python main.py` pour créer results/modele_svm.joblib.)
"""
import glob
import os

import altair as alt
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.preprocessing import charger_dataset, lisser, DOSSIER_TRAIN, DOSSIER_TEST
from src.contours import gradient, contours_binaires, FILTRES
from src.morphologie import seuillage_otsu, segmenter_defaut
from src.texture import descripteurs_texture, NOMS
from src.classification import svm

CHEMIN_MODELE = "results/modele_svm.joblib"

# Palette (inspirée des design systems React : zinc + un accent)
FOND, CARTE, BORD, BORD_FORT = "#09090B", "#111113", "#27272A", "#3F3F46"
TEXTE, MUET, ACCENT = "#FAFAFA", "#A1A1AA", "#F59E0B"
VERT, ROUGE = "#22C55E", "#EF4444"

DEFAUTS = {  # nom, couleur, description
    "scratches":       ("Rayures",            "#F87171", "Traces fines et allongées causées par frottement."),
    "inclusion":       ("Inclusion",          "#A78BFA", "Particules étrangères incrustées dans le métal."),
    "patches":         ("Taches",             "#FBBF24", "Zones sombres irrégulières en surface."),
    "crazing":         ("Craquelures",        "#22D3EE", "Réseau de fissures fines et ramifiées."),
    "pitted_surface":  ("Surface piquée",     "#FB923C", "Petits creux répartis sur la surface."),
    "rolled-in_scale": ("Calamine incrustée", "#34D399", "Oxyde écrasé dans le métal pendant le laminage."),
}
NOMS_GLCM = {"energie": "Énergie", "contraste": "Contraste", "correlation": "Corrélation",
             "homogeneite": "Homogénéité", "entropie": "Entropie"}


def fr(c):
    return DEFAUTS.get(c, (c, MUET, ""))[0]


def coul(c):
    return DEFAUTS.get(c, (c, MUET, ""))[1]


def desc_defaut(c):
    return DEFAUTS.get(c, (c, MUET, ""))[2]


st.set_page_config(page_title="SurfaceInspect", layout="wide", initial_sidebar_state="collapsed")

# =====================================================================
# Style global
# =====================================================================
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input, label, p, div {{
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
  -webkit-font-smoothing: antialiased;
}}
/* --- Masquer l'habillage Streamlit --- */
[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"], [data-testid="stToolbar"], [data-testid="stDecoration"],
#MainMenu, footer {{ display: none !important; }}
.block-container {{ padding: 0 2.5rem 3rem 2.5rem; max-width: 1360px; }}

/* --- Barre de navigation --- */
.navbar {{
  position: sticky; top: 0; z-index: 50; margin: 0 -2.5rem 28px -2.5rem; padding: 14px 2.5rem;
  display: flex; align-items: center; justify-content: space-between;
  background: rgba(9,9,11,.85); backdrop-filter: blur(8px); border-bottom: 1px solid {BORD};
}}
.brand {{ display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 15px; color: {TEXTE}; }}
.logo {{ width: 26px; height: 26px; border-radius: 6px; background: {ACCENT}; color: #111;
         display: grid; place-items: center; font-size: 12px; font-weight: 700; letter-spacing: -.02em; }}
.brand .sep {{ color: {BORD_FORT}; font-weight: 300; }}
.brand .proj {{ color: {MUET}; font-weight: 500; }}
.nav-right {{ display: flex; gap: 10px; align-items: center; }}
.badge {{ display: inline-flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 500; color: {MUET};
          border: 1px solid {BORD}; border-radius: 6px; padding: 4px 9px; background: {CARTE}; }}
.dot {{ width: 7px; height: 7px; border-radius: 50%; background: {VERT}; box-shadow: 0 0 0 3px {VERT}22; }}

/* --- En-tête de page --- */
.page-title {{ font-size: 28px !important; font-weight: 600 !important; letter-spacing: -.025em; color: {TEXTE}; margin: 8px 0 0 0 !important; padding: 0 !important; line-height: 1.25 !important; }}
.page-sub {{ color: {MUET}; font-size: 14px; margin: 6px 0 22px 0; max-width: 760px; line-height: 1.55; }}

/* --- Cartes de statistiques --- */
.stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 26px; }}
.stat {{ background: {CARTE}; border: 1px solid {BORD}; border-radius: 10px; padding: 16px 18px; }}
.stat .l {{ color: {MUET}; font-size: 13px; font-weight: 500; }}
.stat .v {{ color: {TEXTE}; font-size: 26px; font-weight: 600; letter-spacing: -.02em; margin-top: 6px; }}
.stat .s {{ color: {MUET}; font-size: 12px; margin-top: 2px; }}
.stat .s b {{ color: {VERT}; font-weight: 500; }}

/* --- Onglets façon navigation --- */
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {BORD}; }}
.stTabs [data-baseweb="tab"] {{ height: 40px; padding: 0 14px; font-size: 14px; font-weight: 500; color: {MUET}; background: transparent; }}
.stTabs [aria-selected="true"] {{ color: {TEXTE}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {TEXTE}; height: 2px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}
.stTabs [data-baseweb="tab-panel"] {{ padding-top: 22px; }}

/* --- Cartes (conteneurs avec key="card_...") --- */
[class*="st-key-card"] {{ background: {CARTE}; border: 1px solid {BORD} !important; border-radius: 12px;
                          padding: 20px 20px 18px 20px; }}
.c-title {{ font-size: 15px; font-weight: 600; color: {TEXTE}; letter-spacing: -.01em; }}
.c-sub {{ font-size: 13px; color: {MUET}; margin-top: 2px; margin-bottom: 6px; }}

/* --- Champs de formulaire --- */
label, [data-testid="stWidgetLabel"] p {{ font-size: 13px !important; font-weight: 500 !important; color: {MUET} !important; }}
div[data-baseweb="select"] > div {{ background: {FOND}; border-color: {BORD}; border-radius: 8px; min-height: 38px; font-size: 14px; }}
div[data-baseweb="select"] > div:hover {{ border-color: {BORD_FORT}; }}
[data-testid="stFileUploaderDropzone"] {{ background: {FOND}; border: 1px dashed {BORD_FORT}; border-radius: 10px; }}
[data-testid="stImage"] img {{ border-radius: 8px; border: 1px solid {BORD}; }}
[data-testid="stImageCaption"] {{ color: {MUET}; font-size: 12px; }}
details {{ border: 1px solid {BORD} !important; border-radius: 10px !important; background: {CARTE}; }}
details summary p {{ font-size: 14px; font-weight: 500; }}

/* --- Diagnostic --- */
.diag-l {{ font-size: 12px; font-weight: 500; color: {MUET}; text-transform: uppercase; letter-spacing: .06em; }}
.diag-n {{ font-size: 30px; font-weight: 600; letter-spacing: -.03em; margin: 6px 0 4px 0; display: flex; align-items: center; gap: 10px; }}
.diag-n .sw {{ width: 12px; height: 12px; border-radius: 3px; }}
.diag-d {{ color: {MUET}; font-size: 14px; }}
.tagok, .tagko {{ display: inline-block; margin-top: 14px; font-size: 12px; font-weight: 500; border-radius: 6px; padding: 4px 9px; }}
.tagok {{ color: {VERT}; background: {VERT}14; border: 1px solid {VERT}40; }}
.tagko {{ color: {ROUGE}; background: {ROUGE}14; border: 1px solid {ROUGE}40; }}

.rank {{ display: grid; grid-template-columns: 140px 1fr 44px; align-items: center; gap: 10px; margin: 7px 0; font-size: 13px; }}
.rank .n {{ color: {TEXTE}; }}
.rank .track {{ height: 6px; background: #1F1F23; border-radius: 99px; overflow: hidden; }}
.rank .fill {{ height: 100%; border-radius: 99px; }}
.rank .p {{ color: {MUET}; font-family: 'JetBrains Mono', monospace; font-size: 12px; text-align: right; }}

/* --- Tableau des descripteurs --- */
.kv {{ display: grid; grid-template-columns: repeat(5, 1fr); border: 1px solid {BORD}; border-radius: 10px; overflow: hidden; margin: 8px 0 14px 0; }}
.kv .cell {{ padding: 12px 14px; border-right: 1px solid {BORD}; }}
.kv .cell:last-child {{ border-right: none; }}
.kv .k {{ color: {MUET}; font-size: 12px; font-weight: 500; }}
.kv .v {{ color: {TEXTE}; font-size: 17px; font-family: 'JetBrains Mono', monospace; margin-top: 4px; }}

/* --- Étapes du pipeline --- */
.step {{ margin-top: -2px; }}
.step .i {{ font-family: 'JetBrains Mono', monospace; font-size: 11px; color: {ACCENT}; }}
.step .t {{ font-size: 13px; font-weight: 500; color: {TEXTE}; }}
.step .d {{ font-size: 12px; color: {MUET}; }}

/* --- Tableaux markdown --- */
.stMarkdown table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
.stMarkdown th {{ color: {MUET}; font-weight: 500; text-align: left; border-bottom: 1px solid {BORD}; padding: 8px 10px; }}
.stMarkdown td {{ border-bottom: 1px solid {BORD}; padding: 9px 10px; color: {TEXTE}; }}
.stMarkdown tr:last-child td {{ border-bottom: none; }}

.legend {{ display: flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 500; color: {TEXTE}; }}
.legend .sw {{ width: 10px; height: 10px; border-radius: 3px; }}
</style>
""", unsafe_allow_html=True)


# =====================================================================
# Outils
# =====================================================================
def titre_carte(titre, sous_titre=""):
    st.markdown(f'<div class="c-title">{titre}</div>' + (f'<div class="c-sub">{sous_titre}</div>' if sous_titre else ""),
                unsafe_allow_html=True)


def vers_affichage(m):
    m = m.astype(np.float32)
    return (m / (m.max() + 1e-9) * 255).astype(np.uint8)


def superposer(img, masque, rgb=(245, 158, 11)):
    base = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    calque = base.copy()
    calque[masque > 0] = rgb
    return cv2.addWeighted(base, 0.5, calque, 0.5, 0)


def graphe_sobre(chart, hauteur):
    return (chart.properties(height=hauteur)
            .configure(background="transparent", font="Inter")
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUET, titleColor=MUET, gridColor="#1F1F23", domainColor=BORD,
                            tickColor=BORD, labelFontSize=11, titleFontSize=11, titleFontWeight=500)
            .configure_legend(labelColor=TEXTE, labelFontSize=12, symbolType="square"))


# =====================================================================
# Modèle
# =====================================================================
@st.cache_resource(show_spinner="Chargement du modèle")
def charger_modele():
    if os.path.exists(CHEMIN_MODELE):
        try:
            return joblib.load(CHEMIN_MODELE)
        except Exception:
            pass  # autre version de scikit-learn : on réentraîne
    images, y, classes = charger_dataset(DOSSIER_TRAIN)
    modele = svm().fit(np.array([descripteurs_texture(im) for im in images]), y)
    img_t, y_t, _ = charger_dataset(DOSSIER_TEST)
    pred = modele.predict(np.array([descripteurs_texture(im) for im in img_t]))
    return {"modele": modele, "classes": classes, "precision": (pred == np.array(y_t)).mean(),
            "n_train": len(images), "n_test": len(img_t)}


if not os.path.isdir(DOSSIER_TRAIN):
    st.error(f"Dataset introuvable : {DOSSIER_TRAIN}. Lance l'application depuis la racine du projet.")
    st.stop()

M = charger_modele()
modele, classes = M["modele"], M["classes"]

# =====================================================================
# Barre de navigation + en-tête
# =====================================================================
st.markdown(f"""
<div class="navbar">
  <div class="brand"><div class="logo">SI</div>SurfaceInspect<span class="sep">/</span><span class="proj">NEU-DET</span></div>
  <div class="nav-right">
    <span class="badge">SVM · GLCM + LBP</span>
    <span class="badge"><span class="dot"></span>Modèle opérationnel</span>
  </div>
</div>
<h1 class="page-title">Détection de défauts sur surface industrielle</h1>
<p class="page-sub">Inspection automatique de bandes d'acier laminé à chaud. Le défaut est localisé par traitement
d'image puis identifié à partir de sa signature de texture.</p>
""", unsafe_allow_html=True)

pd_txt = f"{M['p_detection']:.0%}" if "p_detection" in M else "n/d"
pfa_txt = f"{M['p_fausse_alarme']:.1%}" if "p_fausse_alarme" in M else "n/d"
st.markdown(f"""
<div class="stats">
  <div class="stat"><div class="l">Précision globale</div><div class="v">{M['precision']:.1%}</div>
    <div class="s">sur {M.get('n_test', '')} images de test</div></div>
  <div class="stat"><div class="l">Taux de détection</div><div class="v">{pd_txt}</div>
    <div class="s">classe rayures</div></div>
  <div class="stat"><div class="l">Fausses alarmes</div><div class="v">{pfa_txt}</div>
    <div class="s">classe rayures</div></div>
  <div class="stat"><div class="l">Jeu d'entraînement</div><div class="v">{M.get('n_train', '')}</div>
    <div class="s">images, {len(classes)} classes</div></div>
</div>
""", unsafe_allow_html=True)

onglet_inspection, onglet_perf, onglet_methode = st.tabs(["Inspection", "Performances", "Méthode"])

# =====================================================================
# Inspection
# =====================================================================
with onglet_inspection:
    col_g, col_d = st.columns([1, 2.15], gap="medium")

    with col_g:
        with st.container(key="card_echantillon"):
            titre_carte("Échantillon", "Image du jeu de test ou fichier personnel.")
            source = st.segmented_control("Source", ["Jeu de test", "Importer"], default="Jeu de test",
                                          label_visibility="collapsed", width="stretch")
            img, vraie_classe = None, None
            if source == "Importer":
                fichier = st.file_uploader("Fichier image", type=["jpg", "jpeg", "png", "bmp"])
                if fichier is not None:
                    img = cv2.imdecode(np.frombuffer(fichier.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
            else:
                vraie_classe = st.selectbox("Classe", classes, format_func=fr)
                fichiers = sorted(glob.glob(os.path.join(DOSSIER_TEST, vraie_classe, "*.jpg")))
                if fichiers:
                    choix = st.selectbox("Fichier", fichiers, format_func=os.path.basename)
                    img = cv2.imread(choix, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (200, 200))
                st.image(img, width="stretch")

    with col_d:
        if img is None:
            with st.container(key="card_vide"):
                titre_carte("Aucune image", "Sélectionne un échantillon ou importe un fichier pour lancer l'inspection.")
        else:
            desc = descripteurs_texture(img).reshape(1, -1)
            classe_pred = classes[int(modele.predict(desc)[0])]

            d1, d2 = st.columns([1, 1.15], gap="medium")
            with d1:
                with st.container(key="card_diag", height="stretch"):
                    if vraie_classe is None:
                        tag = ""
                    elif vraie_classe == classe_pred:
                        tag = '<span class="tagok">Conforme à l\'annotation</span>'
                    else:
                        tag = f'<span class="tagko">Annotation : {fr(vraie_classe)}</span>'
                    st.markdown(f"""
                    <div class="diag-l">Défaut identifié</div>
                    <div class="diag-n" style="color:{TEXTE}"><span class="sw" style="background:{coul(classe_pred)}"></span>{fr(classe_pred)}</div>
                    <div class="diag-d">{desc_defaut(classe_pred)}</div>
                    {tag}""", unsafe_allow_html=True)

            with d2:
                with st.container(key="card_scores", height="stretch"):
                    titre_carte("Scores par classe", "Score de décision du SVM, normalisé.")
                    s = modele.decision_function(desc)[0]
                    s = (s - s.min()) / (s.max() - s.min() + 1e-9)
                    lignes = ""
                    for i in np.argsort(-s):
                        c = classes[i]
                        lignes += (f'<div class="rank"><span class="n">{fr(c)}</span>'
                                   f'<div class="track"><div class="fill" style="width:{s[i]*100:.0f}%;background:{coul(c)}"></div></div>'
                                   f'<span class="p">{s[i]:.2f}</span></div>')
                    st.markdown(lignes, unsafe_allow_html=True)

            with st.container(key="card_texture"):
                titre_carte("Signature de texture", "Descripteurs d'Haralick (GLCM) et histogramme des motifs binaires locaux (LBP).")
                cases = "".join(f'<div class="cell"><div class="k">{NOMS_GLCM.get(n, n)}</div><div class="v">{v:.3f}</div></div>'
                                for n, v in zip(NOMS, desc[0, :5]))
                st.markdown(f'<div class="kv">{cases}</div>', unsafe_allow_html=True)
                df_lbp = pd.DataFrame({"Motif": [f"P{i}" for i in range(10)], "Fréquence": desc[0, 5:]})
                lbp = alt.Chart(df_lbp).mark_bar(color=ACCENT, cornerRadiusTopLeft=3, cornerRadiusTopRight=3, size=26).encode(
                    x=alt.X("Motif:N", sort=None, title="Motif LBP uniforme", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Fréquence:Q", title=None, axis=alt.Axis(format=".2f", tickCount=4)),
                    tooltip=["Motif", alt.Tooltip("Fréquence:Q", format=".3f")])
                st.altair_chart(graphe_sobre(lbp, 150), width="stretch")

    if img is not None:
        with st.container(key="card_pipeline"):
            t1, t2, t3, t4 = st.columns([2.2, 1, 1.2, 1], vertical_alignment="bottom")
            with t1:
                titre_carte("Localisation du défaut", "Chaîne de traitement d'image appliquée à l'échantillon.")
            filtre = t2.selectbox("Filtre de gradient", list(FILTRES), index=list(FILTRES).index("Sobel"))
            seuil = t3.slider("Seuil des contours", 0.05, 0.6, 0.2, 0.01)
            lissage = t4.selectbox("Lissage", ["gauss", "median"],
                                   format_func=lambda m: "Gaussien" if m == "gauss" else "Médian")

            lis = lisser(img, lissage)
            cont = contours_binaires(lis, filtre, seuil=seuil)
            seg = segmenter_defaut(lis, cont)
            otsu, t = seuillage_otsu(lis)
            etapes = [
                (lis, "Lissage", "Gaussien 5×5" if lissage == "gauss" else "Médian 5×5"),
                (vers_affichage(gradient(lis, filtre)), "Gradient", f"Norme, filtre {filtre}"),
                (vers_affichage(cont), "Contours", f"Seuil {seuil:.2f}"),
                (vers_affichage(seg), "Morphologie", "Fermeture puis ouverture"),
                (vers_affichage(otsu), "Otsu", f"Seuil t = {t:.0f}"),
                (superposer(img, seg), "Résultat", "Zone défectueuse"),
            ]
            cols = st.columns(len(etapes), gap="small")
            for i, (col, (im, nom, detail)) in enumerate(zip(cols, etapes), start=1):
                col.image(im, width="stretch")
                col.markdown(f'<div class="step"><div class="i">{i:02d}</div><div class="t">{nom}</div>'
                             f'<div class="d">{detail}</div></div>', unsafe_allow_html=True)

        with st.expander("Comparaison des filtres Prewitt, Sobel et Roberts"):
            cols = st.columns(len(FILTRES))
            for col, nom in zip(cols, FILTRES):
                col.image(vers_affichage(contours_binaires(lis, nom, seuil)), caption=nom, width="stretch")

# =====================================================================
# Performances
# =====================================================================
with onglet_perf:
    if "comparaison" not in M:
        with st.container(key="card_perf_vide"):
            titre_carte("Résultats indisponibles", "Lance python main.py pour calculer la comparaison des méthodes.")
    else:
        p1, p2 = st.columns([1.2, 1], gap="medium")
        with p1:
            with st.container(key="card_comparaison"):
                titre_carte("Comparaison des méthodes", "Précision sur le jeu de test selon le modèle et les descripteurs.")
                df = pd.DataFrame([{"Modèle": m.split(" (")[0], "Descripteurs": j, "Précision": a * 100}
                                   for key, a in M["comparaison"].items() for m, j in [key.split("|")]])
                base = alt.Chart(df).encode(
                    x=alt.X("Modèle:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=12, labelColor=TEXTE)),
                    xOffset="Descripteurs:N",
                    y=alt.Y("Précision:Q", scale=alt.Scale(domain=[0, 100]), title="Précision (%)"),
                    color=alt.Color("Descripteurs:N", scale=alt.Scale(range=["#3F3F46", ACCENT]),
                                    legend=alt.Legend(orient="top", title=None)))
                barres = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34)
                textes = base.mark_text(dy=-8, color=TEXTE, fontSize=11, font="Inter").encode(
                    text=alt.Text("Précision:Q", format=".1f"))
                st.altair_chart(graphe_sobre(barres + textes, 340), width="stretch")

        with p2:
            with st.container(key="card_confusion"):
                titre_carte("Matrice de confusion", "Modèle retenu : SVM, descripteurs GLCM + LBP.")
                conf = M["confusion"]
                ordre = [fr(c) for c in classes]
                df_c = pd.DataFrame([{"Annotation": fr(classes[i]), "Prédiction": fr(classes[j]), "n": int(conf[i, j])}
                                     for i in range(len(classes)) for j in range(len(classes))])
                base = alt.Chart(df_c).encode(
                    x=alt.X("Prédiction:N", sort=ordre, title="Prédiction",
                            axis=alt.Axis(labelAngle=-35, labelOverlap=False, labelLimit=140)),
                    y=alt.Y("Annotation:N", sort=ordre, title="Annotation"))
                cases = base.mark_rect(cornerRadius=4, stroke=CARTE, strokeWidth=3).encode(
                    color=alt.Color("n:Q", scale=alt.Scale(range=["#18181B", ACCENT]), legend=None))
                nombres = base.mark_text(fontSize=12, font="Inter").encode(
                    text="n:Q", color=alt.condition(alt.datum.n > 30, alt.value("#111"), alt.value(MUET)))
                st.altair_chart(graphe_sobre(cases + nombres, 340), width="stretch")

        with st.container(key="card_tableau"):
            titre_carte("Synthèse", "Précision sur des images jamais vues pendant l'entraînement.")
            lignes = {}
            for key, a in M["comparaison"].items():
                m, j = key.split("|")
                lignes.setdefault(m, {})[j] = f"{a:.1%}"
            st.markdown("| Modèle | Type | GLCM | GLCM + LBP |\n|---|---|---|---|\n" + "\n".join(
                f"| {m.split(' (')[0]} | {'Non supervisé' if 'K-moy' in m else 'Supervisé'} | {v.get('GLCM', '')} | {v.get('GLCM + LBP', '')} |"
                for m, v in lignes.items()))

    if os.path.exists("results/pipeline.png"):
        with st.expander("Figure du rapport : pipeline appliqué à chaque classe"):
            st.image("results/pipeline.png", width="stretch")

# =====================================================================
# Méthode
# =====================================================================
with onglet_methode:
    m1, m2 = st.columns(2, gap="medium")
    with m1:
        with st.container(key="card_m1", height="stretch"):
            titre_carte("1. Localisation", "Traitement d'image classique.")
            st.markdown("""
| Étape | Méthode |
|---|---|
| Prétraitement | Niveaux de gris, 200×200, lissage gaussien |
| Contours | Gradient Sobel, Prewitt ou Roberts, puis seuil |
| Nettoyage | Morphologie : fermeture puis ouverture |
| Segmentation | Seuillage automatique d'Otsu |
""")
    with m2:
        with st.container(key="card_m2", height="stretch"):
            titre_carte("2. Identification", "Analyse de texture et apprentissage supervisé.")
            st.markdown("""
| Étape | Méthode |
|---|---|
| Texture globale | GLCM, 5 descripteurs d'Haralick |
| Texture locale | LBP uniforme, 8 voisins, 10 valeurs |
| Normalisation | StandardScaler |
| Classification | SVM à noyau gaussien (RBF) |
""")

    with st.container(key="card_classes"):
        titre_carte("Classes du dataset NEU-DET", "300 images par classe, 200×200 pixels, niveaux de gris.")
        cols = st.columns(3, gap="medium")
        for i, c in enumerate(classes):
            fichiers = sorted(glob.glob(os.path.join(DOSSIER_TEST, c, "*.jpg")))
            with cols[i % 3]:
                st.markdown(f'<div class="legend" style="margin-top:14px"><span class="sw" style="background:{coul(c)}"></span>{fr(c)}</div>'
                            f'<div class="c-sub">{desc_defaut(c)}</div>', unsafe_allow_html=True)
                if fichiers:
                    st.image([cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in fichiers[:3]], width=108)