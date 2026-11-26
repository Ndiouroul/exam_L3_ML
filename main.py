
import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
import joblib

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# --------------------------------------------------------------------------- #
# Configuration des 4 modèles (mêmes choix que dans les notebooks)
#   algo : "kmeans", "cah", ou "auto" (celui dont le silhouette score est le plus élevé)
#   normalize : True si le notebook applique sklearn.preprocessing.normalize
# --------------------------------------------------------------------------- #
DATASETS = {
    "Customer Segmentation (télécoms)": {
        "file": "Customer_dataset.csv",
        "model": "customer_segmentation.joblib",
        "drop": [],
        "normalize": True,
        "algo": "cah",
        "k": 2,
        "names": {0: "non fidèle", 1: "fidèle"},
        "sentence": "C'est un client {}",
        "what": "client",
        "info": "Segmentation des clients d'une entreprise de télécommunications (CAH, 2 classes).",
    },
    "Wheat Seeds (graines de blé)": {
        "file": "wheat_seeds_dataset.csv",
        "model": "wheat_seeds_segmentation.joblib",
        "drop": [],
        "normalize": False,
        "algo": "auto",
        "k": 4,
        "names": {},
        "sentence": "Classe prédite pour cette graine : {}",
        "what": "graine",
        "info": "Segmentation de graines de blé (Kmeans ou CAH selon le meilleur silhouette, 4 classes).",
    },
    "Wholesale customers (grossiste)": {
        "file": "Wholesale_customers_data.csv",
        "model": "wholesale_customers_segmentation.joblib",
        "drop": ["Channel", "Region"],
        "normalize": True,
        "algo": "kmeans",
        "k": 3,
        "names": {
            0: "Frais et surgelés (profil Horeca)",
            1: "Laitier, épicerie et entretien (profil Retail)",
            2: "Produits frais dominants (profil Horeca)",
        },
        "sentence": "Ce client est de type : {}",
        "what": "client",
        "info": "Segmentation des clients d'un grossiste selon leurs dépenses annuelles (Kmeans, 3 classes).",
    },
    "Facebook Live Sellers (publications)": {
        "file": "Live_20210128.csv",
        "model": "facebook_live_segmentation.joblib",
        "drop": ["status_id", "status_type", "status_published",
                 "Column1", "Column2", "Column3", "Column4", "num_reactions"],
        "normalize": True,
        "algo": "kmeans",
        "k": 4,
        "names": {
            0: "à engagement faible",
            1: "à engagement modéré (commentaires)",
            2: "sans réactions (quelques partages)",
            3: "virale (très forte interaction)",
        },
        "sentence": "Cette publication est : {}",
        "what": "publication",
        "info": "Segmentation de publications Facebook selon leur engagement (Kmeans, 4 classes).",
    },
}


# --------------------------------------------------------------------------- #
# Chargement des données
# --------------------------------------------------------------------------- #
def load_data(cfg):
    path = os.path.join(DATA_DIR, cfg["file"])
    if os.path.exists(path):
        raw = pd.read_csv(path)
    else:
        st.warning(f"Fichier `{cfg['file']}` introuvable dans le dossier `data/`. Téléversez-le :")
        up = st.file_uploader(f"Fichier {cfg['file']}", type="csv", key="up_" + cfg["file"])
        if up is None:
            st.stop()
        raw = pd.read_csv(up)
    raw = raw.dropna(axis=1, how="all")                 # colonnes entièrement vides
    df = raw.drop(columns=cfg["drop"], errors="ignore")  # variables écartées du clustering
    return df.dropna()


# --------------------------------------------------------------------------- #
# Entraînement (mis en cache : fait une seule fois par jeu de données)
# --------------------------------------------------------------------------- #
def prepare(values, use_normalize):
    values = np.asarray(values, dtype=float)
    return normalize(values) if use_normalize else values


def fit_partition(x, algo, k):
    if algo == "kmeans":
        model = KMeans(n_clusters=k, init="random", max_iter=500, n_init=10, random_state=0)
        return model.fit_predict(x)
    return AgglomerativeClustering(n_clusters=k, linkage="average").fit_predict(x)


@st.cache_resource(show_spinner="Chargement du modèle...")
def train(key, df, cfg):
    x = prepare(df.values, cfg["normalize"])
    algo, k = cfg["algo"], cfg["k"]
    scores = {}

    # 1) Modèle entraîné et sauvegardé par le notebook (dossier models/)
    modele = None
    chemin = os.path.join(MODELS_DIR, cfg["model"])
    if os.path.exists(chemin):
        try:
            charge = joblib.load(chemin)
            partition_chargee = np.asarray(charge.labels_)
            if len(partition_chargee) == len(x) and len(np.unique(partition_chargee)) == k:
                modele = charge
                partition = partition_chargee
                algo = "kmeans" if isinstance(charge, KMeans) else "cah"
                scores[algo] = silhouette_score(x, partition)
                source = "fichier models/" + cfg["model"]
        except Exception:
            modele = None

    # 2) Repli : entraînement direct (comportement initial)
    if modele is None:
        if algo == "auto":
            parts = {a: fit_partition(x, a, k) for a in ("kmeans", "cah")}
            scores = {a: silhouette_score(x, p) for a, p in parts.items()}
            algo = max(scores, key=scores.get)
            partition = parts[algo]
        else:
            partition = fit_partition(x, algo, k)
            scores[algo] = silhouette_score(x, partition)
        source = "entraînement direct (modèle sauvegardé indisponible)"

    classes = np.unique(partition)
    centroides = np.array([x[partition == c].mean(axis=0) for c in classes])
    pca = PCA(n_components=2).fit(x)
    proj = pd.DataFrame(pca.transform(x), columns=["PC1", "PC2"])
    return dict(algo=algo, classes=classes, centroides=centroides, partition=partition,
                silhouette=scores[algo], scores=scores, proj=proj, source=source,
                variance=float(pca.explained_variance_ratio_.sum() * 100))


def predict(model, cfg, valeurs):
    """Classe du centroïde le plus proche (même règle que dans les notebooks)."""
    x = prepare(np.array(valeurs, dtype=float).reshape(1, -1), cfg["normalize"])
    dist = cdist(x, model["centroides"])[0]
    return model["classes"][dist.argmin()], dist


def class_name(cfg, c):
    return cfg["names"].get(int(c), f"Classe {int(c)}")


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Segmentation : 4 modèles", page_icon="📊", layout="wide")
st.title("📊 Segmentation et prédiction : 4 modèles")

choix = st.sidebar.radio("Choisir le modèle", list(DATASETS))
cfg = DATASETS[choix]
st.sidebar.info(cfg["info"])

df = load_data(cfg)
model = train(choix, df, cfg)

st.header(choix)
tab_pred, tab_seg, tab_mod = st.tabs(["🔮 Prédiction", "📈 Segments", "⚙️ Modèle"])

# ---- Prédiction ----------------------------------------------------------- #
with tab_pred:
    st.write(f"Saisissez les caractéristiques d'une {cfg['what']} pour connaître sa classe.")
    exemple = st.selectbox(
        "Pré-remplir avec un exemple du jeu de données (facultatif)",
        ["Valeurs médianes"] + [f"{cfg['what'].capitalize()} {i + 1}" for i in range(3)],
        key="ex_" + choix,
    )
    if exemple == "Valeurs médianes":
        defaut = df.median()
    else:
        defaut = df.iloc[int(exemple.split()[-1]) - 1]

    valeurs = []
    colonnes = st.columns(3)
    for i, col in enumerate(df.columns):
        with colonnes[i % 3]:
            valeurs.append(st.number_input(col, value=float(defaut[col]),
                                           key=f"{choix}|{col}|{exemple}"))

    if st.button("Prédire la classe", type="primary", key="btn_" + choix):
        classe, dist = predict(model, cfg, valeurs)
        st.success(cfg["sentence"].format(class_name(cfg, classe)))
        st.caption(f"Classe {int(classe)}. Distance au centroïde de chaque classe :")
        st.dataframe(
            pd.DataFrame({"Classe": [class_name(cfg, c) for c in model["classes"]],
                          "Distance": np.round(dist, 4)}).set_index("Classe").T
        )

# ---- Segments ------------------------------------------------------------- #
with tab_seg:
    part = model["partition"]
    noms = [class_name(cfg, c) for c in part]
    c1, c2 = st.columns(2)
    effectifs = pd.Series(noms).value_counts()
    with c1:
        st.subheader("Effectifs par classe")
        fig = px.bar(x=effectifs.index, y=effectifs.values, color=effectifs.index, text_auto=True,
                     labels={"x": "Classe", "y": "Effectif"})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.subheader("Visualisation (ACP, 2 composantes)")
        fig = px.scatter(model["proj"], x="PC1", y="PC2", color=noms)
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Variance expliquée par les 2 composantes : {model['variance']:.2f} %")

    st.subheader("Profil moyen de chaque classe")
    profil = df.groupby(part).mean().round(2)
    profil.index = [class_name(cfg, c) for c in profil.index]
    st.dataframe(profil)

# ---- Modèle --------------------------------------------------------------- #
with tab_mod:
    algo = {"kmeans": "Kmeans", "cah": "CAH (liaison average)"}[model["algo"]]
    st.write(f"**Source du modèle :** {model['source']}")
    st.write(f"**Algorithme :** {algo}")
    st.write(f"**Nombre de classes :** {cfg['k']}")
    st.write(f"**Normalisation (`normalize`) :** {'oui' if cfg['normalize'] else 'non'}")
    st.write(f"**Indice de silhouette :** {model['silhouette']:.4f}")
    if len(model["scores"]) > 1:
        st.write("**Comparaison :** " + " | ".join(f"{a} : {s:.4f}" for a, s in model["scores"].items()))
    st.write(f"**Taille du jeu de données :** {df.shape[0]} lignes, {df.shape[1]} variables")
    st.write("**Variables utilisées :** " + ", ".join(f"`{c}`" for c in df.columns))
    st.write("Prédiction : une nouvelle observation reçoit la classe du **centroïde le plus proche**.")
