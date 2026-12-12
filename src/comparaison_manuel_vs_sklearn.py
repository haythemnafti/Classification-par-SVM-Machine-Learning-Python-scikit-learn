"""
Comparaison : SVM codés à la main (svm_manuel.py) contre scikit-learn (SVC)
sur la base LFW — Haythem Nafti

Mêmes données, même séparation 75 % / 25 %, même PCA (150 composantes) que dans
le notebook principal. Le script affiche, pour chaque noyau :
  - la précision sur le test (version manuelle et version scikit-learn),
  - la précision sur l'apprentissage (pour vérifier si les classes sont
    presque séparables après la PCA, hypothèse avancée dans le rapport).

Remarque : le SVM manuel par sous-gradient est sensible à gamma quand le noyau
est presque constant. Le gamma du RBF manuel est donc choisi sur un sous-ensemble
de VALIDATION pris dans l'apprentissage (jamais sur le test).

Utilisation :  python src/comparaison_manuel_vs_sklearn.py
"""
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from svm_manuel import SVMLineaireManuel, SVMNoyauManuel

# --- Données et prétraitement (identiques au notebook) ----------------------
lfw = fetch_lfw_people(min_faces_per_person=70, resize=0.4)
X, y = lfw.data, lfw.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

pca = PCA(n_components=150, whiten=True, svd_solver="randomized", random_state=42)
pca.fit(X_train)
Xp_train, Xp_test = pca.transform(X_train), pca.transform(X_test)

# --- Choix de gamma pour le RBF manuel (validation, sans toucher au test) ----
Xa, Xv, ya, yv = train_test_split(Xp_train, y_train, test_size=0.2, random_state=0)
meilleur_gamma, meilleure_val = None, -1
for g in [0.0005, 0.001, 0.002, 0.005, 0.01]:
    acc_val = accuracy_score(yv, SVMNoyauManuel("rbf", C=10, gamma=g).fit(Xa, ya).predict(Xv))
    print(f"  validation RBF manuel gamma={g}: {acc_val*100:.1f} %")
    if acc_val > meilleure_val:
        meilleur_gamma, meilleure_val = g, acc_val
print(f"-> gamma retenu pour le RBF manuel : {meilleur_gamma}\n")

# --- Modèles : (manuel, scikit-learn) ---------------------------------------
modeles = {
    "Linéaire": (SVMLineaireManuel(C=0.01),
                 SVC(kernel="linear", C=0.01)),
    "Polynomial": (SVMNoyauManuel("poly", C=1, gamma=0.01, degree=2),
                   SVC(kernel="poly", C=1, gamma=0.01, degree=2, coef0=1)),
    "RBF": (SVMNoyauManuel("rbf", C=10, gamma=meilleur_gamma),
            SVC(kernel="rbf", C=10, gamma=0.0005)),
}

lignes = []
for nom, (manuel, sk) in modeles.items():
    manuel.fit(Xp_train, y_train)
    sk.fit(Xp_train, y_train)
    lignes.append({
        "Noyau": nom,
        "Manuel - test (%)": round(accuracy_score(y_test, manuel.predict(Xp_test)) * 100, 1),
        "scikit-learn - test (%)": round(accuracy_score(y_test, sk.predict(Xp_test)) * 100, 1),
        "scikit-learn - apprentissage (%)": round(accuracy_score(y_train, sk.predict(Xp_train)) * 100, 1),
    })

print(pd.DataFrame(lignes).to_string(index=False))
