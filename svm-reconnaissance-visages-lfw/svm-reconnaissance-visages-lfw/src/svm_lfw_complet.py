# SVM pour la reconnaissance de visages (base LFW) - Haythem Nafti
# Version script du notebook. Dans Colab : copier tout le code dans une cellule et l'exécuter.
from IPython.display import display

# # SVM pour la reconnaissance de visages (base LFW)
#
# **Auteur :** Haythem Nafti — 3ème année Génie Électrique
# **Sujet :** Machines à vecteurs de support (SVM) pour la reconnaissance de visages
#
# **Comment utiliser ce notebook :** cliquer sur **Exécution → Tout exécuter**. Aucune installation n'est nécessaire.
# La base LFW est téléchargée automatiquement (connexion internet requise, environ 1 minute).
#
# **Plan du notebook**
# 1. Chargement des données (LFW)
# 2. Séparation apprentissage / test et réduction par PCA
# 3. SVM linéaire codé à la main (marge maximale)
# 4. SVM avec trois noyaux (linéaire, polynomial, RBF)
# 5. Résultats : précision, matrices de confusion
# 6. Faux positifs et faux négatifs
# 7. Exemples mal classés pour chaque noyau
# 8. Frontière de décision (visualisation 2D)
# 9. Conclusion

# ## 0. Imports

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

np.random.seed(42)

# ## 1. Chargement des données (LFW)
#
# On garde les personnes qui ont au moins 70 photos. Chaque photo est réduite à 50×37 pixels, soit **1850 pixels** par image.

lfw = fetch_lfw_people(min_faces_per_person=70, resize=0.4)

n_images, h, w = lfw.images.shape
X = lfw.data                 # une ligne = une photo aplatie (1850 pixels)
y = lfw.target               # numéro de la personne
noms = lfw.target_names      # noms des personnes

print("Nombre d'images    :", n_images)
print("Pixels par image   :", X.shape[1], f"({h}x{w})")
print("Nombre de personnes:", len(noms))
print()
print(pd.Series([noms[i] for i in y]).value_counts().to_string())

# Exemples de photos
fig, axes = plt.subplots(2, 6, figsize=(12, 4.5))
for ax, i in zip(axes.ravel(), range(12)):
    ax.imshow(lfw.images[i], cmap="gray")
    ax.set_title(noms[y[i]], fontsize=9)
    ax.axis("off")
plt.suptitle("Exemples de la base LFW")
plt.tight_layout()
plt.show()

# ## 2. Séparation apprentissage / test et PCA
#
# - 75 % des photos pour apprendre, 25 % pour tester.
# - La **PCA** réduit chaque photo de 1850 pixels à **150 nombres** (calcul plus rapide, moins de bruit).
# - La PCA est apprise **uniquement sur les photos d'apprentissage**, pour ne pas tricher avec le test.

X_train, X_test, y_train, y_test, img_train, img_test = train_test_split(
    X, y, lfw.images, test_size=0.25, random_state=42)

pca = PCA(n_components=150, whiten=True, svd_solver="randomized", random_state=42)
pca.fit(X_train)
Xp_train = pca.transform(X_train)
Xp_test = pca.transform(X_test)

print("Apprentissage :", X_train.shape[0], "photos")
print("Test          :", X_test.shape[0], "photos")
print("Après PCA     :", Xp_train.shape[1], "nombres par photo (au lieu de", X.shape[1], ")")
print(f"Variance conservée : {pca.explained_variance_ratio_.sum()*100:.1f} %")

# ## 3. SVM linéaire codé à la main (marge maximale)
#
# On minimise le problème de la **marge souple** :
#
# $$\min_{w,b}\ \tfrac12\|w\|^2 + C\sum_i \max\bigl(0,\ 1 - y_i (w\cdot x_i + b)\bigr)$$
#
# - Le terme $\tfrac12\|w\|^2$ maximise la marge (la marge vaut $2/\|w\|$).
# - Le terme avec $C$ pénalise les points mal placés (variables $\xi_i$).
# - Un SVM sépare seulement 2 classes : pour 7 personnes, on entraîne **7 classifieurs « une personne contre toutes les autres »** et on garde celui qui donne le score le plus élevé.
# - Optimisation par descente de sous-gradient.

class SVMLineaireManuel:
    """SVM linéaire à marge souple, multi-classe (une-contre-toutes),
    entraîné par descente de sous-gradient sur la perte hinge."""

    def __init__(self, C=0.01, lr=0.05, n_iter=1500):
        self.C, self.lr, self.n_iter = C, lr, n_iter

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n, d = X.shape
        K = len(self.classes_)
        # Y[i, k] = +1 si la photo i est de la personne k, sinon -1
        Y = -np.ones((n, K))
        Y[np.arange(n), np.searchsorted(self.classes_, y)] = 1
        self.W = np.zeros((d, K))
        self.b = np.zeros(K)
        for t in range(1, self.n_iter + 1):
            marges = Y * (X @ self.W + self.b)          # y_i (w.x_i + b)
            viol = (marges < 1) * Y                      # points qui violent la marge
            grad_W = self.W - self.C * (X.T @ viol)      # gradient de 1/2||w||^2 + C*hinge
            grad_b = -self.C * viol.sum(axis=0)
            pas = self.lr / np.sqrt(t)
            self.W -= pas * grad_W
            self.b -= pas * grad_b
        return self

    def predict(self, X):
        scores = X @ self.W + self.b
        return self.classes_[np.argmax(scores, axis=1)]


svm_main = SVMLineaireManuel(C=0.01).fit(Xp_train, y_train)
y_pred_main = svm_main.predict(Xp_test)
acc_main = accuracy_score(y_test, y_pred_main)
print(f"SVM linéaire codé à la main : précision = {acc_main*100:.1f} %")

# ## 4. SVM avec trois noyaux (scikit-learn)
#
# L'**astuce du noyau** remplace le produit scalaire $x\cdot x'$ par une fonction $K(x,x')$ :
#
# | Noyau | Formule | Paramètres |
# |---|---|---|
# | Linéaire | $K(x,x') = x\cdot x'$ | C = 0,01 |
# | Polynomial | $K(x,x') = (\gamma\, x\cdot x' + 1)^d$ | C = 1, γ = 0,01, d = 2 |
# | RBF | $K(x,x') = \exp(-\gamma\|x-x'\|^2)$ | C = 10, γ = 0,0005 |

modeles = {
    "Linéaire":   SVC(kernel="linear", C=0.01),
    "Polynomial": SVC(kernel="poly", C=1, gamma=0.01, degree=2, coef0=1),
    "RBF":        SVC(kernel="rbf", C=10, gamma=0.0005),
}
parametres = {
    "Linéaire":   "C=0,01",
    "Polynomial": "C=1, γ=0,01, d=2",
    "RBF":        "C=10, γ=0,0005",
}

resultats = {}
for nom, modele in modeles.items():
    modele.fit(Xp_train, y_train)
    y_pred = modele.predict(Xp_test)
    resultats[nom] = {
        "y_pred": y_pred,
        "acc": accuracy_score(y_test, y_pred),
        "cm": confusion_matrix(y_test, y_pred),
        "erreurs": int((y_pred != y_test).sum()),
    }
    print(f"{nom:<11}: précision = {resultats[nom]['acc']*100:.1f} %  ({resultats[nom]['erreurs']} erreurs sur {len(y_test)})")

# ## 5. Résultats : précision par noyau

tableau = pd.DataFrame({
    "Noyau": list(resultats),
    "Paramètres": [parametres[n] for n in resultats],
    "Précision (%)": [round(r["acc"] * 100, 1) for r in resultats.values()],
    "Erreurs": [r["erreurs"] for r in resultats.values()],
})
display(tableau)

meilleur = max(resultats, key=lambda n: resultats[n]["acc"])
print(f"\nMeilleur noyau : {meilleur} ({resultats[meilleur]['acc']*100:.1f} %)")
print(f"Vérification : SVM linéaire codé à la main = {acc_main*100:.1f} %  "
      f"contre {resultats['Linéaire']['acc']*100:.1f} % avec scikit-learn")

couleurs = ["#17BEBB", "#6C5CE7", "#E4572E"]
plt.figure(figsize=(6, 4))
barres = plt.bar(tableau["Noyau"], tableau["Précision (%)"], color=couleurs)
plt.bar_label(barres, fmt="%.1f %%")
plt.ylim(0, 100)
plt.ylabel("Précision (%)")
plt.title("Précision par noyau (base de test)")
plt.show()

# ### Matrices de confusion
#
# Chaque **ligne** est la vraie personne, chaque **colonne** est la réponse de l'ordinateur.
# La diagonale montre les bonnes réponses, le reste montre les erreurs.

fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))
for ax, (nom, r) in zip(axes, resultats.items()):
    cm = r["cm"]
    ax.imshow(cm, cmap="Blues")
    ax.set_title(f"{nom} : {r['acc']*100:.1f} %")
    ax.set_xticks(range(len(noms)))
    ax.set_yticks(range(len(noms)))
    ax.set_xticklabels(noms, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(noms, fontsize=8)
    ax.set_xlabel("Réponse de l'ordinateur")
    ax.set_ylabel("Vraie personne")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
plt.tight_layout()
plt.show()

# ## 6. Faux positifs et faux négatifs
#
# - **Faux positif (FP)** : l'ordinateur répond « personne X » alors que ce n'est pas X.
# - **Faux négatif (FN)** : la photo est de X, mais l'ordinateur ne répond pas X.
#
# Pour chaque personne : FP = somme de la colonne − diagonale ; FN = somme de la ligne − diagonale.

def fp_fn(cm):
    diag = np.diag(cm)
    fp = cm.sum(axis=0) - diag
    fn = cm.sum(axis=1) - diag
    return fp, fn

for nom, r in resultats.items():
    fp, fn = fp_fn(r["cm"])
    print(f"--- {nom} ---")
    display(pd.DataFrame({"Personne": noms, "Faux positifs": fp, "Faux négatifs": fn}).set_index("Personne").T)

# Graphique pour le meilleur noyau
fp, fn = fp_fn(resultats[meilleur]["cm"])
x = np.arange(len(noms))
plt.figure(figsize=(9, 4))
plt.bar(x - 0.2, fp, width=0.4, label="Faux positifs", color="#E4572E")
plt.bar(x + 0.2, fn, width=0.4, label="Faux négatifs", color="#14213D")
plt.xticks(x, noms, rotation=30, ha="right")
plt.title(f"Erreurs par personne : noyau {meilleur}")
plt.legend()
plt.tight_layout()
plt.show()

# ## 7. Exemples mal classés pour chaque noyau
#
# Titre de chaque image : **vraie personne → réponse de l'ordinateur**.

def montrer_erreurs(nom, n_max=8):
    y_pred = resultats[nom]["y_pred"]
    idx = np.where(y_pred != y_test)[0][:n_max]
    fig, axes = plt.subplots(1, len(idx), figsize=(2.2 * len(idx), 3.2))
    axes = np.atleast_1d(axes)
    for ax, i in zip(axes, idx):
        ax.imshow(img_test[i], cmap="gray")
        ax.set_title(f"{noms[y_test[i]].split()[-1]}\n→ {noms[y_pred[i]].split()[-1]}",
                     fontsize=9, color="#E4572E")
        ax.axis("off")
    fig.suptitle(f"Erreurs du noyau {nom} ({resultats[nom]['erreurs']} au total, {len(idx)} affichées)")
    plt.tight_layout()
    plt.show()

for nom in resultats:
    montrer_erreurs(nom)

# ## 8. Frontière de décision (visualisation 2D)
#
# Pour *voir* une frontière, on prend **deux personnes** et seulement **2 composantes PCA**.
# Les paramètres sont adaptés à la 2D, uniquement pour l'illustration.

from sklearn.preprocessing import StandardScaler

# Les deux personnes qui ont le plus de photos
top2 = np.bincount(y_train).argsort()[-2:]
masque = np.isin(y_train, top2)
pca2 = PCA(n_components=2).fit(X_train[masque])
P = pca2.transform(X_train[masque])
P = StandardScaler().fit_transform(P)
yy = (y_train[masque] == top2[1]).astype(int)

xx, yy_grid = np.meshgrid(np.linspace(P[:, 0].min() - 0.5, P[:, 0].max() + 0.5, 300),
                          np.linspace(P[:, 1].min() - 0.5, P[:, 1].max() + 0.5, 300))
grille = np.c_[xx.ravel(), yy_grid.ravel()]

modeles_2d = {
    "Linéaire":   SVC(kernel="linear", C=1),
    "Polynomial": SVC(kernel="poly", C=1, gamma=0.5, degree=2, coef0=1),
    "RBF":        SVC(kernel="rbf", C=10, gamma=0.5),
}
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (nom, m) in zip(axes, modeles_2d.items()):
    m.fit(P, yy)
    Z = m.decision_function(grille).reshape(xx.shape)
    ax.contourf(xx, yy_grid, Z > 0, alpha=0.2, cmap="coolwarm")
    ax.contour(xx, yy_grid, Z, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"])
    ax.scatter(P[:, 0], P[:, 1], c=yy, cmap="coolwarm", s=12, edgecolor="none")
    ax.scatter(*m.support_vectors_.T, s=60, facecolors="none", edgecolors="k", linewidths=0.7)
    ax.set_title(f"{nom} ({len(m.support_vectors_)} vecteurs de support)")
fig.suptitle(f"{noms[top2[0]]} (bleu) contre {noms[top2[1]]} (rouge) — trait plein : frontière, pointillés : marge")
plt.tight_layout()
plt.show()

# ## 9. Conclusion
#
# - Le meilleur noyau est le noyau **Polynomial**, mais les trois noyaux sont **très proches** (moins de 2 points d'écart).
# - Le SVM linéaire codé à la main donne un résultat proche de celui de scikit-learn : le code est correct.
# - **Limites :** certaines personnes ont beaucoup plus de photos que d'autres, et le modèle utilise seulement les pixels (réduits par la PCA).
# - **Améliorations possibles dans le cadre du SVM :** régler C et γ par validation croisée, donner plus de poids aux personnes peu représentées (`class_weight="balanced"`), tester d'autres noyaux.

