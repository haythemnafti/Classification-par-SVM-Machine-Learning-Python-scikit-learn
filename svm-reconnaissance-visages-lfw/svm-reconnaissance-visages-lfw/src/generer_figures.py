"""
Génère TOUTES les figures et les tableaux du rapport — Haythem Nafti

Une seule commande, depuis la racine du dépôt :

    python src/generer_figures.py

Ce que fait le script (base LFW, mêmes réglages que le notebook) :
  1. entraîne les 3 noyaux avec scikit-learn et les 3 versions codées à la main ;
  2. enregistre les figures dans rapport/figures/ :
       precision_noyaux.png, matrices_confusion_3_noyaux.png,
       faux_positifs_negatifs_<noyau>.png, exemples_erreurs_<noyau>.png (noyau = lineaire, polynomial, rbf),
       frontiere_decision_2d.png
  3. enregistre resultats/resultats.csv et resultats/rapport_classification_<noyau>.txt ;
  4. remplit automatiquement les tableaux « à compléter » de rapport/rapport_SVM_LFW.md
     (entre les repères <!-- DEBUT_... --> et <!-- FIN_... -->).

Option : --validation-croisee  affiche aussi les meilleurs C, γ, d trouvés par
validation croisée sur l'apprentissage uniquement (GridSearchCV).
"""
import argparse
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_lfw_people, load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svm_manuel import SVMLineaireManuel, SVMNoyauManuel

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(RACINE, "rapport", "figures")
RES = os.path.join(RACINE, "resultats")
RAPPORT = os.path.join(RACINE, "rapport", "rapport_SVM_LFW.md")
COULEURS = ["#17BEBB", "#6C5CE7", "#E4572E"]
SLUG = {"Linéaire": "lineaire", "Polynomial": "polynomial", "RBF": "rbf"}  # noms de fichiers sans accent


def charger(demo):
    """LFW par défaut. --demo utilise les chiffres de scikit-learn (test hors-ligne)."""
    if demo:
        d = load_digits()
        return d.data, d.target, d.images, [str(n) for n in d.target_names], 30
    lfw = fetch_lfw_people(min_faces_per_person=70, resize=0.4)
    return lfw.data, lfw.target, lfw.images, list(lfw.target_names), 150


def remplir(texte, repere, contenu):
    motif = re.compile(rf"(<!-- DEBUT_{repere} -->)(.*?)(<!-- FIN_{repere} -->)", re.S)
    return motif.sub(lambda m: f"{m.group(1)}\n{contenu}\n{m.group(3)}", texte)


def main():
    global FIG, RES
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="test hors-ligne sur un autre jeu de données")
    ap.add_argument("--validation-croisee", action="store_true")
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    if args.demo:  # ne pas écraser les vrais résultats lors d'un test
        FIG, RES = "/tmp/demo_figures", "/tmp/demo_resultats"
        os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

    X, y, images, noms, n_pca = charger(args.demo)
    X_tr, X_te, y_tr, y_te, _, img_te = train_test_split(
        X, y, images, test_size=0.25, random_state=42)
    pca = PCA(n_components=n_pca, whiten=True, svd_solver="randomized", random_state=42).fit(X_tr)
    P_tr, P_te = pca.transform(X_tr), pca.transform(X_te)
    print(f"{len(noms)} classes, apprentissage {len(y_tr)}, test {len(y_te)}, PCA {n_pca}")

    # --- Modèles scikit-learn -------------------------------------------------
    sk = {"Linéaire": SVC(kernel="linear", C=0.01),
          "Polynomial": SVC(kernel="poly", C=1, gamma=0.01, degree=2, coef0=1),
          "RBF": SVC(kernel="rbf", C=10, gamma=0.0005)}
    res = {}
    for nom, m in sk.items():
        m.fit(P_tr, y_tr)
        yp = m.predict(P_te)
        res[nom] = dict(yp=yp, acc=accuracy_score(y_te, yp), cm=confusion_matrix(y_te, yp),
                        acc_tr=accuracy_score(y_tr, m.predict(P_tr)), err=int((yp != y_te).sum()))

    # --- Modèles codés à la main (gamma du RBF choisi sur une validation) ------
    Xa, Xv, ya, yv = train_test_split(P_tr, y_tr, test_size=0.2, random_state=0)
    gammas = [0.0005, 0.001, 0.002, 0.005, 0.01]
    scores = [accuracy_score(yv, SVMNoyauManuel("rbf", C=10, gamma=g).fit(Xa, ya).predict(Xv)) for g in gammas]
    g_rbf = gammas[int(np.argmax(scores))]
    manuels = {"Linéaire": SVMLineaireManuel(C=0.01),
               "Polynomial": SVMNoyauManuel("poly", C=1, gamma=0.01, degree=2),
               "RBF": SVMNoyauManuel("rbf", C=10, gamma=g_rbf)}
    for nom, m in manuels.items():
        res[nom]["acc_manuel"] = accuracy_score(y_te, m.fit(P_tr, y_tr).predict(P_te))

    meilleur = max(res, key=lambda n: res[n]["acc"])
    tab = pd.DataFrame({"Noyau": list(res),
                        "Précision test (%)": [round(r["acc"] * 100, 1) for r in res.values()],
                        "Erreurs": [r["err"] for r in res.values()],
                        "Précision apprentissage (%)": [round(r["acc_tr"] * 100, 1) for r in res.values()],
                        "Manuel test (%)": [round(r["acc_manuel"] * 100, 1) for r in res.values()]})
    tab.to_csv(os.path.join(RES, "resultats.csv"), index=False)
    print(tab.to_string(index=False), f"\nMeilleur noyau : {meilleur} ; gamma RBF manuel = {g_rbf}")
    for nom, r in res.items():
        with open(os.path.join(RES, f"rapport_classification_{SLUG[nom]}.txt"), "w", encoding="utf-8") as f:
            f.write(classification_report(y_te, r["yp"], target_names=noms, zero_division=0))

    # --- Figures ---------------------------------------------------------------
    plt.figure(figsize=(6, 4))
    b = plt.bar(tab["Noyau"], tab["Précision test (%)"], color=COULEURS)
    plt.bar_label(b, fmt="%.1f %%"); plt.ylim(0, 100); plt.ylabel("Précision (%)")
    plt.title("Précision par noyau (base de test)"); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "precision_noyaux.png"), dpi=150); plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))
    for ax, (nom, r) in zip(axes, res.items()):
        cm = r["cm"]; ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{nom} : {r['acc']*100:.1f} %")
        ax.set_xticks(range(len(noms))); ax.set_yticks(range(len(noms)))
        ax.set_xticklabels(noms, rotation=45, ha="right", fontsize=8); ax.set_yticklabels(noms, fontsize=8)
        ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
        for i in range(len(noms)):
            for j in range(len(noms)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "matrices_confusion_3_noyaux.png"), dpi=150); plt.close()

    for nom, r in res.items():
        d = np.diag(r["cm"]); fp = r["cm"].sum(0) - d; fn = r["cm"].sum(1) - d
        x = np.arange(len(noms)); plt.figure(figsize=(9, 4))
        plt.bar(x - .2, fp, .4, label="Faux positifs", color="#E4572E")
        plt.bar(x + .2, fn, .4, label="Faux négatifs", color="#14213D")
        plt.xticks(x, noms, rotation=30, ha="right"); plt.legend(); plt.title(f"Erreurs par classe : {nom}")
        plt.tight_layout(); plt.savefig(os.path.join(FIG, f"faux_positifs_negatifs_{SLUG[nom]}.png"), dpi=150); plt.close()

        idx = np.where(r["yp"] != y_te)[0][:8]
        fig, axes = plt.subplots(1, len(idx), figsize=(2.2 * len(idx), 3.2)); axes = np.atleast_1d(axes)
        for ax, i in zip(axes, idx):
            ax.imshow(img_te[i], cmap="gray"); ax.axis("off")
            ax.set_title(f"{noms[y_te[i]].split()[-1]}\n→ {noms[r['yp'][i]].split()[-1]}", fontsize=9, color="#E4572E")
        fig.suptitle(f"Exemples mal classés : noyau {nom} ({r['err']} erreurs au total)")
        plt.tight_layout(); plt.savefig(os.path.join(FIG, f"exemples_erreurs_{SLUG[nom]}.png"), dpi=150); plt.close()

    # Frontière 2D : les deux classes les plus fréquentes, 2 composantes PCA
    top2 = np.bincount(y_tr).argsort()[-2:]; masque = np.isin(y_tr, top2)
    P2 = StandardScaler().fit_transform(PCA(n_components=2).fit(X_tr[masque]).transform(X_tr[masque]))
    yy = (y_tr[masque] == top2[1]).astype(int)
    xx, gy = np.meshgrid(np.linspace(P2[:, 0].min() - .5, P2[:, 0].max() + .5, 300),
                         np.linspace(P2[:, 1].min() - .5, P2[:, 1].max() + .5, 300))
    grille = np.c_[xx.ravel(), gy.ravel()]
    m2d = {"Linéaire": SVC(kernel="linear", C=1), "Polynomial": SVC(kernel="poly", C=1, gamma=.5, degree=2, coef0=1),
           "RBF": SVC(kernel="rbf", C=10, gamma=.5)}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (nom, m) in zip(axes, m2d.items()):
        m.fit(P2, yy); Z = m.decision_function(grille).reshape(xx.shape)
        ax.contourf(xx, gy, Z > 0, alpha=.2, cmap="coolwarm")
        ax.contour(xx, gy, Z, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"])
        ax.scatter(P2[:, 0], P2[:, 1], c=yy, cmap="coolwarm", s=12, edgecolor="none")
        ax.scatter(*m.support_vectors_.T, s=60, facecolors="none", edgecolors="k", linewidths=.7)
        ax.set_title(f"{nom} ({len(m.support_vectors_)} vecteurs de support)")
    fig.suptitle(f"{noms[top2[0]]} (bleu) contre {noms[top2[1]]} (rouge) : trait plein = frontière, pointillés = marge")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "frontiere_decision_2d.png"), dpi=150); plt.close()

    # --- Validation croisée (optionnelle) --------------------------------------
    texte_cv = "_Non exécutée : lancer avec `--validation-croisee`._"
    if args.validation_croisee:
        grilles = {"Linéaire": (SVC(kernel="linear"), {"C": [0.001, 0.01, 0.1, 1]}),
                   "Polynomial": (SVC(kernel="poly", coef0=1), {"C": [0.1, 1, 10], "gamma": [0.001, 0.01], "degree": [2, 3]}),
                   "RBF": (SVC(kernel="rbf"), {"C": [1, 10, 100], "gamma": [0.0001, 0.0005, 0.001, 0.005]})}
        lignes = ["| Noyau | Meilleurs paramètres (validation croisée 5 plis) | Précision test |", "|---|---|---|"]
        for nom, (m, g) in grilles.items():
            gs = GridSearchCV(m, g, cv=5, n_jobs=-1).fit(P_tr, y_tr)
            lignes.append(f"| {nom} | {gs.best_params_} | {gs.score(P_te, y_te)*100:.1f} % |")
        texte_cv = "\n".join(lignes); print(texte_cv)

    # --- Remplissage automatique du rapport -------------------------------------
    if not args.demo and os.path.exists(RAPPORT):
        t = open(RAPPORT, encoding="utf-8").read()
        manuel = ["| Noyau | Manuel (%) | scikit-learn (%) | scikit-learn, apprentissage (%) |", "|---|---|---|---|"]
        manuel += [f"| {n} | {r['acc_manuel']*100:.1f} | {r['acc']*100:.1f} | {r['acc_tr']*100:.1f} |" for n, r in res.items()]
        manuel.append(f"\nγ du RBF manuel choisi sur un sous-ensemble de validation : {g_rbf}.")
        t = remplir(t, "TABLEAU_MANUEL", "\n".join(manuel))
        figs = ("![Précision par noyau](figures/precision_noyaux.png)\n\n"
                "![Matrices de confusion](figures/matrices_confusion_3_noyaux.png)\n\n"
                + "\n\n".join(f"![Exemples mal classés : {n}](figures/exemples_erreurs_{SLUG[n]}.png)" for n in res)
                + "\n\n![Frontières de décision en 2D](figures/frontiere_decision_2d.png)")
        t = remplir(t, "FIGURES", figs)
        t = remplir(t, "VALIDATION_CROISEE", texte_cv)
        open(RAPPORT, "w", encoding="utf-8").write(t)
        print("Rapport mis à jour :", RAPPORT)


if __name__ == "__main__":
    main()
