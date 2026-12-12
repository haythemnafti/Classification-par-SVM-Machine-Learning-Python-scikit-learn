# SVM pour la reconnaissance de visages (base LFW)

Projet de 3ème année Génie Électrique — **Haythem Nafti**
Sujet : *Support Vector Machines for Face Recognition*

Ce dépôt implémente un SVM linéaire à marge souple, l'étend aux données non linéaires avec l'**astuce du noyau**, puis compare trois noyaux (**linéaire, polynomial, RBF**) pour identifier 7 personnes de la base **Labeled Faces in the Wild (LFW)**.

## Résultats (322 photos de test)

| Noyau | Paramètres | Précision | Erreurs |
|---|---|---|---|
| Linéaire | C = 0,01 | 85,4 % | 47 |
| **Polynomial** | C = 1, γ = 0,01, d = 2 | **85,7 %** | **46** |
| RBF | C = 10, γ = 0,0005 | 83,9 % | 52 |

SVM linéaire codé à la main : 83,5 %. Le SVM à noyau codé à la main est comparé à scikit-learn dans le rapport (section 5.1). Les trois noyaux sont très proches (6 erreurs d'écart). Détails dans le [rapport](rapport/rapport_SVM_LFW.md).

## Contenu du dépôt

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── SVM_LFW_Haythem_Nafti.ipynb      # notebook complet (à lancer dans Colab)
├── src/
│   ├── svm_lfw_complet.py                # même code que le notebook, en script
│   ├── svm_manuel.py                     # SVM linéaire + SVM à noyau codés à la main
│   ├── comparaison_manuel_vs_sklearn.py  # compare le code manuel à scikit-learn
│   └── generer_figures.py                # génère toutes les figures et remplit le rapport
├── rapport/
│   ├── rapport_SVM_LFW.md                # rapport écrit de comparaison des noyaux
│   └── figures/
├── resultats/                            # créé par generer_figures.py (CSV, rapports par classe)
└── presentation/
    └── presentation_SVM_LFW.pdf          # présentation de 14 slides (10 minutes)
```

## Exécuter le projet

**Option 1 : Google Colab (le plus simple).** Ouvrir `notebooks/SVM_LFW_Haythem_Nafti.ipynb` dans Colab, puis *Exécution → Tout exécuter*. Aucune installation n'est nécessaire.

**Option 2 : en local.**

```bash
git clone https://github.com/<votre-nom>/<nom-du-depot>.git
cd <nom-du-depot>
pip install -r requirements.txt

# 1. Notebook principal
jupyter notebook notebooks/SVM_LFW_Haythem_Nafti.ipynb

# 2. Toutes les figures + remplissage automatique du rapport (depuis la racine)
python src/generer_figures.py
python src/generer_figures.py --validation-croisee   # + réglage de C, gamma, d

# 3. Comparaison SVM manuel vs scikit-learn seule
python src/comparaison_manuel_vs_sklearn.py
```

La base LFW est téléchargée automatiquement au premier lancement (connexion internet requise, environ 1 minute). `generer_figures.py` enregistre les figures dans `rapport/figures/`, les tableaux dans `resultats/` et complète `rapport/rapport_SVM_LFW.md`.

## Méthode en bref

- **Données :** 1288 images de 7 personnes, 50×37 pixels (1850 pixels par image).
- **Séparation :** 75 % apprentissage (966 photos) / 25 % test (322 photos), `random_state=42`.
- **Prétraitement :** PCA, 1850 → 150 composantes, apprise sur l'apprentissage uniquement.
- **SVM manuel :** marge souple, perte hinge, descente de sous-gradient, multi-classe un-contre-tous.
- **SVM scikit-learn :** `SVC` avec noyaux linéaire, polynomial et RBF (un-contre-un).
- **Évaluation :** précision, matrice de confusion, faux positifs et faux négatifs par personne, exemples mal classés, frontière de décision en 2D.

## Livrables du projet

- [x] Code du SVM et de l'extension à noyau : `src/svm_manuel.py`, notebook
- [x] Matrices de confusion et exemples mal classés pour chaque noyau : notebook, rapport
- [x] Rapport écrit de comparaison : `rapport/rapport_SVM_LFW.md`
- [x] Présentation de 10 minutes (14 slides) : `presentation/presentation_SVM_LFW.pdf`
