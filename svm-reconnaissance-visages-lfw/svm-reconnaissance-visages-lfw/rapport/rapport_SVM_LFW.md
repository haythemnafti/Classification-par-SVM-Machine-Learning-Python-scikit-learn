# Machines à vecteurs de support (SVM) pour la reconnaissance de visages

**Auteur :** Haythem Nafti — 3ème année Génie Électrique
**Projet 1 :** Support Vector Machines for Face Recognition
**Base de données :** Labeled Faces in the Wild (LFW)

---

## 1. Introduction

Ce projet a trois objectifs :

1. comprendre la **maximisation de la marge** et formuler le problème d'optimisation du SVM ;
2. implémenter un SVM linéaire, puis l'étendre aux données **non linéairement séparables** grâce à l'**astuce du noyau** ;
3. **comparer** l'effet de trois noyaux (linéaire, polynomial, RBF) sur la reconnaissance de visages.

La tâche est une **identification** : pour une photo donnée, le modèle doit dire de quelle personne il s'agit (7 personnes possibles).

## 2. Théorie

### 2.1 Marge dure

Pour des données séparables, on cherche l'hyperplan `w·x + b = 0` qui maximise la distance aux points les plus proches. La marge vaut `2/‖w‖`, donc maximiser la marge revient à résoudre :

```
min  ½‖w‖²     sous la contrainte   yᵢ (w·xᵢ + b) ≥ 1
```

### 2.2 Marge souple

Quand les classes se chevauchent, on autorise des erreurs avec des variables d'écart `ξᵢ ≥ 0` :

```
min  ½‖w‖² + C Σ ξᵢ     sous   yᵢ (w·xᵢ + b) ≥ 1 − ξᵢ
```

Le paramètre `C` règle le compromis : `C` petit donne une marge large qui tolère des erreurs, `C` grand pénalise fortement les erreurs. De façon équivalente, on minimise `½‖w‖² + C Σ max(0, 1 − yᵢ(w·xᵢ + b))` (perte *hinge*), ce qui est la forme utilisée dans notre code.

### 2.3 Vecteurs de support et forme duale

Dans la forme duale, la fonction de décision s'écrit :

```
f(x) = signe( Σ αᵢ yᵢ K(xᵢ, x) + b )
```

Seuls les points avec `αᵢ > 0` (les **vecteurs de support**, situés sur ou dans la marge) interviennent.

### 2.4 Astuce du noyau

Si une droite ne suffit pas, on remplace le produit scalaire `x·x'` par un noyau `K(x, x')` qui calcule un produit scalaire dans un espace de plus grande dimension, sans jamais construire cet espace :

| Noyau | Formule | Paramètres |
|---|---|---|
| Linéaire | `K(x, x') = x·x'` | C |
| Polynomial | `K(x, x') = (γ x·x' + 1)^d` | C, γ, d |
| RBF | `K(x, x') = exp(−γ‖x − x'‖²)` | C, γ |

### 2.5 Cas multi-classe

Un SVM sépare seulement deux classes. Avec 7 personnes :

- **scikit-learn (`SVC`)** utilise la stratégie *un-contre-un* : 7×6/2 = **21 classifieurs binaires**, puis un vote majoritaire ;
- **notre code manuel** utilise la stratégie *un-contre-tous* : 7 classifieurs, on garde celui qui a le score le plus élevé.

## 3. Données et prétraitement

- **Base :** LFW, chargée avec `fetch_lfw_people(min_faces_per_person=70, resize=0.4)`.
- **Contenu :** 1288 images de **7 personnes** (Sharon, Powell, Rumsfeld, Bush, Schroeder, Chavez, Blair), de taille 50×37 = **1850 pixels**.
- **Séparation :** 75 % apprentissage (**966** photos) et 25 % test (**322** photos), `random_state=42`.
- **PCA :** 1850 → **150 composantes** (avec `whiten=True`), apprise **uniquement sur l'apprentissage** pour ne pas utiliser le test.

![Exemples de la base LFW](figures/exemples_lfw.png)

Les classes sont **déséquilibrées** : sur les 322 photos de test, Bush en a 133 alors que Chavez n'en a que 18.

## 4. Méthode

### 4.1 Implémentation manuelle (NumPy)

Le fichier `src/svm_manuel.py` contient :

- `SVMLineaireManuel` : SVM linéaire à marge souple, par descente de sous-gradient sur la perte hinge ;
- `SVMNoyauManuel` : **extension à noyau** (linéaire, polynomial, RBF). La fonction de décision est `f(x) = Σ αⱼ K(xⱼ, x) + b` ; la mise à jour est la même que dans le cas linéaire, avec `w` remplacé par `α` et `X` par la matrice de Gram `K`. Le noyau remplace donc le produit scalaire sans jamais calculer l'espace de grande dimension.

### 4.2 Comparaison avec scikit-learn

Les trois noyaux sont aussi entraînés avec `sklearn.svm.SVC`, qui sert de référence :

| Noyau | Paramètres |
|---|---|
| Linéaire | C = 0,01 |
| Polynomial | C = 1, γ = 0,01, d = 2 |
| RBF | C = 10, γ = 0,0005 |

> **À préciser :** comment ces paramètres ont été choisis. La section 5.7 donne un réglage par validation croisée sur l'apprentissage uniquement, à comparer à ces valeurs.

### 4.3 Métriques

- **Accuracy** = bonnes réponses ÷ nombre total de photos.
- **Matrice de confusion** : ligne = vraie personne, colonne = réponse du modèle.
- **Faux positifs (FP)** d'une personne X : photos d'autres personnes que le modèle attribue à X (somme de la colonne − diagonale).
- **Faux négatifs (FN)** d'une personne X : photos de X que le modèle attribue à quelqu'un d'autre (somme de la ligne − diagonale).

## 5. Résultats

### 5.1 Précision par noyau (322 photos de test)

| Noyau | Paramètres | Précision | Erreurs |
|---|---|---|---|
| Linéaire | C = 0,01 | 85,4 % | 47 |
| **Polynomial** | C = 1, γ = 0,01, d = 2 | **85,7 %** | **46** |
| RBF | C = 10, γ = 0,0005 | 83,9 % | 52 |

Le SVM **linéaire codé à la main** obtient **83,5 %**, contre 85,4 % pour scikit-learn avec le même noyau.

**SVM à noyau codé à la main** (`src/svm_manuel.py`), comparé à scikit-learn. Ce tableau est rempli automatiquement par `python src/generer_figures.py`.

<!-- DEBUT_TABLEAU_MANUEL -->
_À générer : lancer `python src/generer_figures.py` (voir le README)._
<!-- FIN_TABLEAU_MANUEL -->

La précision sur l'apprentissage permet de tester l'hypothèse de la section 6 : si elle est proche de 100 %, les classes sont presque séparables dans l'espace PCA.

### 5.2 Matrices de confusion

![Matrices de confusion des trois noyaux](figures/matrices_confusion.png)

Bush et Blair sont les mieux reconnus. Chavez est le plus difficile : avec le noyau polynomial, seulement 9 photos sur 18 sont correctement reconnues.

### 5.3 Faux positifs et faux négatifs

Calculés à partir des matrices de confusion ci-dessus (ordre : Sharon, Powell, Rumsfeld, Bush, Schroeder, Chavez, Blair).

| Noyau | | Sharon | Powell | Rumsfeld | Bush | Schroeder | Chavez | Blair |
|---|---|---|---|---|---|---|---|---|
| Linéaire | FP | 9 | 10 | 4 | 9 | 10 | 2 | 3 |
| Linéaire | FN | 2 | 7 | 8 | 12 | 7 | 7 | 4 |
| Polynomial | FP | 5 | 10 | 5 | 16 | 5 | 1 | 4 |
| Polynomial | FN | 3 | 8 | 8 | 6 | 8 | 9 | 4 |
| RBF | FP | 9 | 14 | 4 | 11 | 10 | 2 | 2 |
| RBF | FN | 3 | 6 | 10 | 14 | 7 | 8 | 4 |

Pour le noyau polynomial, Bush a le plus de faux positifs (16) et Chavez le plus de faux négatifs (9).

### 5.4 Exemples mal classés (noyau polynomial)

![Exemples de visages mal classés](figures/exemples_erreurs_polynomial.png)

Les exemples mal classés des trois noyaux, la précision par noyau et les frontières de décision sont générés automatiquement ci-dessous.

### 5.5 Frontière de décision

Pour *voir* une frontière, le notebook (section 8) prend **deux personnes** et **deux composantes PCA**, et trace pour chaque noyau la frontière, les marges en pointillés et les vecteurs de support. Cette visualisation est une illustration en 2D : elle ne représente pas le problème réel à 7 classes et 150 dimensions.

### 5.6 Figures complètes (générées automatiquement)

<!-- DEBUT_FIGURES -->
_À générer : lancer `python src/generer_figures.py` (voir le README)._
<!-- FIN_FIGURES -->

### 5.7 Réglage des paramètres par validation croisée

Recherche sur grille (5 plis) faite sur l'apprentissage uniquement, avec l'option `--validation-croisee` :

<!-- DEBUT_VALIDATION_CROISEE -->
_À générer : `python src/generer_figures.py --validation-croisee`._
<!-- FIN_VALIDATION_CROISEE -->

## 6. Analyse comparative des noyaux

| | Linéaire | Polynomial | RBF |
|---|---|---|---|
| Frontière | hyperplan | courbe de degré d | très flexible |
| Paramètres | C | C, γ, d | C, γ |
| Précision | 85,4 % | **85,7 %** | 83,9 % |
| Erreurs | 47 | **46** | 52 |
| Remarque | rapide, interprétable | capte des relations non linéaires | sensible au choix de γ |

- **Les trois noyaux sont très proches** : 6 erreurs d'écart sur 322 photos, soit environ 1,9 point entre le meilleur et le moins bon. Avec seulement 322 photos de test, cet écart est faible et ne permet pas de conclure à une supériorité nette du noyau polynomial.
- **Hypothèse :** après la PCA, les classes sont peut-être presque séparables par un hyperplan, ce qui expliquerait que le noyau linéaire soit presque aussi bon. Pour la vérifier, on peut regarder la précision sur l'apprentissage (calculée par `src/comparaison_manuel_vs_sklearn.py`).
- **Compromis de complexité :** le noyau RBF, le plus flexible, est aussi le plus sensible au réglage de γ ; un mauvais γ rend le noyau presque constant (γ trop petit) ou le fait sur-apprendre (γ trop grand).
- **Classes déséquilibrées :** les personnes peu représentées (Chavez : 18 photos de test) sont les plus mal reconnues, ce qui est cohérent avec un manque d'exemples d'apprentissage.

## 7. Limites et améliorations

**Limites**

- Déséquilibre des classes (Bush très présent, Chavez peu).
- Le modèle utilise uniquement les **pixels** (réduits par la PCA), sans informations de plus haut niveau.
- Un seul découpage apprentissage/test : les écarts entre noyaux peuvent changer avec un autre découpage.

**Améliorations possibles dans le cadre du SVM**

- régler `C` et `γ` par **validation croisée** (`GridSearchCV`) ;
- utiliser `class_weight="balanced"` pour donner plus de poids aux personnes peu représentées ;
- répéter l'expérience sur plusieurs découpages et tester d'autres noyaux.

## 8. Conclusion

Le noyau **polynomial** (C = 1, γ = 0,01, d = 2) obtient la meilleure précision, **85,7 %** (46 erreurs sur 322), devant le linéaire (85,4 %) et le RBF (83,9 %), mais les trois noyaux restent très proches. Le SVM linéaire codé à la main donne 83,5 %, proche des 85,4 % de scikit-learn, ce qui valide l'implémentation. Les erreurs se concentrent sur les personnes peu représentées dans la base.

## 9. Reproduire les résultats

Voir le fichier `README.md` à la racine du dépôt.
