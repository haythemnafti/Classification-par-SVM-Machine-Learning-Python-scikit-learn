"""
SVM codés à la main (NumPy uniquement) — Haythem Nafti

Contenu :
  - noyau_lineaire, noyau_polynomial, noyau_rbf : les trois fonctions noyau K(x, x')
  - SVMLineaireManuel : SVM linéaire à marge souple (forme primale)
  - SVMNoyauManuel    : extension non linéaire avec l'astuce du noyau

Les deux classes minimisent le même problème de marge souple :

    min  1/2 ||f||^2 + C * somme_i max(0, 1 - y_i (f(x_i) + b))

  - Linéaire : f(x) = w . x
  - À noyau  : f(x) = somme_j alpha_j K(x_j, x)   (théorème du représentant)

Multi-classe : « une personne contre toutes les autres » (une-contre-toutes),
on garde la classe dont le score est le plus élevé.
Optimisation : descente de sous-gradient avec un pas lr / sqrt(t).
"""
import numpy as np


# ---------------------------------------------------------------------------
# Fonctions noyau : K(A, B) renvoie la matrice des K(a_i, b_j)
# ---------------------------------------------------------------------------
def noyau_lineaire(A, B, **_):
    """K(x, x') = x . x'"""
    return A @ B.T


def noyau_polynomial(A, B, gamma=0.01, degree=2, coef0=1.0, **_):
    """K(x, x') = (gamma x . x' + coef0)^d"""
    return (gamma * (A @ B.T) + coef0) ** degree


def noyau_rbf(A, B, gamma=0.0005, **_):
    """K(x, x') = exp(-gamma ||x - x'||^2)"""
    carres_A = (A ** 2).sum(axis=1)[:, None]
    carres_B = (B ** 2).sum(axis=1)[None, :]
    dist2 = np.maximum(carres_A + carres_B - 2 * A @ B.T, 0.0)
    return np.exp(-gamma * dist2)


NOYAUX = {
    "linear": noyau_lineaire,
    "poly": noyau_polynomial,
    "rbf": noyau_rbf,
}


def _matrice_etiquettes(y, classes):
    """Y[i, k] = +1 si la photo i est de la classe k, sinon -1."""
    n = len(y)
    Y = -np.ones((n, len(classes)))
    Y[np.arange(n), np.searchsorted(classes, y)] = 1
    return Y


# ---------------------------------------------------------------------------
# SVM linéaire (forme primale)
# ---------------------------------------------------------------------------
class SVMLineaireManuel:
    """SVM linéaire à marge souple, multi-classe (une-contre-toutes)."""

    def __init__(self, C=0.01, lr=0.05, n_iter=1500):
        self.C, self.lr, self.n_iter = C, lr, n_iter

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n, d = X.shape
        Y = _matrice_etiquettes(y, self.classes_)
        self.W = np.zeros((d, len(self.classes_)))
        self.b = np.zeros(len(self.classes_))
        for t in range(1, self.n_iter + 1):
            marges = Y * (X @ self.W + self.b)       # y_i (w.x_i + b)
            viol = (marges < 1) * Y                   # points qui violent la marge
            grad_W = self.W - self.C * (X.T @ viol)   # gradient de 1/2||w||^2 + C*hinge
            grad_b = -self.C * viol.sum(axis=0)
            pas = self.lr / np.sqrt(t)
            self.W -= pas * grad_W
            self.b -= pas * grad_b
        return self

    def decision_function(self, X):
        return X @ self.W + self.b

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


# ---------------------------------------------------------------------------
# SVM à noyau (astuce du noyau)
# ---------------------------------------------------------------------------
class SVMNoyauManuel:
    """SVM à marge souple avec noyau, multi-classe (une-contre-toutes).

    La fonction de décision est  f(x) = somme_j alpha_j K(x_j, x) + b.
    Chaque coefficient alpha_j pèse une photo d'apprentissage : le noyau
    remplace le produit scalaire x . x', sans jamais calculer explicitement
    l'espace de grande dimension (astuce du noyau).

    Le sous-gradient de  1/2 ||f||^2 + C * hinge  dans cet espace s'écrit
    simplement  alpha - C * (viol * y)  : c'est exactement la mise à jour du
    SVM linéaire, où w est remplacé par alpha et X par la matrice de Gram K.
    """

    def __init__(self, noyau="rbf", C=1.0, gamma=0.0005, degree=2, coef0=1.0,
                 lr=0.05, n_iter=1500):
        if noyau not in NOYAUX:
            raise ValueError(f"noyau inconnu : {noyau} (choisir parmi {list(NOYAUX)})")
        self.noyau, self.C = noyau, C
        self.gamma, self.degree, self.coef0 = gamma, degree, coef0
        self.lr, self.n_iter = lr, n_iter

    def _K(self, A, B):
        return NOYAUX[self.noyau](A, B, gamma=self.gamma,
                                  degree=self.degree, coef0=self.coef0)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.X_train_ = X
        n = X.shape[0]
        K = self._K(X, X)                             # matrice de Gram (n x n)
        Y = _matrice_etiquettes(y, self.classes_)
        self.alpha = np.zeros((n, len(self.classes_)))
        self.b = np.zeros(len(self.classes_))
        for t in range(1, self.n_iter + 1):
            marges = Y * (K @ self.alpha + self.b)    # y_i (f(x_i) + b)
            viol = (marges < 1) * Y
            grad_alpha = self.alpha - self.C * viol
            grad_b = -self.C * viol.sum(axis=0)
            pas = self.lr / np.sqrt(t)
            self.alpha -= pas * grad_alpha
            self.b -= pas * grad_b
        return self

    def decision_function(self, X):
        return self._K(X, self.X_train_) @ self.alpha + self.b

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]
