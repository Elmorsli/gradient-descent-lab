import numpy as np


def newton_method(X, y, alpha=1.0, iterations=10):
    """Régression linéaire par la méthode de Newton.

    Mise à jour : theta = theta - alpha * H^(-1) * gradient
    alpha = 1 correspond à Newton pur, alpha < 1 à Newton amorti.
    Les historiques contiennent aussi le point de départ (itération 0).
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(X)

    # Paramètres : theta = [w, b], initialisés à zéro
    theta = np.zeros(2)

    # Matrice des données : une colonne pour w, une colonne de 1 pour b
    A = np.column_stack([X, np.ones(n)])

    # Hessienne de la MSE (constante, car le coût est quadratique)
    H = (2 / n) * A.T @ A

    w_history, b_history, cost_history = [], [], []

    for i in range(iterations + 1):
        error = A @ theta - y

        w_history.append(theta[0])
        b_history.append(theta[1])
        cost_history.append(np.mean(error ** 2))

        if i < iterations:
            gradient = (2 / n) * A.T @ error
            # On résout H * pas = gradient (plus stable que d'inverser H).
            # lstsq gère aussi le cas où H n'est pas inversible (X constant).
            pas = np.linalg.lstsq(H, gradient, rcond=None)[0]
            theta = theta - alpha * pas

    return np.array(w_history), np.array(b_history), np.array(cost_history)