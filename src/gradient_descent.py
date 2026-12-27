import numpy as np


def gradient_descent(X, y, learning_rate=0.01, iterations=1000):

    # Initialisation des paramètres du modèle :
    # w représente le coefficient directeur de la droite.
    # b représente le biais (ordonnée à l'origine).
    # On initialise les deux paramètres à zéro.
    w = 0.0
    b = 0.0

    # Calcul du nombre total d'observations dans le dataset.
    # Cette valeur sera utilisée pour calculer la moyenne des erreurs.
    n = len(X)

    # Création de trois listes vides pour sauvegarder
    # l'évolution du coût et des paramètres pendant l'entraînement.
    cost_history = []  # Historique des valeurs de la fonction coût.
    w_history = []     # Historique des valeurs du paramètre w.
    b_history = []     # Historique des valeurs du paramètre b.

    # Boucle principale de l'algorithme :
    # On répète le processus d'apprentissage selon le nombre
    # d'itérations défini par le paramètre iterations.
    for i in range(iterations):

        # 1. CALCUL DES PRÉDICTIONS
        # On utilise l'équation de la régression linéaire :
        # y_pred = w * X + b
        # Cette opération permet de calculer les valeurs prédites
        # pour toutes les observations du dataset.
        y_pred = w * X + b

        # 2. CALCUL DE LA FONCTION COÛT (MSE)
        # On calcule l'erreur entre les valeurs prédites
        # et les valeurs réelles.
        error = y_pred - y

        # On calcule la moyenne des erreurs au carré (MSE).
        # Le coût mesure l'erreur globale du modèle.
        # L'objectif de Gradient Descent est de minimiser ce coût.
        cost = np.mean(error ** 2)

        # 3. CALCUL DES GRADIENTS

        # Calcul de la dérivée partielle du coût par rapport à w.
        # dw nous indique la direction et la valeur de la variation à effectuer
        # tout en gardant b constant.
        dw = (2 / n) * np.sum(X * error)

        # Calcul de la dérivée partielle du coût par rapport à b.
        # db nous indique la direction et la valeur de la variation à effectuer
        # tout en gardant w constant.
        db = (2 / n) * np.sum(error)

        # db et dw nous indique la direction et la valeur de la variation à effectuer

        # 4. MISE À JOUR DES PARAMÈTRES
        # On applique la règle de Gradient Descent :
        # nouveau paramètre = ancien paramètre - learning_rate(contrôle la taille du pas de mise à jour) * gradient.

        w = w - learning_rate * dw
        b = b - learning_rate * db

        # 5. SAUVEGARDE DES RÉSULTATS
        # On enregistre le coût et les nouveaux paramètres
        # après chaque itération afin de suivre l'évolution
        # de l'apprentissage et de visualiser la convergence.
        cost_history.append(cost)
        w_history.append(w)
        b_history.append(b)

    # Retourner les paramètres finaux du modèle ainsi que
    # les historiques nécessaires pour analyser l'entraînement.
    return w, b, cost_history, w_history, b_history
