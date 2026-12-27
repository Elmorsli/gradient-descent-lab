import numpy as np


def generate_dataset(n_samples=100, noise=20, random_state=42):
    """
    Generate synthetic data for a linear regression problem.

    X: House surface area (m²)
    y: House price
    """

    np.random.seed(random_state)

    # Generate house surface areas
    X = np.linspace(40, 150, n_samples)

    # Generate random noise
    errors = np.random.normal(0, noise, n_samples)

    # Generate house prices
    y = 3 * X + 30 + errors

    return X, y
