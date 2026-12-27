import numpy as np
import streamlit as st

from .gradient_descent import gradient_descent


@st.cache_data
def train(X, y, lr, iterations):
    with np.errstate(over="ignore", invalid="ignore"):
        _, _, cost, ws, bs = gradient_descent(X, y, lr, iterations)
    # State *before* each update, plus the final one: the animation starts at w=0, b=0
    ws, bs = np.r_[0.0, ws], np.r_[0.0, bs]
    with np.errstate(over="ignore", invalid="ignore"):
        cost = np.r_[cost, np.mean((ws[-1] * X + bs[-1] - y) ** 2)]
    return ws, bs, cost


def diverged(cost):
    return not np.isfinite(cost).all() or cost[-1] > cost[0]
