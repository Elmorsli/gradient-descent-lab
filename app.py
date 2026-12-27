import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import generate_dataset
from src.training import diverged, train
from src.visualization import journey

st.set_page_config(page_title="Gradient Descent Lab", page_icon="⛰️", layout="wide")


@st.cache_data
def load_dataset(n_samples, noise, seed):
    X, y = generate_dataset(n_samples, noise, seed)
    return pd.DataFrame({"Surface (m²)": X, "Price": y})


# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    file = st.file_uploader("Your own CSV (optional)", type="csv")
    if file:
        raw = pd.read_csv(file).select_dtypes("number").dropna()
        if raw.shape[1] < 2 or len(raw) < 2:
            st.error("The CSV needs at least 2 numeric columns and 2 rows.")
            st.stop()
        x_col = st.selectbox("X column", raw.columns, index=0)
        y_col = st.selectbox("Y column", raw.columns, index=1)
        x, y = raw[x_col].to_numpy(float), raw[y_col].to_numpy(float)
    else:
        n = st.slider("Samples", 20, 500, 100)
        noise = st.slider("Noise", 0, 100, 20)
        seed = st.number_input("Seed", 0, 9999, 42)
        data = load_dataset(n, noise, seed)
        x_col, y_col = data.columns
        x, y = data[x_col].to_numpy(), data[y_col].to_numpy()

    lr = st.select_slider("Learning rate",
                          [0.00001, 0.00005, 0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 0.5, 0.9, 1.0, 1.05], value=0.1)
    iterations = st.slider("Iterations", 100, 5000, 500, 100)
    standardize = st.checkbox("Standardization", True)
    duration = {"Slow": 800, "Normal": 400, "Fast": 120}[
        st.radio("Animation speed", ["Slow", "Normal", "Fast"], horizontal=True)]

if np.ptp(x) == 0:
    st.error("All X values are identical, so no line can be fitted.")
    st.stop()

mean, std = (x.mean(), x.std()) if standardize else (0.0, 1.0)
X_model = (x - mean) / std
ws, bs, cost = train(X_model, y, lr, iterations)

# ---------- Page ----------
st.title("⛰️ Gradient Descent Lab")
st.markdown("Watch a model learn: it starts at zero and walks downhill until the error stops shrinking.")

tab_journey, tab_compare, tab_predict = st.tabs(["🎬 Journey", "⚖️ Compare learning rates", "🔮 Predict"])
ok = not diverged(cost)

with tab_journey:
    if not ok:
        st.error("💥 Diverged: each step overshoots the minimum. Lower the learning rate or enable standardization.")
    else:
        y_pred = ws[-1] * X_model + bs[-1]
        sst = np.sum((y - y.mean()) ** 2)
        r2 = 1 - np.sum((y - y_pred) ** 2) / sst if sst else float("nan")
        # First iteration within 1% of the best possible error
        best = np.mean((np.polyval(np.polyfit(X_model, y, 1), X_model) - y) ** 2)
        reached = np.flatnonzero(cost <= best * 1.01 + 1e-9)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Slope", f"{ws[-1] / std:.3f}")
        c2.metric("Intercept", f"{bs[-1] - ws[-1] * mean / std:.3f}")
        c3.metric("R²", f"{r2:.3f}")
        c4.metric("Converged at", f"iteration {reached[0]}" if len(reached) else "not yet")
        st.plotly_chart(journey(x, y, X_model, ws, bs, cost, (x_col, y_col), duration))
        st.caption("⭐ marks the exact least-squares solution. Turn standardization off to see the bowl become a narrow valley.")
        history = pd.DataFrame({"w": ws, "b": bs, "mse": cost})
        st.download_button("Download training history", history.to_csv(index_label="iteration"), "history.csv")

with tab_compare:
    rates = st.multiselect("Learning rates", [0.001, 0.01, 0.03, 0.1, 0.3, 0.5, 0.9, 1.05],
                           default=[0.01, 0.1, 0.5])
    fig = go.Figure()
    for rate in rates:
        c = train(X_model, y, rate, iterations)[2]
        bad = diverged(c)
        c = np.where(c <= c[0] * 1e3, c, np.nan)
        fig.add_trace(go.Scatter(y=c, name=f"{rate}" + (" (diverges)" if bad else "")))
    fig.update_layout(xaxis_title="Iteration", yaxis_title="MSE", yaxis_type="log", xaxis_type="log")
    st.plotly_chart(fig)

with tab_predict:
    if ok:
        value = st.number_input(x_col, value=float(np.median(x)))
        st.metric(f"Predicted {y_col}", f"{ws[-1] * (value - mean) / std + bs[-1]:,.2f}")
        if not x.min() <= value <= x.max():
            st.warning("Outside the training range: treat this prediction with caution.")
    else:
        st.info("Train a model that converges first.")
