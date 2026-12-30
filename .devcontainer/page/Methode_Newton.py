import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.data import generate_dataset
from src.newton import newton_method
from src.training import train, diverged

NUIT, BLEU, CLAIR, VERT, ORANGE = "#0F2460", "#2459D6", "#8FA3DC", "#17A57A", "#F08C2E"

st.set_page_config(page_title="Newton Lab", page_icon="📐", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap');
.stApp {{background:#EEF1F8; font-family:'Sora',sans-serif;}}
.block-container {{padding:.8rem 1.5rem 0;}}
[data-testid="stHeader"] {{background:transparent; height:0;}}
[data-testid="stAppDeployButton"] {{display:none;}}
[data-testid="stSidebar"] {{background:{NUIT};}}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] label p,
[data-testid="stSidebar"] h2, [data-testid="stSidebarNav"] span {{color:#fff;}}
.bandeau {{background:linear-gradient(110deg,{NUIT},{BLEU}); color:#fff; border-radius:14px;
           padding:.7rem 1.2rem; font-size:1.3rem; font-weight:700; margin-bottom:.4rem;
           box-shadow:0 6px 18px #0F246033;}}
.bandeau span {{font-size:.85rem; font-weight:400; opacity:.8; margin-left:1rem;}}
.kpi {{background:#fff; border-radius:12px; border:1.5px solid #B9C3DC; border-left:5px solid {BLEU};
       padding:.45rem 1rem; color:{NUIT}; box-shadow:0 4px 14px #0F246014;}}
.kpi .t {{font-size:.75rem; opacity:.65;}}
.kpi .v {{font-size:1.35rem; font-weight:700;}}
</style>
""", unsafe_allow_html=True)


def kpi(col, titre, valeur, couleur=BLEU):
    col.markdown(f'<div class="kpi" style="border-left-color:{couleur}"><div class="t">{titre}</div>'
                 f'<div class="v">{valeur}</div></div>', unsafe_allow_html=True)


with st.sidebar:
    st.header("Paramètres")
    fichier = st.file_uploader("Votre CSV (optionnel)", type="csv")
    csv = fichier is not None
    n = st.slider("Samples", 20, 500, 100, disabled=csv)
    bruit = st.slider("Noise", 0, 100, 20, disabled=csv)
    seed = st.number_input("Seed", 0, 9999, 42, disabled=csv)
    alpha = st.slider("Pas de Newton (α)", 0.1, 2.2, 0.5, 0.1,
                      help="α = 1 : Newton pur, converge en une itération. α > 2 : divergence.")
    iterations = st.slider("Itérations", 1, 50, 10)
    standardiser = st.checkbox("Standardisation", True)
    lr = st.number_input("Learning rate (comparaison GD)", 0.000001, 2.0, 0.1, format="%.6f")
    vitesse = st.select_slider("Vitesse", ["Lente", "Normale", "Rapide"], "Normale")

nom_x, nom_y = "Surface (m²)", "Prix"
if csv:
    df = pd.read_csv(fichier).select_dtypes("number").dropna()
    if df.shape[1] < 2 or len(df) < 2:
        st.error("Le CSV doit contenir au moins 2 colonnes numériques et 2 lignes.")
        st.stop()
    nom_x = st.sidebar.selectbox("Colonne x", df.columns, 0)
    nom_y = st.sidebar.selectbox("Colonne y", df.columns, 1)
    X, y = df[nom_x].to_numpy(float), df[nom_y].to_numpy(float)
else:
    X, y = generate_dataset(n, bruit, int(seed))

mean, std = (X.mean(), X.std() or 1.0) if standardiser else (0.0, 1.0)
Z = (X - mean) / std
ws, bs, cost = newton_method(Z, y, alpha, iterations)
_, _, cost_gd = train(Z, y, lr, iterations)

st.markdown('<div class="bandeau">Newton Lab<span>Régression linéaire avec la méthode '
            'de Newton</span></div>', unsafe_allow_html=True)
if cost[-1] > cost[0]:
    st.error("Divergence : choisissez un pas α inférieur à 2.")
    st.stop()

slopes, intercepts = ws / std, bs - ws * mean / std
slope, intercept = slopes[-1], intercepts[-1]
ss_tot = np.sum((y - y.mean()) ** 2)
r2 = 1 - np.sum((y - slope * X - intercept) ** 2) / ss_tot if ss_tot else 0.0

c1, c2, c3, c4 = st.columns(4)
kpi(c1, "R²", f"{r2:.3f}")
kpi(c2, "MSE finale", f"{cost[-1]:.2f}", VERT)
kpi(c3, "Slope", f"{slope:.3f}", ORANGE)
kpi(c4, "Intercept", f"{intercept:.3f}", CLAIR)


def J(w):
    return np.mean((np.outer(w, Z) + bs[-1] - y) ** 2, axis=1)


w_min = np.linalg.lstsq(np.column_stack([Z, np.ones(len(Z))]), y, rcond=None)[0][0]
portee = np.abs(ws - w_min).max() * 1.15 or 1
grille = np.linspace(w_min - portee, w_min + portee, 100)
couts_w = J(ws)
xs = np.array([X.min(), X.max()])
it = np.arange(len(cost))


def mobiles(i):
    return [
        go.Scatter(x=xs, y=slopes[i] * xs + intercepts[i], mode="lines", line=dict(color=BLEU, width=4)),
        go.Scatter(x=ws[:i + 1], y=couts_w[:i + 1], mode="lines+markers",
                   line_color=ORANGE, marker_size=9),
        go.Scatter(x=it[:i + 1], y=cost[:i + 1], name="Newton", mode="lines+markers",
                   line=dict(color=VERT, width=4)),
    ]


def titre(i):
    return (f"Itération {i}  |  w = {slopes[i]:.3f}  |  b = {intercepts[i]:.3f}"
            f"  |  MSE = {cost[i]:.1f}")


fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08, subplot_titles=(
    "Droite de régression", "Newton sur la courbe du coût", "Coût : Newton vs GD"))
fig.add_trace(go.Scatter(x=X, y=y, mode="markers", marker_color=CLAIR, showlegend=False), 1, 1)
fig.add_trace(go.Scatter(x=grille, y=J(grille), mode="lines", line_color=NUIT, showlegend=False), 1, 2)
for col, trace in enumerate(mobiles(len(ws) - 1), 1):
    trace.showlegend = col == 3
    fig.add_trace(trace, 1, col)
fig.add_trace(go.Scatter(x=np.arange(len(cost_gd)), y=cost_gd, name="Gradient descent",
                         line=dict(color=ORANGE, width=3, dash="dot")), 1, 3)
fig.add_trace(go.Scatter(x=[w_min], y=J(np.array([w_min])), mode="markers+text", text=["Minimum"],
                         textposition="top center", showlegend=False,
                         marker=dict(symbol="star", size=16, color=VERT)), 1, 2)

fig.frames = [go.Frame(name=str(i), data=mobiles(i), traces=[2, 3, 4],
                       layout=dict(title_text=titre(i))) for i in range(len(ws))]

duree = {"Lente": 1200, "Normale": 600, "Rapide": 200}[vitesse]


def anim(ms):
    return dict(frame=dict(duration=ms, redraw=True), transition=dict(duration=0), mode="immediate")


fig.update_layout(
    title=dict(text=titre(len(ws) - 1), x=0.5, xanchor="center", y=0.96, font_size=15),
    height=480, template="plotly_white", paper_bgcolor="#fff",
    font=dict(color=NUIT, family="Sora", size=12), margin=dict(l=40, r=20, t=90, b=130),
    legend=dict(x=1, xanchor="right", y=1, yanchor="top"),
    updatemenus=[dict(type="buttons", direction="left", showactive=False, x=0, xanchor="left",
                      y=0, yanchor="top", pad=dict(t=70), bgcolor="#E8EDFB", bordercolor=BLEU,
                      buttons=[
        dict(label="▶ Lancer", method="animate", args=[None, anim(duree)]),
        dict(label="⏸ Pause", method="animate", args=[[None], anim(0)]),
    ])],
    sliders=[dict(active=len(ws) - 1, x=0.22, len=0.78, y=0, yanchor="top", pad=dict(t=60),
                  bgcolor=BLEU, activebgcolor=ORANGE, currentvalue_visible=False,
                  steps=[dict(label=str(i), method="animate", args=[[str(i)], anim(0)])
                         for i in range(len(ws))])],
)
fig.update_yaxes(range=[y.min() - np.ptp(y) * 0.3, y.max() + np.ptp(y) * 0.3], row=1, col=1)
fig.update_xaxes(title=nom_x, row=1, col=1)
fig.update_xaxes(title="w", row=1, col=2)
fig.update_xaxes(title="Itération", row=1, col=3)
fig.update_yaxes(type="log", row=1, col=3)
st.plotly_chart(fig, use_container_width=True, theme=None)

e1, e2 = st.columns([1, 2])
valeur = e1.number_input(nom_x, value=float(round(X.mean())), step=5.0)
kpi(e2, f"{nom_y} estimé", f"{slope * valeur + intercept:,.2f}" + ("" if csv else " DH"), VERT)