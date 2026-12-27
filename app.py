import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.data import generate_dataset
from src.training import train, diverged

NUIT, BLEU, CLAIR, VERT, ORANGE = "#0F2460", "#2459D6", "#8FA3DC", "#17A57A", "#F08C2E"

st.set_page_config(page_title="Gradient Descent Lab", page_icon="📉", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap');
.stApp {{background:#EEF1F8; font-family:'Sora',sans-serif;}}
.block-container {{padding:.8rem 1.5rem 0;}}
[data-testid="stHeader"] {{background:transparent; height:0;}}
[data-testid="stSidebar"] {{background:{NUIT};}}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] label p,
[data-testid="stSidebar"] h2 {{color:#fff;}}
.bandeau {{background:linear-gradient(110deg,{NUIT},{BLEU}); color:#fff; border-radius:14px;
           padding:.7rem 1.2rem; font-size:1.3rem; font-weight:700; margin-bottom:.6rem;}}
.bandeau span {{font-size:.85rem; font-weight:400; opacity:.8; margin-left:1rem;}}
.kpi {{background:#fff; border-radius:12px; border-left:5px solid {BLEU}; padding:.45rem 1rem;
       color:{NUIT}; box-shadow:0 4px 14px #0F246014;}}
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
    lr = st.number_input("Learning rate", 0.000001, 2.0, 0.1, format="%.6f")
    iterations = st.slider("Itérations", 10, 2000, 100)
    standardiser = st.checkbox("Standardisation", True)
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
ws, bs, cost = train(Z, y, lr, iterations)

st.markdown('<div class="bandeau">Gradient Descent Lab<span>Régression linéaire, '
            'itération par itération</span></div>', unsafe_allow_html=True)
if diverged(cost):
    st.error("Divergence : baissez le learning rate ou activez la standardisation.")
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

# ---------- Animation des 3 graphes ----------
def J(w):
    return np.mean((np.outer(w, Z) + bs[-1] - y) ** 2, axis=1)


portee = np.abs(ws - ws[-1]).max() * 1.15 or 1
grille = np.linspace(ws[-1] - portee, ws[-1] + portee, 100)
couts_w = J(ws)
xs = np.array([X.min(), X.max()])
it = np.arange(len(cost))


def mobiles(i):
    return [
        go.Scatter(x=xs, y=slopes[i] * xs + intercepts[i], mode="lines", line=dict(color=BLEU, width=4)),
        go.Scatter(x=ws[:i + 1], y=couts_w[:i + 1], mode="lines+markers",
                   line_color=ORANGE, marker_size=8),
        go.Scatter(x=it[:i + 1], y=cost[:i + 1], mode="lines", line=dict(color=VERT, width=4)),
    ]


def legende(i):
    return dict(text=f"Itération {i}  |  w = {slopes[i]:.3f}  |  b = {intercepts[i]:.3f}"
                     f"  |  MSE = {cost[i]:.1f}", x=0.5, xanchor="center", font_size=15)


fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.06, subplot_titles=(
    "Droite de régression", "Descente sur la courbe du coût", "Coût par itération"))
fig.add_trace(go.Scatter(x=X, y=y, mode="markers", marker_color=CLAIR), 1, 1)
fig.add_trace(go.Scatter(x=grille, y=J(grille), mode="lines", line_color=NUIT), 1, 2)
for col, trace in enumerate(mobiles(len(ws) - 1), 1):
    fig.add_trace(trace, 1, col)

# Plus d'images au début, là où le modèle change le plus
etapes = np.unique(np.r_[0, np.geomspace(1, len(ws) - 1, 40).astype(int)])
fig.frames = [go.Frame(name=str(i), data=mobiles(i), traces=[2, 3, 4],
                       layout=dict(title=legende(i))) for i in etapes]

duree = {"Lente": 600, "Normale": 250, "Rapide": 80}[vitesse]


def anim(ms):
    return dict(frame=dict(duration=ms, redraw=True), transition=dict(duration=0), mode="immediate")


fig.update_layout(
    title=dict(**legende(len(ws) - 1), y=0.97, yanchor="top"),
    height=470, showlegend=False, template="plotly_white",
    paper_bgcolor="#fff", font=dict(color=NUIT, family="Sora", size=12),
    margin=dict(l=40, r=20, t=100, b=120),
    updatemenus=[dict(type="buttons", direction="left", showactive=False,
                      x=0, xanchor="left", y=0, yanchor="top", pad=dict(t=65),
                      buttons=[
        dict(label="▶ Lancer", method="animate", args=[None, anim(duree)]),
        dict(label="⏸ Pause", method="animate", args=[[None], anim(0)]),
    ])],
    sliders=[dict(active=len(etapes) - 1, x=0.22, len=0.78, y=0, yanchor="top",
                  pad=dict(t=55), currentvalue_visible=False,
                  ticklen=0, minorticklen=0, font=dict(size=1, color="rgba(0,0,0,0)"),
                  steps=[dict(label=str(i), method="animate", args=[[str(i)], anim(0)])
                         for i in etapes])],
)
fig.update_yaxes(range=[y.min() - np.ptp(y) * 0.3, y.max() + np.ptp(y) * 0.3], row=1, col=1)
fig.update_xaxes(title=nom_x, row=1, col=1)
fig.update_xaxes(title="w", row=1, col=2)
fig.update_xaxes(title="Itération", range=[0, len(cost)], row=1, col=3)
fig.update_yaxes(type="log", row=1, col=3)
# ---------- Un cadre pour chaque élément ----------
st.markdown("""<style>
.kpi {border:1.5px solid #B9C3DC; border-left-width:5px;}
.bandeau {margin-bottom:.2rem;}
</style>""", unsafe_allow_html=True)


def cadre(x0, x1, y0, y1):
    return dict(type="rect", xref="paper", yref="paper", x0=x0, x1=x1, y0=y0, y1=y1,
                layer="below", fillcolor="#fff", line=dict(color="#B9C3DC", width=1.5))


fig.update_layout(
    height=480, margin=dict(l=2, r=2, t=2, b=2), paper_bgcolor="rgba(0,0,0,0)",
    title=dict(y=0.945, yanchor="middle"),
    shapes=[
        cadre(0, 1, 0.89, 1),          # informations de l'itération
        cadre(0, 0.325, 0.16, 0.87),   # graphe 1
        cadre(0.3375, 0.6625, 0.16, 0.87),  # graphe 2
        cadre(0.675, 1, 0.16, 0.87),   # graphe 3
        cadre(0, 1, 0, 0.14),          # boutons et slider
    ],
    updatemenus=[dict(x=0.01, y=0.07, yanchor="middle", pad=dict(t=0))],
    sliders=[dict(x=0.19, len=0.79, y=0.07, yanchor="middle", pad=dict(t=0, b=0))],
)

domaines = [(0.05, 0.31), (0.39, 0.65), (0.728, 0.985)]
for col, domaine in enumerate(domaines, 1):
    fig.update_xaxes(domain=domaine, automargin=False, row=1, col=col)
    fig.update_yaxes(domain=(0.31, 0.75), automargin=False, row=1, col=col)

for titre, centre in zip(fig.layout.annotations, (0.1625, 0.5, 0.8375)):
    titre.update(x=centre, y=0.815, yanchor="middle")

fig.update_yaxes(dtick=1, row=1, col=3)
# ---------- Finitions ----------
st.markdown("""<style>
[data-testid="stAppDeployButton"] {display:none;}
.bandeau {box-shadow:0 6px 18px #0F246033;}
.kpi {transition:.2s;}
.kpi:hover {transform:translateY(-3px); box-shadow:0 8px 20px #0F246026;}
</style>""", unsafe_allow_html=True)

fig.update_layout(plot_bgcolor="#fff", hoverlabel=dict(bgcolor=NUIT, font_color="#fff"))
fig.update_xaxes(gridcolor="#E6E9F2", zeroline=False)
fig.update_yaxes(gridcolor="#E6E9F2", zeroline=False)
fig.update_layout(
    updatemenus=[dict(bgcolor="#E8EDFB", bordercolor=BLEU, font=dict(color=NUIT, size=13))],
    sliders=[dict(bgcolor=BLEU, activebgcolor=ORANGE, bordercolor=BLEU)],
)

# Étoile sur le minimum : l'objectif de la descente
w_min = np.dot(Z, y - bs[-1]) / np.dot(Z, Z)
fig.add_trace(go.Scatter(x=[w_min], y=J(np.array([w_min])), mode="markers+text",
                         text=["Minimum"], textposition="top center",
                         marker=dict(symbol="star", size=16, color=VERT)), 1, 2)
st.plotly_chart(fig, use_container_width=True, theme=None)

# ---------- Estimation ----------
e1, e2 = st.columns([1, 2])
valeur = e1.number_input(nom_x, value=float(round(X.mean())), step=5.0)
kpi(e2, f"{nom_y} estimé", f"{slope * valeur + intercept:,.2f}" + ("" if csv else " DH"), VERT)