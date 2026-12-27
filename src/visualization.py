import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BLUE, RED = "#3b82f6", "#ef4444"


def cost_surface(X, y, ws, bs, best_w, best_b, size=80):
    def axis(path, best):
        half = max(np.abs(path - best).max(), 1e-6) * 1.2
        return np.linspace(best - half, best + half, size)

    gw, gb = axis(ws, best_w), axis(bs, best_b)
    W, B = np.meshgrid(gw, gb)
    # MSE expanded, so the grid does not depend on the number of samples
    J = (W**2 * np.mean(X**2) + B**2 + np.mean(y**2) + 2 * W * B * X.mean()
         - 2 * W * np.mean(X * y) - 2 * B * y.mean())
    return gw, gb, np.log10(np.maximum(J, 1e-9))


def journey(x, y, X_model, ws, bs, cost, labels, duration):
    """One animation, three synchronized views of the same training."""
    last = len(ws) - 1
    steps = np.unique(np.r_[np.arange(min(20, last)),
                            np.geomspace(min(20, last), last, 30).round().astype(int)])
    best_w, best_b = np.polyfit(X_model, y, 1)
    gw, gb, J = cost_surface(X_model, y, ws, bs, best_w, best_b)
    ends = [np.argmin(x), np.argmax(x)]

    def moving(i):
        path = steps[steps <= i]
        return [
            go.Scatter(x=x[ends], y=ws[i] * X_model[ends] + bs[i], mode="lines",
                       line=dict(color=RED, width=4)),
            go.Scatter(x=ws[path], y=bs[path], mode="lines+markers",
                       line=dict(color=RED), marker=dict(size=6)),
            go.Scatter(x=np.arange(i + 1), y=cost[:i + 1], mode="lines",
                       line=dict(color=BLUE, width=3)),
        ]

    fig = make_subplots(
        rows=2, cols=2, specs=[[{}, {}], [{"colspan": 2}, None]],
        row_heights=[0.65, 0.35], vertical_spacing=0.13,
        subplot_titles=("The model", "The descent (seen from above)", "The error (MSE, log scale)"),
    )
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", marker=dict(color=BLUE, opacity=0.6)), 1, 1)
    fig.add_trace(go.Contour(x=gw, y=gb, z=J, ncontours=25, colorscale="Viridis", showscale=False,
                             hoverinfo="skip"), 1, 2)
    fig.add_trace(go.Scatter(x=[best_w], y=[best_b], mode="markers",
                             marker=dict(symbol="star", size=16, color="white")), 1, 2)
    positions = [(1, 1), (1, 2), (2, 1)]
    for trace, (r, c) in zip(moving(0), positions):
        fig.add_trace(trace, r, c)

    frames = []
    for i in steps:
        data = moving(i)
        data[0].update(xaxis="x", yaxis="y")
        data[1].update(xaxis="x2", yaxis="y2")
        data[2].update(xaxis="x3", yaxis="y3")
        frames.append(go.Frame(data=data, traces=[3, 4, 5], name=str(i)))
    fig.frames = frames

    line_values = np.concatenate([y] + [f.data[0].y for f in frames])
    pad = 0.05 * np.ptp(line_values)
    fig.update_xaxes(title_text=labels[0], row=1, col=1)
    fig.update_yaxes(title_text=labels[1], range=[line_values.min() - pad, line_values.max() + pad], row=1, col=1)
    fig.update_xaxes(title_text="w", range=[gw[0], gw[-1]], row=1, col=2)
    fig.update_yaxes(title_text="b", range=[gb[0], gb[-1]], row=1, col=2)
    fig.update_xaxes(title_text="Iteration", range=[0, last], row=2, col=1)
    fig.update_yaxes(type="log", range=[np.log10(max(cost.min(), 1e-9)) - 0.1,
                                        np.log10(max(cost.max(), 1e-9)) + 0.1], row=2, col=1)

    play = {"frame": {"duration": duration, "redraw": True}, "fromcurrent": True,
            "transition": {"duration": duration // 2}}
    stop = {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}
    fig.update_layout(
        height=750, showlegend=False, margin=dict(t=40, b=10),
        updatemenus=[{"type": "buttons", "direction": "left", "x": 0, "y": -0.13, "xanchor": "left",
                      "buttons": [{"label": "▶ Play", "method": "animate", "args": [None, play]},
                                  {"label": "⏸ Pause", "method": "animate", "args": [[None], stop]}]}],
        sliders=[{"x": 0.18, "len": 0.82, "y": -0.11, "currentvalue": {"prefix": "Iteration: "},
                  "steps": [{"label": str(i), "method": "animate", "args": [[str(i)], stop]} for i in steps]}],
    )
    return fig
