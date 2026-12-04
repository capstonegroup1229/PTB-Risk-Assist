"""Matplotlib figures shared by the app screens and the PDF report (uses Figure objects, not pyplot state)."""
import io

from matplotlib.figure import Figure

UP, DOWN, INK, MUTED = "#c0392b", "#2e86c1", "#1e293b", "#64748b"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1"); ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors=INK, labelsize=8.5)


def shap_figure(contrib, n=12, fig=None, title=None):
    """Horizontal bars: each protein's push on the risk score (red raises, blue lowers)."""
    fig = fig or Figure(figsize=(6.4, 4.6), dpi=100)
    fig.clear()
    ax = fig.add_subplot(111)
    t = contrib.head(n).iloc[::-1]
    vals = t.contribution.values
    ax.barh(t.label, vals, color=[UP if v > 0 else DOWN for v in vals], height=0.62)
    xmax = max(abs(vals).max() * 1.55, 0.05)
    ax.set_xlim(-xmax, xmax)
    for y, (v, lvl) in enumerate(zip(vals, t.value)):
        ax.text(v + (0.012 * xmax if v >= 0 else -0.012 * xmax), y, f"{lvl:.2f}", va="center", fontsize=7.5,
                ha="left" if v >= 0 else "right", color=MUTED)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("contribution to risk score   (red = raises risk · blue = lowers risk · grey text = protein level)",
                  fontsize=8, color=MUTED)
    if title:
        ax.set_title(title, fontsize=10.5, color=INK, loc="left", fontweight="bold")
    _style(ax)
    fig.tight_layout()
    return fig


def importance_figure(proteins, labels, n=15, fig=None):
    """Global importance: mean |SHAP| over training women."""
    fig = fig or Figure(figsize=(6.4, 5.0), dpi=100)
    fig.clear()
    ax = fig.add_subplot(111)
    order = proteins.mean_abs_shap.sort_values(ascending=False).index[:n][::-1]
    ax.barh([labels[i] for i in order], proteins.mean_abs_shap[order],
            color=[UP if proteins.direction[i].endswith("higher risk") else DOWN for i in order], height=0.62)
    ax.set_xlabel("mean |SHAP| on training women   (red: higher level raises risk · blue: lowers it)", fontsize=8, color=MUTED)
    ax.set_title("Proteins the model relies on most", fontsize=10.5, color=INK, loc="left", fontweight="bold")
    _style(ax)
    fig.tight_layout()
    return fig


def figure_png(fig, dpi=200):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    return buf.getvalue()
