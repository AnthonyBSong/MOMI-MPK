# Figure style shared by make_figures.py: the black-and-white style of ece4950-defense.pdf.
# Libertinus Serif, three greys with thin black outlines, hatches instead of colour, dotted grey grid,
# left and bottom axes only, short italic row captions on diagrams. Needs matplotlib and the Libertinus
# OpenType fonts (TeX Live: `module load texlive/2024`; or LIBERTINUS_DIR=<folder with the .otf files>).
import glob
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

WHITE, LIGHT, MID, DARK = "white", "0.95", "0.80", "0.55"   # box fills of the defense diagrams
BAR = ["white", "0.90", "0.90", "0.74", "0.74", "0.50"]     # bar fills of the defense chart, in order
HATCH = [None, None, "///", None, "\\\\\\", None]
GRID, TICK, NOTE = "0.60", "0.40", "0.20"
LW = 0.55                                                   # outline width, pt


def _font_dir():
    d = os.environ.get("LIBERTINUS_DIR")
    if d:
        return d
    try:
        return os.path.dirname(subprocess.check_output(["kpsewhich", "LibertinusSerif-Regular.otf"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit("Libertinus fonts not found: `module load texlive/2024` or set LIBERTINUS_DIR")


def setup():
    for f in glob.glob(os.path.join(_font_dir(), "LibertinusSerif-*.otf")):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({
        "font.family": "Libertinus Serif", "font.size": 9, "mathtext.fontset": "custom",
        "mathtext.rm": "Libertinus Serif", "mathtext.it": "Libertinus Serif:italic",
        "mathtext.bf": "Libertinus Serif:bold", "mathtext.cal": "Libertinus Serif:italic",
        "mathtext.sf": "Libertinus Serif", "mathtext.tt": "Libertinus Serif",
        "pdf.fonttype": 42, "axes.linewidth": LW, "hatch.linewidth": 0.4,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linestyle": (0, (1, 2.2)),
        "grid.linewidth": 0.45, "xtick.major.size": 0, "ytick.major.size": 2.5, "ytick.major.width": LW,
        "ytick.color": TICK, "ytick.labelsize": 8, "xtick.labelsize": 9, "axes.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 8, "legend.handlelength": 1.4, "legend.handleheight": 0.9,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def bar(ax, x, h, i, width=0.7, bottom=0, **kw):
    return ax.bar(x, h, width, bottom=bottom, color=BAR[i], hatch=HATCH[i], edgecolor="black", linewidth=LW, **kw)


# Diagram canvas in points: no axes, y grows downwards.
def canvas(width, height):
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text=None, fill=LIGHT, size=8.3, hatch=None, lw=LW, **kw):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor="black", linewidth=lw, hatch=hatch, **kw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center_baseline", fontsize=size)


def arrow(ax, x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>,head_width=0.12,head_length=0.25", lw=0.5, color="black",
                                shrinkA=0, shrinkB=0))


def caption(ax, x, y, text, size=8.3):
    ax.text(x, y, text, style="italic", fontsize=size, ha="left", va="baseline")


def label(ax, x, y, text, size=8.3, ha="left", color="black", **kw):
    ax.text(x, y, text, fontsize=size, ha=ha, va="center_baseline", color=color, **kw)


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name + ".pdf"))
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=300)
    plt.close(fig)
