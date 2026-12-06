"""The poster's three figures (poster/build_poster.py places them).

- example_board.png: the paper's Figure 1 (figures/example-board.tex in the
  thesis repo), redrawn with the same words, colors and layout.
- win_rates.png: win rate against Claude Sonnet 5.5 as the opposing
  spymaster, Sonnet guessing for both teams, 100 boards each played twice
  (thesis Sections 3.5, 4.6 and 5.3), with the 95% intervals reported there.
- value_heatmap.png: V(a, b) (the last round, V_4) from cache/policy_iteration/gbt/V_round4.npz,
  the paper's Table 3, in the paper's green/red.
- eq_*.png: the displayed equations, typeset by matplotlib's mathtext in
  Computer Modern (LaTeX's font; no LaTeX install needed) at 8 pt, cropped
  tight. build_poster.py leaves a gap for each in its section's text.

Each figure is drawn at its size on the 10 x 7.5 in slide, so its text sizes
match the slide's (body text is 7 pt there).

    python poster/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyBboxPatch, PathPatch  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "poster" / "figures"
NAVY = "#002060"
INK = "#222222"
DPI = 600

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 5.5, "axes.edgecolor": "#888888",
                     "axes.linewidth": 0.4, "xtick.major.width": 0.4, "ytick.major.width": 0.4,
                     "xtick.major.size": 2, "ytick.major.size": 2, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

BOARD = [("WHALE", "red"), ("BANK", "blue"), ("PAPER", "neutral"), ("CROWN", "red"), ("STAR", "blue"),
         ("ORGAN", "blue"), ("SHIP", "red"), ("PIRATE", "assassin"), ("SPRING", "neutral"), ("MOON", "red"),
         ("GLASS", "neutral"), ("LION", "blue"), ("WAVE", "red"), ("BEACH", "blue"), ("KNIGHT", "red"),
         ("HORSE", "neutral"), ("PIANO", "red"), ("CASTLE", "blue"), ("FIELD", "neutral"), ("APPLE", "red"),
         ("BOOT", "blue"), ("CLOCK", "neutral"), ("ENGINE", "red"), ("TRAIN", "blue"), ("PEN", "neutral")]
CARD = {"red": "#CC3E34", "blue": "#2E68BA", "neutral": "#DEC99E", "assassin": "#262626"}


def example_board(w: float, h: float) -> None:
    """The thesis TikZ figure: card pitch 1.46 x 0.9 (cm), card 0.94 x 0.8,
    white strip 0.78 x 0.3 below the card's centre."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-4.5, 0.5)
    ax.axis("off")
    sx = 1.0                       # x unit (1.46 cm) ; y unit is 0.9 cm -> aspect handled by figsize
    for i, (word, role) in enumerate(BOARD):
        c, r = i % 5, i // 5
        x0, y0 = c - 0.47 * sx, -r - 0.4
        ax.add_patch(FancyBboxPatch((x0, y0), 0.94, 0.8, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=CARD[role], ec="#8c8c8c", lw=0.3))
        ax.add_patch(FancyBboxPatch((c - 0.39, -r - 0.27), 0.78, 0.30, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc="white", ec="none"))
        ax.text(c, -r - 0.12, word, ha="center", va="center", fontsize=5.2, fontweight="bold", color="#111111")
    fig.savefig(OUT / "example_board.png", dpi=DPI, transparent=True)
    plt.close(fig)


def win_rates(w: float, h: float) -> None:
    names = ["Idea 1\nGaussian model", "Idea 2\nGBT model", "Idea 3\npolicy iteration"]
    rate = np.array([34.0, 49.0, 60.5])
    lo = np.array([28.0, 42.5, 54.0])
    hi = np.array([40.0, 55.5, 67.0])
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=0.13, right=0.98, top=1 - 0.06 / h, bottom=0.30 / h)
    x = np.arange(3)
    ax.bar(x, rate, width=0.55, color=["#8A9BC0", "#4A6194", NAVY], zorder=2)
    eb = ax.errorbar(x, rate, yerr=[rate - lo, hi - rate], fmt="none", ecolor=INK, elinewidth=0.6, capsize=2,
                     capthick=0.6, zorder=3)
    # A white halo keeps the interval visible where it crosses a dark bar.
    for artist in [*eb.lines[1], *eb.lines[2]]:
        artist.set_path_effects([pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()])
    ax.axhline(50, color="#888888", lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.text(-0.42, 51, "50%", ha="left", va="bottom", fontsize=4.8, color="#666666")
    for xi, r, h_ in zip(x, rate, hi):
        ax.text(xi, h_ + 1.5, f"{r:.1f}%", ha="center", va="bottom", fontsize=5.5, fontweight="bold")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 80)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("win rate (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    fig.savefig(OUT / "win_rates.png", dpi=DPI, transparent=True)
    plt.close(fig)


def value_heatmap(w: float, h: float) -> None:
    V = np.load(ROOT / "cache" / "policy_iteration" / "gbt" / "V_round4.npz")["V"]
    order = list(range(9, 0, -1))
    M = V[np.ix_(order, order)]                    # rows a = 9..1, columns b = 9..1
    cmap = LinearSegmentedColormap.from_list("winlose", ["#D73027", "#FFFFFF", "#1A9850"])
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=0.10, right=0.995, top=0.84, bottom=0.02)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(9):
        for j in range(9):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    fontsize=5.2, color=INK)
    ax.set_xticks(range(9), order)
    ax.set_yticks(range(9), order)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("opponent's words left, b", labelpad=2)
    ax.set_ylabel("our words left, a", labelpad=2)
    ax.tick_params(length=0, pad=1.5)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(OUT / "value_heatmap.png", dpi=DPI, transparent=True)
    plt.close(fig)


# -- equations --------------------------------------------------------------------

EQ_PT = 8.0          # equation text size (body text is 7 pt)
EQUATIONS = {
    "eq_noise": r"$\hat{s}(x) = s(x) + \varepsilon(x), \qquad \varepsilon(x) \sim \mathcal{N}(0, \sigma^2)$",
    "eq_win": r"$W(c, k) = \sum_{\mathrm{outcomes}} P(\mathrm{outcome})\,\left(1 - V(b', a - n)\right)$",
}
REWARD_ROWS = [("1", "if $x$ is ours"), ("-0.2", "if $x$ is neutral"), ("-1", "if $x$ is the opponent's"),
               ("-10", "if $x$ is the assassin")]


def _save_tight(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=DPI, transparent=True, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def equation(name: str, tex: str) -> None:
    fig = plt.figure(figsize=(4, 0.5))
    fig.text(0, 0.5, tex, fontsize=EQ_PT, va="center", math_fontfamily="cm")
    _save_tight(fig, name)


def reward_cases() -> None:
    """R(x) as a LaTeX cases block: mathtext has no cases environment, so the
    brace is a Computer Modern brace glyph stretched to the rows' height."""
    rc = {"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
          "axes.formatter.use_mathtext": True}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(1.98, 0.54))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1.98)
        ax.set_ylim(0, 0.54)
        ax.axis("off")
        pt = 1 / 72                                 # inches per point
        row = 1.12 * EQ_PT * pt
        top = 0.27 + 1.5 * row
        ax.text(0.0, 0.27, r"$R(x) =$", fontsize=EQ_PT, va="center", ha="left", math_fontfamily="cm")
        # brace: a "{" path, scaled to span the four rows
        tp = TextPath((0, 0), r"$\{$", size=EQ_PT * pt, prop=FontProperties(math_fontfamily="cm"))
        ext = tp.get_extents()
        h = 4 * row
        sy = h / ext.height
        tr = Affine2D().translate(-ext.x0, -ext.y0).scale(min(sy, 1.6), sy).translate(0.39, 0.27 - h / 2)
        ax.add_patch(PathPatch(tr.transform_path(tp), fc=INK, ec="none"))
        for i, (v, cond) in enumerate(REWARD_ROWS):
            y = top - i * row
            ax.text(0.76, y, f"${v.replace('-', '{-}')}$", fontsize=EQ_PT, va="center", ha="right",
                    math_fontfamily="cm")
            ax.text(0.88, y, cond, fontsize=EQ_PT, va="center", ha="left", math_fontfamily="cm")
        _save_tight(fig, "eq_reward")


def equations() -> None:
    for name, tex in EQUATIONS.items():
        equation(name, tex)
    reward_cases()


# Sizes on the slide (inches); build_poster.py uses the same numbers.
SIZES = {"example_board": (2.50, 1.55), "win_rates": (2.78, 2.20), "value_heatmap": (2.95, 1.72)}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    example_board(*SIZES["example_board"])
    win_rates(*SIZES["win_rates"])
    value_heatmap(*SIZES["value_heatmap"])
    equations()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
