"""Headless, static histogram output shared by the Qt worker and the contest CLI."""

from threading import Lock

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

INK, NOTE, GRID = "#142e40", "#476173", "#dae4eb"
BLUE, TEAL = "#4169af", "#008576"
_DRAW_LOCK = Lock()


def _text(fig, x, y, text, size=11, color=INK, bold=False, **kw):
    fig.text(x, y, text, fontsize=size, color=color, fontweight="bold" if bold else "normal",
             va="center", family="DejaVu Sans", **kw)


def _rule(fig, y):
    fig.add_artist(Rectangle((.044, y), .912, .0014, transform=fig.transFigure, color=GRID, lw=0))


def _axis(fig, box, ymax, ylabel=False):
    ax = fig.add_axes(box)
    ax.set_ylim(0, max(2, ymax * 1.24))
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9fb6bf")
    ax.tick_params(axis="both", colors=NOTE, length=0, pad=5, labelsize=9)
    if ylabel:
        ax.set_ylabel("Parameters", labelpad=7, fontsize=10, color=NOTE)
    return ax


def _bars(ax, x, counts, width, color, size=9):
    bars = ax.bar(x, counts, width=width, color=color, linewidth=0)
    ax.bar_label(bars, labels=[str(c) if c else "" for c in counts],
                 color=INK, padding=2, fontsize=size)


def _detail(fig, rect, first, last, edges, title, ylabel):
    # Endpoints are shared boundaries, except 100% belongs to the final bin.
    values = [v if edges[-1] == 100 else v[v < edges[-1]] for v in (first, last)]
    counts = [np.histogram(v, bins=edges)[0] for v in values]
    ax = _axis(fig, rect, np.max(counts), ylabel)
    mid = (edges[:-1] + edges[1:]) / 2
    step = edges[1] - edges[0]
    for k, color in enumerate((BLUE, TEAL)):
        _bars(ax, mid + (k - .5) * .41 * step, counts[k], step * .39, color)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xticks(edges, [f"{edge:g}" for edge in edges])
    ax.set_title(title, fontsize=11, loc="left", color=NOTE, pad=10)


def _practice(fig, stages):
    n = len(stages)
    _text(fig, .044, .894, "Parameter accuracy against Truth", 21, bold=True)
    _text(fig, .044, .843, "Each bar counts parameters in a 10-point interval. Higher accuracy means a closer estimate.",
          11, NOTE)
    gap = .038
    width = (.888 - gap * (n - 1)) / n
    overview = [np.histogram(v, bins=np.linspace(0, 100, 11))[0] for _, v in stages]
    for i, ((label, values), counts) in enumerate(zip(stages, overview, strict=True)):
        left = .064 + (width + gap) * i
        color = TEAL if i == n - 1 else BLUE if label == "First fit" else "#829aab"
        _text(fig, left, .771, label, 11, bold=True)
        _text(fig, left, .722, f"{values.mean():.3f}%", 17, color, True)
        ax = _axis(fig, [left, .50, width, .18], np.max(overview), not i)
        _bars(ax, np.arange(5, 100, 10), counts, 9.1, color, 8)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
    _rule(fig, .437)
    last = stages[-1][1]
    if n >= 2:
        label, first = stages[-2]
        _text(fig, .044, .394, "Where the estimates changed", 14, bold=True)
        for x, text, color in ((.635, label, BLUE), (.827, stages[-1][0], TEAL)):
            fig.add_artist(Rectangle((x, .386), .012, .017, transform=fig.transFigure, color=color, lw=0))
            _text(fig, x + .019, .394, text, 10, color, True)
        low = min(first.min(), last.min())
        # For accurate fits expand the last percentage point without hiding outliers.
        if low >= 89:
            cut = 99
            start = min(95, int(low))
            left = np.arange(start, cut+1, dtype=float)
        else:
            cut = 90
            start = min(50, int(low//10)*10)
            left = np.arange(start, cut+1, 10, dtype=float)
        _detail(fig, [.064, .135, .377, .178], first, last, left,
                f"Accuracy from {start}% to below {cut}%", True)
        _detail(fig, [.502, .135, .45, .178], first, last, np.linspace(cut, 100, 11),
                f"Accuracy from {cut}% to 100%", False)
        delta = last - first
        _text(fig, .044, .071, f"Mean change   {delta.mean():+.4f} percentage points"
              f"       /       {sum(delta > 0)} closer      {sum(delta < 0)} farther      {sum(delta == 0)} unchanged",
              11, TEAL, True)
    else:
        _text(fig, .044, .376, "Final fit", 14, bold=True)
        _text(fig, .044, .31, f"Median accuracy   {np.median(last):.3f}%      /      "
              f"Lowest accuracy   {last.min():.3f}%      /      Highest accuracy   {last.max():.3f}%", 13)
        _text(fig, .044, .226, "No earlier parameter set was recorded for this run.", 11, NOTE)
    _text(fig, .044, .028, "Stage values are means. Accuracy = 100% × max(0, 1 − |estimate − Truth| / prior σ)."
          "  Interval scores are excluded.", 10, NOTE)


def _uncertainty(fig, ratios):
    _text(fig, .044, .854, "Parameter uncertainty", 21, bold=True)
    _text(fig, .044, .773, "Truth is unavailable. The histogram shows fitted σ relative to prior σ for each parameter.",
          11, NOTE)
    # Let precise fits use the full plot instead of collapsing all fields into one bin.
    order = 10. ** np.floor(np.log10(max(float(ratios.max()), 1e-12)))
    limit = np.ceil(ratios.max() / order * 2.) * order / 2.
    limit = max(limit, ratios.max(), 1e-12)
    counts, edges = np.histogram(ratios, bins=np.linspace(0., limit, 21))
    ax = _axis(fig, [.086, .234, .865, .449], counts.max(), True)
    _bars(ax, (edges[:-1] + edges[1:]) / 2, counts, limit / 21, BLUE, 11)
    ax.set_xlim(0, limit)
    ax.set_xticks(edges[::2], [f"{x:.3g}" for x in edges[::2]])
    ax.set_xlabel("Fitted σ / prior σ", color=NOTE, labelpad=8)
    _rule(fig, .114)
    _text(fig, .044, .062, f"Well identified (< 0.10)   {sum(ratios < .1)}       /       "
          f"Coarse (0.10 to < 0.50)   {sum((ratios >= .1) & (ratios < .5))}       /       "
          f"Not identified (≥ 0.50)   {sum(ratios >= .5)}", 12, TEAL, True)


def draw(path, submission, stages, ratios, digest):
    """Never use pyplot or a Qt canvas in the background calibration worker."""
    with _DRAW_LOCK:
        fig = Figure(figsize=(13.5, 8.6 if stages else 5.8), dpi=144, facecolor="white")
        canvas = FigureCanvasAgg(fig)
        _text(fig, .044, .956 if stages else .946,
              f"TITAN 300     /     {submission['level']}     /     SEED {submission['seed']}", 11, TEAL, True)
        _text(fig, .954, .956 if stages else .946,
              f"{len(ratios)} parameters     /     {submission['images']} images", 11, NOTE, ha="right")
        if stages:
            _practice(fig, stages)
        else:
            _uncertainty(fig, ratios)
        canvas.print_png(str(path), metadata={"SubmissionSHA256": digest})
        fig.clear()
