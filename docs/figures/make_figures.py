"""Draw the README figures from the saved results.

Every number comes from a file in ``results/``; nothing is typed in by hand.
Each figure is written twice, for light and dark page themes::

    python docs/figures/make_figures.py

The colours follow a validated categorical palette (two slots, checked for
colour-blind separation and contrast on both surfaces).
"""
from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FONT = 'system-ui, -apple-system, &quot;Segoe UI&quot;, Helvetica, Arial, sans-serif'

THEMES = {
    "light": dict(surface="#ffffff", border="#e1e4e8", ink="#191919", ink2="#666666",
                  grid="#e7e7e7", axis="#c2c2c2", s1="#257de0", s2="#f47230",
                  box="#f6f8fa", accent_box="#eaf2fd"),
    "dark": dict(surface="#191919", border="#30363d", ink="#efefef", ink2="#9c9c9c",
                 grid="#303030", axis="#474747", s1="#338ced", s2="#e76624",
                 box="#222426", accent_box="#16283f"),
}


def load(rel):
    return json.loads((ROOT / rel).read_text())


class Svg:
    def __init__(self, w, h, t):
        self.w, self.h, self.t = w, h, t
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{FONT}" role="img">',
            f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{t["surface"]}" '
            f'stroke="{t["border"]}"/>',
        ]

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=12, color=None, weight=400, anchor="start", baseline="auto"):
        color = color or self.t["ink"]
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{color}" '
                 f'text-anchor="{anchor}" dominant-baseline="{baseline}">{escape(s)}</text>')

    def line(self, x1, y1, x2, y2, color, width=1, dash=None, cap="butt"):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
                 f'stroke-width="{width}" stroke-linecap="{cap}"{d}/>')

    def dot(self, x, y, color, r=4.5):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{self.t["surface"]}" '
                 f'stroke-width="2"/>')

    def hbar(self, x0, y, length, height, color):
        """Horizontal bar, square at the baseline, 4px rounded at the data end."""
        r = min(4, length / 2, height / 2)
        x1 = x0 + length
        self.add(f'<path d="M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} '
                 f'V{y + height - r:.1f} Q{x1:.1f},{y + height:.1f} {x1 - r:.1f},{y + height:.1f} '
                 f'H{x0:.1f} Z" fill="{color}"/>')

    def vbar(self, x, y0, width, length, color):
        """Vertical bar growing up from baseline y0."""
        r = min(4, length / 2, width / 2)
        y1 = y0 - length
        self.add(f'<path d="M{x:.1f},{y0:.1f} V{y1 + r:.1f} Q{x:.1f},{y1:.1f} {x + r:.1f},{y1:.1f} '
                 f'H{x + width - r:.1f} Q{x + width:.1f},{y1:.1f} {x + width:.1f},{y1 + r:.1f} '
                 f'V{y0:.1f} Z" fill="{color}"/>')

    def header(self, title, subtitle):
        self.text(24, 34, title, 16, weight=600)
        self.text(24, 55, subtitle, 12.5, self.t["ink2"])

    def legend(self, x, y, items):
        for label, color in items:
            self.add(f'<rect x="{x:.1f}" y="{y - 9:.1f}" width="10" height="10" rx="2" fill="{color}"/>')
            self.text(x + 16, y, label, 12, self.t["ink2"])
            x += 16 + 7.0 * len(label) + 22

    def save(self, name, mode):
        self.parts.append("</svg>")
        (OUT / f"{name}-{mode}.svg").write_text("\n".join(self.parts) + "\n")


def pct(v):
    return f"{100 * v:.1f}%"


# --------------------------------------------------------------------- figures
def sensors(t, mode):
    r = load("results/muscle/sensors.json")["results"]
    rows = [("Spoken aloud", None, None),
            ("2 mouth electrodes", "pronounced", "mouth"),
            ("8 face electrodes", "pronounced", "face"),
            ("128-channel EEG cap", "pronounced", "eeg"),
            ("Imagined only", None, None),
            ("2 mouth electrodes", "inner_speech", "mouth"),
            ("128-channel EEG cap", "inner_speech", "eeg")]
    W, H = 760, 390
    s = Svg(W, H, t)
    s.header("Two electrodes by the mouth read spoken words better than a full EEG cap",
             "Which of 4 words, filter-bank LDA, on a recording day the decoder never saw. Dots are the 10 people.")
    s.text(W - 24, 84, "Mean", 12, t["ink2"], weight=600, anchor="end")
    x0, x1 = 200, W - 100
    X = lambda v: x0 + (x1 - x0) * v  # noqa: E731
    top, bottom = 96, H - 44
    for v in np.arange(0, 1.01, 0.25):
        s.line(X(v), top, X(v), bottom, t["grid"])
        s.text(X(v), bottom + 18, f"{v:.0%}", 12, t["ink2"], anchor="middle")
    y = top + 20
    for label, cond, key in rows:
        if cond is None:
            s.text(24, y + 4, label, 12, t["ink2"], weight=600)
            y += 26
            continue
        acc = np.array([r[cond][p][key] for p in sorted(r[cond], key=int)])
        color = t["s1"] if cond == "pronounced" else t["s2"]
        s.text(24, y + 4, label, 13)
        jitter = np.linspace(-6, 6, len(acc))
        for a, j in zip(acc, jitter):
            s.dot(X(a), y + j, color, r=4)
        m = acc.mean()
        s.line(X(m), y - 12, X(m), y + 12, t["ink"], 2.5, cap="round")
        s.text(W - 24, y + 4, pct(m), 12.5, weight=600, anchor="end")
        y += 36
    s.line(X(0.25), top, X(0.25), bottom, t["ink2"], 1.5, dash="6 4")
    s.text(X(0.25) + 6, top + 2, "Chance 25%", 11.5, t["ink2"], baseline="hanging")
    s.save("sensors", mode)


def calibration(t, mode):
    p = load("results/muscle/practical.json")["results"]["practical"]["pronounced"]
    keys = [("2 attempts per word per training day", 2), ("4 attempts per word per training day", 4),
            ("8 attempts per word per training day", 8), ("all attempts", 10)]
    people = sorted(p, key=int)
    mean = [np.mean([p[q][k] for q in people]) for k, _ in keys]
    low = [np.min([p[q][k] for q in people]) for k, _ in keys]
    xs = [n for _, n in keys]
    W, H = 760, 360
    s = Svg(W, H, t)
    s.header("About 5 minutes of calibration is enough",
             "Spoken words, 2 mouth electrodes, recording day held out. Attempts recorded per word on each of 2 days.")
    s.legend(24, 84, [("Average of 10 people", t["s1"]), ("Lowest person", t["s2"])])
    x0, x1, top, bottom = 70, W - 150, 110, H - 50
    X = lambda n: x0 + (x1 - x0) * (n - 2) / 8  # noqa: E731
    Y = lambda v: bottom - (bottom - top) * (v - 0.5) / 0.5  # noqa: E731
    for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        s.line(x0, Y(v), x1, Y(v), t["grid"])
        s.text(x0 - 10, Y(v) + 4, f"{v:.0%}", 12, t["ink2"], anchor="end")
    for n, lab in zip(xs, ["2", "4", "8", "All (about 10)"]):
        s.text(X(n), bottom + 20, lab, 12, t["ink2"], anchor="middle")
    s.line(X(8), top - 6, X(8), bottom, t["ink2"], 1.5, dash="6 4")
    s.text(X(8) - 6, top - 2, "8 per word: 64 attempts, about 5 minutes", 11.5, t["ink2"], anchor="end",
           baseline="hanging")
    for vals, color in ((mean, t["s1"]), (low, t["s2"])):
        pts = " ".join(f"{X(n):.1f},{Y(v):.1f}" for n, v in zip(xs, vals))
        s.add(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" '
              f'stroke-linejoin="round" stroke-linecap="round"/>')
        for n, v in zip(xs, vals):
            s.dot(X(n), Y(v), color)
    s.text(X(10) + 12, Y(mean[-1]) + 4, f"Average {pct(mean[-1])}", 12.5, weight=600)
    s.text(X(10) + 12, Y(low[-1]) + 4, f"Lowest {pct(low[-1])}", 12.5, weight=600)
    s.text(X(2) + 10, Y(mean[0]) - 10, pct(mean[0]), 12)
    s.text(X(2) + 10, Y(low[0]) + 18, pct(low[0]), 12)
    s.save("calibration", mode)


def yes_no(t, mode):
    d = load("results/speller/yes_no_minirocket.json")["people"]
    people = sorted(d, key=int)
    acc = np.array([d[q]["right"] for q in people])
    att = np.mean([d[q]["attempts per answer"] for q in people])
    W, H = 760, 340
    s = Svg(W, H, t)
    s.header(f"Yes / no answers were right {pct(acc.mean())} of the time",
             f"Spoken words, 2 mouth electrodes, MiniRocket, each recording day replayed live. "
             f"{att:.2f} attempts per answer.")
    x0, x1, top, bottom = 70, W - 100, 100, H - 50
    Y = lambda v: bottom - (bottom - top) * v  # noqa: E731
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        s.line(x0, Y(v), x1, Y(v), t["grid"] if v else t["axis"])
        s.text(x0 - 10, Y(v) + 4, f"{v:.0%}", 12, t["ink2"], anchor="end")
    band = (x1 - x0) / len(acc)
    bw = 24
    lo = int(np.argmin(acc))
    for i, (q, a) in enumerate(zip(people, acc)):
        cx = x0 + band * (i + 0.5)
        s.vbar(cx - bw / 2, Y(0), bw, Y(0) - Y(a), t["s1"])
        s.text(cx, bottom + 20, f"Person {q}", 11.5, t["ink2"], anchor="middle")
        if i == lo:
            s.text(cx, Y(a) - 8, f"Lowest {pct(a)}", 12, weight=600, anchor="middle")
    s.line(x0, Y(0.5), x1, Y(0.5), t["ink2"], 1.5, dash="6 4")
    s.text(x1 + 8, Y(0.5) + 4, "Chance 50%", 11.5, t["ink2"])
    s.save("yes_no", mode)


def phrases(t, mode):
    eeg = load("results/speller/pronounced.json")["results"]
    mouth = load("results/speller/pronounced_mouth.json")["results"]

    def m(r, k):
        return float(np.mean([r[q][k]["phrases_per_minute"] for q in r]))
    rocket = load("results/speller/pronounced_mouth_minirocket.json")["results"]
    rows = [("128-channel EEG cap", m(eeg, "fixed"), m(eeg, "warm-up + learning")),
            ("2 mouth electrodes", m(mouth, "fixed"), m(mouth, "warm-up + learning")),
            ("Same, MiniRocket", m(rocket, "fixed"), None)]
    W, H = 760, 350
    s = Svg(W, H, t)
    s.header(f"The phrase board is {m(rocket, 'fixed') / m(eeg, 'fixed'):.0f} times faster on two mouth "
             "electrodes",
             "Right phrases per minute on replayed recording days, average of 10 people. Warm-up minute not counted.")
    s.legend(24, 84, [("Decoder from earlier days", t["s1"]), ("Plus daily warm-up and learning", t["s2"])])
    x0, x1, top, bottom = 200, W - 80, 104, H - 44
    vmax = 4.0
    X = lambda v: x0 + (x1 - x0) * v / vmax  # noqa: E731
    for v in (0, 1, 2, 3, 4):
        s.line(X(v), top, X(v), bottom, t["grid"] if v else t["axis"])
        s.text(X(v), bottom + 18, f"{v}", 12, t["ink2"], anchor="middle")
    y = top + 14
    for label, a, b in rows:
        s.text(24, y + 22, label, 13)
        for v, color, dy in ((a, t["s1"], 0), (b, t["s2"], 26)):
            if v is None:
                continue
            s.hbar(X(0), y + dy, X(v) - X(0), 22, color)
            s.text(X(v) + 8, y + dy + 15, f"{v:.2f}", 12.5, weight=600)
        y += 70
    s.save("phrases_per_minute", mode)


def minirocket(t, mode):
    d = load("results/muscle/minirocket.json")["pronounced"]["people"]
    people = sorted(d, key=int)
    old = np.array([d[q]["filterbank"] for q in people])
    new = np.array([d[q]["minirocket"] for q in people])
    W, H = 760, 400
    s = Svg(W, H, t)
    s.header(f"MiniRocket reads the same two electrodes better: {pct(old.mean())} to {pct(new.mean())}",
             "Which of 4 spoken words, on a recording day the decoder never saw. Each row is one person.")
    s.legend(24, 84, [("Band power, LDA", t["s2"]), ("MiniRocket, ridge", t["s1"])])
    x0, x1, top, bottom = 110, W - 40, 110, H - 44
    X = lambda v: x0 + (x1 - x0) * (v - 0.5) / 0.5  # noqa: E731
    for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        s.line(X(v), top - 6, X(v), bottom, t["grid"])
        s.text(X(v), bottom + 18, f"{v:.0%}", 12, t["ink2"], anchor="middle")
    step = (bottom - top) / len(people)
    for i, (q, a, b) in enumerate(zip(people, old, new)):
        y = top + step * (i + 0.5)
        s.text(24, y + 4, f"Person {q}", 12, t["ink2"])
        s.line(X(a), y, X(b), y, t["axis"], 2)
        s.dot(X(a), y, t["s2"])
        s.dot(X(b), y, t["s1"])
    s.save("minirocket", mode)


def pipeline(t, mode):
    steps = [("2 face electrodes", "beside the mouth"),
             ("Any LSL board", "200 Hz or more"),
             ("Signal features", "filters, band power"),
             ("Personal decoder", "learns each day"),
             ("Confidence gate", "unsure: ask again"),
             ("Phrase or yes / no", "spoken aloud")]
    W, H = 900, 170
    s = Svg(W, H, t)
    s.text(24, 34, "How a word becomes speech", 16, weight=600)
    s.text(24, 55, "Runs on a laptop with two stick-on electrodes: no surgery, no EEG cap and no cloud service.", 12.5, t["ink2"])
    n = len(steps)
    gap = 22
    bw = (W - 48 - gap * (n - 1)) / n
    y, bh = 80, 62
    for i, (a, b) in enumerate(steps):
        x = 24 + i * (bw + gap)
        accent = i in (3, 4)
        fill = t["accent_box"] if accent else t["box"]
        stroke = t["s1"] if accent else t["border"]
        s.add(f'<rect x="{x:.1f}" y="{y}" width="{bw:.1f}" height="{bh}" rx="8" fill="{fill}" '
              f'stroke="{stroke}" stroke-width="{1.5 if accent else 1}"/>')
        s.text(x + bw / 2, y + 26, a, 12.5, weight=600, anchor="middle")
        s.text(x + bw / 2, y + 45, b, 11.5, t["ink2"], anchor="middle")
        if i < n - 1:
            ax = x + bw + 4
            s.line(ax, y + bh / 2, ax + gap - 9, y + bh / 2, t["ink2"], 1.5)
            s.add(f'<path d="M{ax + gap - 9:.1f},{y + bh / 2 - 4:.1f} L{ax + gap - 4:.1f},{y + bh / 2:.1f} '
                  f'L{ax + gap - 9:.1f},{y + bh / 2 + 4:.1f} Z" fill="{t["ink2"]}"/>')
    s.save("pipeline", mode)


def main():
    for mode, t in THEMES.items():
        for fig in (sensors, calibration, yes_no, phrases, minirocket, pipeline):
            fig(t, mode)
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))


if __name__ == "__main__":
    main()
