#!/usr/bin/env python3
"""Animated ASCII view of one satellite scene: clear, blurred,
low resolution and cloudy. The scene is synthetic (not real imagery).

Usage:  pip install numpy
        python satellite.py          # writes ../assets/satellite.svg
"""
from pathlib import Path
import numpy as np

COLS, ROWS = 70, 21
CW, CH = 8, 13
W_PX, H_PX = COLS * CW, ROWS * CH
RAMP = " .:-=+*#%@"
PAD = 16
SECONDS = 2.0                      # time spent on each condition
rng = np.random.default_rng(7)


def scene():
    y, x = np.mgrid[0:H_PX, 0:W_PX].astype(float)
    img = np.zeros((H_PX, W_PX, 3))
    # patchwork of fields with furrows
    greens = np.array([[34, 78, 38], [52, 92, 40], [94, 80, 44], [24, 60, 38]])
    for top in range(0, H_PX, 52):
        for left in range(0, W_PX, 80):
            c = greens[rng.integers(len(greens))]
            m = (slice(top, top + 49), slice(left, left + 76))
            d = x[m] if rng.random() < .5 else (x[m] + y[m])
            img[m] = c[None, None] * (1 + .14 * np.sin(d / 3.2))[..., None]
    # river
    mid = 150 + 55 * np.sin(y / 58) + 16 * np.sin(y / 19)
    img[np.abs(x - mid) < 24] = (40, 125, 235)
    # road
    img[np.abs(y - (188 - .1 * x)) < 5] = (170, 150, 120)
    # town
    for by in range(20, 132, 26):
        for bx in range(432, 540, 27):
            img[by - 5:by + 21, bx - 5:bx + 22] = (70, 70, 74)
            img[by:by + 16, bx:bx + 17] = (225, 215, 205)
    # runway
    along = (x - 300) * .92 + (y - 80) * -.39
    across = (x - 300) * .39 + (y - 80) * .92
    run = (np.abs(along) < 105) & (np.abs(across) < 19)
    img[(np.abs(along) < 120) & (np.abs(across) < 34)] = (14, 16, 20)
    img[run] = (190, 192, 200)
    img[run & (np.abs(across) < 2.5) & (np.mod(along, 26) < 14)] = (255, 255, 255)
    return img


def blur(img, sigma=8):
    r = int(3 * sigma)
    k = np.exp(-.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    out = img
    for axis in (0, 1):
        pad = [(r, r) if a == axis else (0, 0) for a in range(3)]
        out = np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), axis,
                                  np.pad(out, pad, mode="edge"))
    return out


def low_res(img, bw=CW * 3, bh=CH * 2):
    out = img.copy()
    for t in range(0, H_PX, bh):
        for l in range(0, W_PX, bw):
            out[t:t + bh, l:l + bw] = img[t:t + bh, l:l + bw].mean(axis=(0, 1))
    return out


def noise_field(width):
    total = np.zeros((H_PX, width))
    for size, amp in ((120, 1.0), (55, .5), (24, .25)):
        g = rng.random((H_PX // size + 2, width // size + 2))
        yy = np.arange(H_PX) / size; xx = np.arange(width) / size
        yi, xi = yy.astype(int), xx.astype(int)
        fy, fx = (yy - yi)[:, None], (xx - xi)[None, :]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        a = g[yi][:, xi]; b = g[yi][:, xi + 1]; c = g[yi + 1][:, xi]; d = g[yi + 1][:, xi + 1]
        total += amp * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
    return total / 1.75


def ascii_rows(img):
    cells = img.reshape(ROWS, CH, COLS, CW, 3).mean(axis=(1, 3))
    lum = cells @ np.array([.299, .587, .114])
    idx = np.clip((lum / 215) ** .9 * (len(RAMP) - 1), 1, len(RAMP) - 1).round().astype(int)
    # brighten and quantize colors so the file stays small
    col = np.clip(np.round((cells * 1.25 + 18) / 36) * 36, 0, 255).astype(int)
    out = []
    for r in range(ROWS):
        spans, c = [], 0
        while c < COLS:
            s = c
            while c < COLS and tuple(col[r, c]) == tuple(col[r, s]):
                c += 1
            text = "".join(RAMP[i] for i in idx[r, s:c])
            spans.append('<tspan x="%d" fill="#%02x%02x%02x">%s</tspan>'
                         % (PAD + s * CW, *col[r, s], text))
        out.append(f'<text y="{PAD + r * CH + 10}">{"".join(spans)}</text>')
    return "".join(out)


def main():
    base = scene()
    clouds = noise_field(W_PX + 200)
    # (start, end, condition number, image)
    frames = [(0, 1, 0, base), (1, 2, 1, blur(base)), (2, 3, 2, low_res(base))]
    for i in range(8):
        n = clouds[:, 160 - i * 20: 160 - i * 20 + W_PX]
        a = np.clip((n - .56) / .16, 0, .96)[..., None]
        frames.append((3 + i / 8, 3 + (i + 1) / 8, 3, base * (1 - a) + 240 * a))

    css, groups = [], []
    for i, (s, e, _, img) in enumerate(frames):
        lo, hi = s * 25, e * 25
        rule = (f"0%{{visibility:visible}}{hi:g}%,100%{{visibility:hidden}}" if s == 0 else
                f"0%{{visibility:hidden}}{lo:g}%{{visibility:visible}}"
                + (f"{hi:g}%,100%{{visibility:hidden}}" if hi < 100 else "100%{visibility:hidden}"))
        css.append(f"@keyframes k{i}{{{rule}}}.f{i}{{animation-name:k{i}}}")
        groups.append(f'<g class="f f{i}">{ascii_rows(img)}</g>')

    total = 4 * SECONDS
    names = ["clear", "blurred", "low resolution", "cloudy"]
    lx = PAD + W_PX + 30
    labels = []
    for i, name in enumerate(names):
        y = PAD + 62 + i * 34
        lo, hi = i * 25, (i + 1) * 25
        on = "{visibility:visible}"; off = "{visibility:hidden}"
        rule = (f"0%{on}{hi}%,100%{off}" if i == 0 else
                f"0%{off}{lo}%{on}" + (f"{hi}%,100%{off}" if hi < 100 else f"100%{off}"))
        css.append(f"@keyframes l{i}{{{rule}}}.l{i}{{animation-name:l{i}}}")
        labels.append(f'<text x="{lx + 22}" y="{y}" class="dim">{name}</text>'
                      f'<g class="f l{i}"><text x="{lx}" y="{y}" class="on">&gt;</text>'
                      f'<text x="{lx + 22}" y="{y}" class="on">{name}</text></g>')

    W, H = lx + 190, H_PX + 2 * PAD
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="One satellite scene shown clear, blurred, at low resolution and under cloud, drawn in ASCII">
<style>
text{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,"DejaVu Sans Mono",monospace;font-size:13.33px;font-weight:700;white-space:pre;font-variant-ligatures:none}}
.dim,.on,.q{{font-size:17px}}.dim{{fill:#66708a}}.on{{fill:#fff1cf}}.q{{fill:#ffb13d}}
.f{{visibility:hidden;animation:{total}s step-end infinite}}
{"".join(css)}
@media (prefers-reduced-motion:reduce){{.f{{animation:none}}.f0,.l0{{visibility:visible}}}}
</style>
<rect width="100%" height="100%" rx="12" fill="#000"/>
{"".join(groups)}
{"".join(labels)}
<text x="{lx}" y="{PAD + 222}" class="q">can a model still</text>
<text x="{lx}" y="{PAD + 246}" class="q">read it, and at</text>
<text x="{lx}" y="{PAD + 270}" class="q">what compute cost?</text>
</svg>'''
    out = Path(__file__).resolve().parent.parent / "assets" / "satellite.svg"
    out.write_text(svg)
    print(out, f"{len(svg) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
