#!/usr/bin/env python3
"""Render a rotating black hole as animated ASCII art (SVG).

Every character traces light backwards from the camera around a
Schwarzschild (non-spinning) black hole, in units where the horizon
radius is 1. Where a ray crosses the disk we apply Doppler beaming and
gravitational redshift. The beaming is softened a little so the dim side
stays visible. Only the clumps in the disk are stylized.

Usage:  pip install numpy
        python blackhole.py          # writes ../assets/black-hole.svg
"""
from pathlib import Path
import numpy as np

# ---- things you can tweak --------------------------------------------
COLS, ROWS   = 112, 36        # size of the ASCII grid
TILT_DEG     = 7.0            # camera height above the disk plane
DISK_IN      = 3.0            # inner edge (innermost stable orbit)
DISK_OUT     = 11.5           # outer edge
FRAMES       = 36
LOOP_SECONDS = 4.0
RAMP         = " .:-=+*#%@"
COLORS       = ["#6e2410", "#b0400f", "#ea7317", "#ffb13d", "#fff1cf"]
# ----------------------------------------------------------------------

CW, CH = 8.0, 13.6            # character cell in SVG units
PAD = 14
SS_X, SS_Y = 4, 6             # light rays per character


def trace():
    """Follow one light ray per sample. Returns disk hits and sky direction."""
    cam_dist, half_w = 40.0, 12.6
    half_h = half_w * (ROWS * CH) / (COLS * CW)
    xs = ((np.arange(COLS * SS_X) + .5) / (COLS * SS_X) * 2 - 1) * half_w
    ys = (1 - (np.arange(ROWS * SS_Y) + .5) / (ROWS * SS_Y) * 2) * half_h
    X, Y = np.meshgrid(xs, ys)

    t = np.radians(TILT_DEG)
    cam = cam_dist * np.array([0, np.sin(t), np.cos(t)])
    fwd = -cam / cam_dist
    right = np.array([1.0, 0, 0])
    up = np.cross(right, fwd)

    n = X.size
    target = X.reshape(-1, 1) * right + Y.reshape(-1, 1) * up
    pos = np.tile(cam, (n, 1))
    vel = target - pos
    vel /= np.linalg.norm(vel, axis=1, keepdims=True)
    h2 = np.sum(np.cross(pos, vel) ** 2, axis=1)     # conserved

    hit_r = np.zeros((3, n)); hit_phi = np.zeros((3, n)); hit_g = np.zeros((3, n))
    count = np.zeros(n, int)
    alive = np.ones(n, bool)
    escaped = np.zeros(n, bool)

    def accel(p, h):
        r2 = np.sum(p * p, axis=1)
        return -1.5 * h[:, None] * p / (r2 ** 2.5)[:, None]

    for _ in range(4000):
        i = np.nonzero(alive)[0]
        if i.size == 0:
            break
        p, v, h = pos[i], vel[i], h2[i]
        r = np.linalg.norm(p, axis=1)
        dt = np.clip(0.04 * r, 0.02, 1.2)[:, None]   # small steps near the hole
        a = accel(p, h)
        p_new = p + v * dt + 0.5 * a * dt ** 2
        v_new = v + 0.5 * (a + accel(p_new, h)) * dt

        crossed = (p[:, 1] * p_new[:, 1] < 0)
        if crossed.any():
            f = p[crossed, 1] / (p[crossed, 1] - p_new[crossed, 1])
            q = p[crossed] + (p_new[crossed] - p[crossed]) * f[:, None]
            rq = np.hypot(q[:, 0], q[:, 2])
            ok = (rq > DISK_IN) & (rq < DISK_OUT)
            idx = i[crossed][ok]
            q, rq = q[ok], rq[ok]
            d = -v[crossed][ok]                       # direction to camera
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            beta = np.sqrt(0.5 / (rq - 1))            # orbital speed / c
            orbit = np.stack([q[:, 2], 0 * rq, -q[:, 0]], 1) / rq[:, None]
            doppler = np.sqrt(1 - beta ** 2) / (1 - beta * np.sum(orbit * d, axis=1))
            k = count[idx]
            free = k < 3
            idx, k = idx[free], k[free]
            hit_r[k, idx] = rq[free]
            hit_phi[k, idx] = np.arctan2(q[free, 2], q[free, 0])
            hit_g[k, idx] = doppler[free] * np.sqrt(1 - 1 / rq[free])
            count[idx] += 1

        pos[i], vel[i] = p_new, v_new
        rn = np.linalg.norm(p_new, axis=1)
        swallowed = rn < 1.02
        gone = (rn > 45) & (np.sum(p_new * v_new, axis=1) > 0)
        alive[i[swallowed | gone]] = False
        escaped[i[gone]] = True

    sky = vel / np.linalg.norm(vel, axis=1, keepdims=True)
    return hit_r, hit_phi, hit_g, sky, escaped


def disk_light(r, phi, g, tau):
    """Brightness of the disk at time tau (0..1). Loops seamlessly."""
    def band(centre, width):
        return np.exp(-((r - centre) / width) ** 2)

    # (arms, turns per loop, spiral winding, strength, where)
    waves = [
        (3, 3, 1.9, .65, band(3.8, 1.6)),
        (5, 3, 2.6, .35, band(4.6, 1.8)),
        (2, 2, 1.3, .60, band(6.4, 2.2)),
        (4, 2, 2.1, .35, band(7.2, 2.4)),
        (3, 1, 1.1, .55, band(9.6, 2.8)),
    ]
    tex = np.ones_like(r)
    for m, turns, wind, amp, w in waves:
        tex += amp * w * np.cos(m * phi - 2 * np.pi * turns * tau + wind * r)
    rings = 0.82 + 0.18 * np.sin(4.3 * r)
    edge = np.clip((r - DISK_IN) / 0.35, 0, 1) * np.clip((DISK_OUT - r) / 3.0, 0, 1)
    emit = (DISK_IN / np.maximum(r, DISK_IN)) ** 1.6 * edge * rings
    return emit * np.clip(tex, 0.12, None) * g ** 2.3


def to_cells(img):
    return img.reshape(ROWS, SS_Y, COLS, SS_X).mean(axis=(1, 3))


def stars(sky, escaped):
    """A fixed star field, bent by the same gravity."""
    lon = np.arctan2(sky[:, 0], -sky[:, 2]); lat = np.arcsin(sky[:, 1])
    a = np.floor(lon * 150).astype(np.int64); b = np.floor(lat * 150).astype(np.int64)
    noise = np.abs(np.sin(a * 12.9898 + b * 78.233) * 43758.5453) % 1
    lit = (escaped & (noise > 0.9965)).astype(float)
    return to_cells(lit.reshape(ROWS * SS_Y, COLS * SS_X))


def row_svg(y, chars, shades, cls):
    """One text row. Each color run gets its own x so columns stay aligned."""
    runs, col = [], 0
    while col < COLS:
        if chars[col] == " ":
            col += 1
            continue
        start, shade = col, shades[col]
        while col < COLS and chars[col] != " " and shades[col] == shade:
            col += 1
        runs.append(f'<tspan class="{cls}{shade}" x="{PAD + start * CW:g}">'
                    f'{"".join(chars[start:col])}</tspan>')
    return f'<text y="{y:g}">{"".join(runs)}</text>' if runs else ""


def main():
    hit_r, hit_phi, hit_g, sky, escaped = trace()
    frames = []
    for f in range(FRAMES):
        total = np.zeros(hit_r.shape[1])
        through = 1.0
        for k in range(3):
            hit = hit_r[k] > 0
            layer = np.zeros_like(total)
            layer[hit] = disk_light(hit_r[k][hit], hit_phi[k][hit], hit_g[k][hit], f / FRAMES)
            total += layer * through
            through = np.where(hit, 0.25, 1.0) * through
        frames.append(to_cells(total.reshape(ROWS * SS_Y, COLS * SS_X)))

    scale = np.percentile(np.stack(frames), 99.3)
    levels = [np.clip(fr / scale, 0, 1) ** 0.55 for fr in frames]
    ever_lit = np.max(np.stack(levels), axis=0) > 0.07

    W, H = COLS * CW + 2 * PAD, ROWS * CH + 2 * PAD
    row_y = lambda row: PAD + (row + 0.78) * CH

    star_cells = stars(sky, escaped)
    star_rows = []
    for row in range(ROWS):
        chars = [" " if ever_lit[row, c] or star_cells[row, c] == 0
                 else ("+" if star_cells[row, c] > 0.3 else ".") for c in range(COLS)]
        star_rows.append(row_svg(row_y(row), chars, [0] * COLS, "s"))

    groups = []
    step = LOOP_SECONDS / FRAMES
    for f, lv in enumerate(levels):
        idx = np.clip((lv * (len(RAMP) - 1)).round().astype(int), 0, len(RAMP) - 1)
        shade = np.clip((lv * len(COLORS)).astype(int), 0, len(COLORS) - 1)
        body = "".join(row_svg(row_y(r), [RAMP[i] for i in idx[r]], shade[r], "c")
                       for r in range(ROWS))
        delay = f * step - LOOP_SECONDS
        groups.append(f'<g class="f f{f}" style="animation-delay:{delay:.3f}s">{body}</g>')

    color_css = "".join(f".c{i}{{fill:{c}}}" for i, c in enumerate(COLORS))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W:g}" height="{H:g}" viewBox="0 0 {W:g} {H:g}" role="img" aria-label="A rotating black hole drawn in ASCII characters">
<style>
text{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,"DejaVu Sans Mono",monospace;font-size:{CW / 0.6:.2f}px;font-weight:700;white-space:pre;font-variant-ligatures:none;text-rendering:geometricPrecision}}
{color_css}.s0{{fill:#7f8cab}}
.f{{visibility:hidden;animation:show {LOOP_SECONDS}s step-end infinite}}
@keyframes show{{0%{{visibility:visible}}{100 / FRAMES:.4f}%,100%{{visibility:hidden}}}}
@media (prefers-reduced-motion:reduce){{.f{{animation:none}}.f0{{visibility:visible}}}}
</style>
<rect width="100%" height="100%" rx="12" fill="#000"/>
<g>{"".join(star_rows)}</g>
{"".join(groups)}
</svg>'''
    out = Path(__file__).resolve().parent.parent / "assets" / "black-hole.svg"
    out.write_text(svg)
    print(out, f"{len(svg) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
