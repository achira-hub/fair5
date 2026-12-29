"""The figures of both overviews, as SVG. Blue is the UR3 and every command, orange is the FR5."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
INK, QUIET, LINE, INSET = "#12242c", "#51646c", "#b9c7ca", "#eef3f3"
UR3, FR5, STOP = "#1f6fd0", "#e8621c", "#c81e1e"


def text(x, y, s, size=11, weight=400, colour=INK, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{colour}" '
        f'text-anchor="{anchor}">{s}</text>'
    )


def box(x, y, w, h, fill="#fff", stroke=INK, width=1.0, r=5):
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{width}"/>'
    )


def device(x, y, w, h, title, sub="", colour=LINE):
    """A piece of hardware. The bar at its left tells the two arms apart."""
    out = box(x, y, w, h, stroke=LINE)
    if colour != LINE:
        out += f'<rect x="{x}" y="{y}" width="5" height="{h}" rx="2" fill="{colour}"/>'
    middle = y + h / 2
    out += text(x + 13, middle + (4 if not sub else -2), title, 11.5, 600)
    if sub:
        out += text(x + 13, middle + 12, sub, 10.5, colour=QUIET)
    return out


def arrow(x1, y1, x2, y2, colour=INK, both=False, width=1.3):
    start = f' marker-start="url(#a{colour[1:]})"' if both else ""
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{colour}" '
        f'stroke-width="{width}" marker-end="url(#a{colour[1:]})"{start}/>'
    )


def svg(w, h, body, label, top=0):
    heads = "".join(
        f'<marker id="a{c[1:]}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6.5" '
        f'markerHeight="6.5" orient="auto-start-reverse"><path d="M0 0.6 L7.4 4 L0 7.4z" '
        f'fill="{c}"/></marker>'
        for c in (INK, UR3, FR5, STOP, QUIET)
    )
    return (
        f'<svg viewBox="-1 {top - 1} {w + 2} {h - top + 2}" role="img" aria-label="{label}">'
        f"<defs>{heads}</defs>{body}</svg>"
    )


def architecture():
    b = box(184, 6, 322, 398, INSET, LINE, r=8)
    b += text(198, 26, "Robot computer (Linux)", 12, 600)
    b += box(596, 196, 104, 208, INSET, LINE, r=8) + text(606, 216, "GPU computer", 12, 600)
    # control process
    b += box(196, 38, 298, 116) + text(208, 57, "Control process", 12.5, 600)
    b += text(482, 57, "125 cycles a second", 10.5, colour=QUIET, anchor="end")
    for k, step in enumerate(("Read", "Map", "Smooth", "Limit", "Check", "Send")):
        x = 207 + k * 46.4
        b += box(x, 68, 44, 26, INSET, LINE, r=4)
        b += text(x + 22, 85, step, 10.5, anchor="middle")
    b += text(208, 116, "The only part that sends anything to the FR5.", 10.5)
    b += text(208, 132, "Stops it by itself if data is old, a cycle is late,", 10.5)
    b += text(208, 146, "or a limit would be passed.", 10.5)
    # shared memory
    b += arrow(262, 154, 262, 197) + text(270, 173, "latest state", 10.5, colour=QUIET)
    b += text(270, 187, "of both arms", 10.5, colour=QUIET)
    b += arrow(384, 198, 384, 155) + text(392, 173, "next target, only", 10.5, colour=QUIET)
    b += text(392, 187, "with a model", 10.5, colour=QUIET)
    # main process
    b += box(196, 198, 298, 122) + text(208, 217, "Main process", 12.5, 600)
    b += text(482, 217, "30 steps a second", 10.5, colour=QUIET, anchor="end")
    for k, part in enumerate(
        ("Cameras and gripper", "Recorder", "Connection to the model", "Page in the browser")
    ):
        x, y = 207 + (k % 2) * 140, 228 + (k // 2) * 31
        b += box(x, y, 136, 26, INSET, LINE, r=4) + text(
            x + 68, y + 17, part, 10.5, anchor="middle"
        )
    b += text(208, 309, "Slow work stays here, so it cannot delay a command.", 10.5)
    b += arrow(345, 320, 345, 351)
    b += box(196, 352, 298, 40) + text(208, 369, "Dataset on the disk", 12, 600)
    b += text(208, 384, "LeRobot v3.0: joints, actions, pictures, instruction", 10.5, colour=QUIET)
    # devices
    b += device(0, 38, 108, 36, "UR3", "moved by hand", UR3)
    b += device(0, 80, 108, 26, "Pedal")
    b += device(0, 112, 108, 40, "FR5", "copies", FR5)
    b += device(0, 206, 108, 28, "Two cameras")
    b += device(0, 241, 108, 28, "Gripper")
    b += device(0, 276, 108, 36, "Operator", "keys, gripper input")
    b += arrow(108, 56, 195, 56, UR3) + text(112, 51, "joint angles", 10.5)
    b += arrow(108, 93, 195, 93) + text(112, 88, "held or not", 10.5)
    b += arrow(108, 124, 195, 124, FR5) + text(112, 119, "joints, status", 10.5)
    b += arrow(196, 141, 110, 141, UR3) + text(112, 154, "positions", 10.5)
    b += arrow(108, 220, 195, 220) + text(112, 214, "pictures", 10.5)
    b += arrow(110, 255, 195, 255, both=True) + text(112, 248, "opening", 10.5)
    b += arrow(108, 294, 195, 294) + text(112, 287, "input", 10.5)
    # GPU computer
    b += box(604, 226, 88, 62) + text(612, 245, "Model server", 11, 600)
    b += text(612, 260, "pi0.5 or", 10.5, colour=QUIET) + text(
        612, 274, "GR00T N1.7", 10.5, colour=QUIET
    )
    b += box(604, 346, 88, 46) + text(612, 365, "Training", 11, 600)
    b += text(612, 380, "LeRobot 0.7.1", 10.5, colour=QUIET)
    b += arrow(648, 346, 648, 289) + text(642, 322, "trained", 10.5, colour=QUIET, anchor="end")
    b += arrow(494, 243, 603, 243) + text(511, 238, "pictures, joints", 10.5)
    b += arrow(604, 272, 496, 272) + text(511, 286, "next steps", 10.5)
    b += arrow(494, 372, 603, 372) + text(511, 367, "recordings", 10.5)
    return svg(700, 410, b, "Software architecture")


def wiring():
    b = box(268, 54, 164, 178, INSET, INK, 1.2, 8)
    b += text(350, 80, "Robot computer", 13, 600, anchor="middle")
    for k, line in enumerate(
        ("Linux, beside the arms", "Python 3.12", "wired network", "sleep switched off")
    ):
        b += text(350, 104 + 17 * k, line, 10.5, colour=QUIET, anchor="middle")
    b += text(350, 200, "runs the control loop,", 10.5, anchor="middle")
    b += text(350, 215, "the recorder and the page", 10.5, anchor="middle")
    b += device(0, 54, 138, 52, "UR3 controller", "CB3, own pendant", UR3)
    b += device(0, 178, 138, 54, "FR5 controller", "192.168.58.2", FR5)
    b += arrow(139, 80, 267, 80, both=True) + text(203, 73, "Ethernet", 11, 600, anchor="middle")
    b += text(203, 95, "TCP 30004, 29999", 10.5, colour=QUIET, anchor="middle")
    b += arrow(139, 205, 267, 205, both=True) + text(203, 198, "Ethernet", 11, 600, anchor="middle")
    b += text(203, 220, "TCP 20003, 20004", 10.5, colour=QUIET, anchor="middle")
    rows = (
        (40, "Hold-to-run pedal", "with a cable", "USB or serial"),
        (92, "Gripper and its input", "button or trigger", "to be agreed"),
        (144, "Two USB cameras", "overhead and wrist", "USB"),
        (196, "GPU computer", "trains and runs the model", "network, SSH"),
    )
    for y, title, sub, how in rows:
        b += device(546, y, 154, 42, title, sub)
        b += arrow(433, y + 21, 545, y + 21, both=True)
        b += text(489, y + 15, how, 10.5, anchor="middle")
    b += box(0, 282, 700, 42, "#fdf1f0", STOP, 1.2)
    b += text(
        14, 300, "Emergency stop, enabling switch, door switch or light curtain", 11.5, 600, STOP
    )
    b += text(
        14,
        315,
        "Wired directly to the FR5 controller. They must work without the robot computer.",
        10.5,
    )
    b += arrow(69, 282, 69, 234, STOP, width=1.8)
    b += text(78, 262, "safety circuit", 10.5, 600, STOP)
    return svg(700, 326, b, "Hardware connections", top=38)


def _curve(ts, ys, X, Y, colour):
    points = " ".join(f"{X(t):.1f},{Y(y):.1f}" for t, y in zip(ts, ys, strict=True))
    return f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"/>'


def curves():
    d = json.loads((HERE / "pick_and_place_j4.json").read_text())
    b = ""

    def panel(x0, x1, t0, t1, y0, y1, ticks_t, ticks_y, title, every):
        top, bottom = 34, 178

        def X(t):
            return x0 + (t - t0) / (t1 - t0) * (x1 - x0)

        def Y(y):
            return bottom - (y - y0) / (y1 - y0) * (bottom - top)

        out = text(x0, 14, title, 11.5, 600)
        for y in ticks_y:
            out += f'<line x1="{x0}" x2="{x1}" y1="{Y(y):.1f}" y2="{Y(y):.1f}" stroke="#dbe4e5"/>'
            out += text(
                x0 - 6, Y(y) + 3.5, f"{y:g}°".replace("-", "−"), 10.5, colour=QUIET, anchor="end"
            )
        for t in ticks_t:
            out += text(X(t), bottom + 15, f"{t:g}", 10.5, colour=QUIET, anchor="middle")
        out += text(
            (x0 + x1) / 2, bottom + 30, "Time in seconds", 10.5, colour=QUIET, anchor="middle"
        )
        keep = [k for k, t in enumerate(d["t"]) if t0 <= t <= t1][::every]
        ts = [d["t"][k] for k in keep]
        return out, X, Y, ts, keep

    left, X, Y, ts, keep = panel(
        44,
        408,
        0,
        19,
        -140,
        -80,
        (0, 5, 10, 15),
        (-140, -120, -100, -80),
        "Joint 4 during the whole demonstration",
        4,
    )
    for t, label in ((6.5, "gripper closes"), (13.5, "gripper opens")):
        left += f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="34" y2="178" stroke="{QUIET}" stroke-dasharray="3 3"/>'
        left += text(X(t) + 4, 44, label, 10.5, colour=QUIET)
    left += _curve(ts, [d["ur3"][k] for k in keep], X, Y, UR3)
    left += _curve(ts, [d["fr5"][k] for k in keep], X, Y, FR5)
    right, X, Y, ts, keep = panel(
        484,
        694,
        8,
        9,
        -138,
        -112,
        (8, 8.25, 8.5, 8.75, 9),
        (-135, -125, -115),
        "One second of it, enlarged",
        1,
    )
    u, f = [d["ur3"][k] for k in keep], [d["fr5"][k] for k in keep]
    right += _curve(ts, u, X, Y, UR3) + _curve(ts, f, X, Y, FR5)
    level = -126.0

    def cross(ys):
        """When this arm passes the level."""
        pairs = zip(ts, ys, ys[1:], strict=False)
        return next(t for t, a, z in pairs if (a - level) * (z - level) <= 0)

    a, z = cross(u), cross(f)
    right += f'<line x1="{X(a):.1f}" x2="{X(z):.1f}" y1="{Y(level):.1f}" y2="{Y(level):.1f}" stroke="{INK}" stroke-width="2.2"/>'
    return left + right, (a, z), (X, Y, level), (u, f)


def curves_svg():
    b, (a, z), (X, Y, level), (u, f) = curves()
    b += text(X(z) + 8, Y(level) + 4, f"{(z - a) * 1000:.0f} ms", 11, 600)
    y = 66
    b += f'<line x1="492" x2="508" y1="{y}" y2="{y}" stroke="{UR3}" stroke-width="3"/>' + text(
        513, y + 4, "UR3", 11, 600
    )
    b += (
        f'<line x1="492" x2="508" y1="{y + 16}" y2="{y + 16}" stroke="{FR5}" stroke-width="3"/>'
        + text(513, y + 20, "FR5", 11, 600)
    )
    return svg(700, 212, b, "Joint 4 of both arms during the demonstration")


def delay():
    parts = (
        (32, "Smoothing filter", "about 32 ms", "#9cc3ef", "takes out the trembling of the hand"),
        (72, "Acceleration limit", "about 72 ms", UR3, "grows with the speed of the hand"),
        (42, "FR5 controller", "42 ms", FR5, "from our command to its motion"),
    )
    x, b, scale = 0.0, "", 700 / 146
    for ms, name, value, colour, why in parts:
        w = ms * scale
        b += f'<rect x="{x + (1 if x else 0):.1f}" y="34" width="{w - 1:.1f}" height="20" rx="3" fill="{colour}"/>'
        b += text(x + 2, 14, name, 11.5, 600) + text(x + 2, 28, value, 10.5, colour=QUIET)
        x += w
    return svg(700, 58, b, "Delay from the hand to the FR5")


PICTURES = (
    ("start", "2.0 s: above the table"),
    ("grasp", "6.3 s: at the cube"),
    ("carry", "10.6 s: carries it"),
    ("release", "14.2 s: opens over the bowl"),
)


def pictures(wrist=True):
    out = '<div class="shots">'
    for name, label in PICTURES:
        out += f'<div><img src="{name}_room.jpg" alt="{label}">'
        if wrist:
            out += f'<div class="pair"><img src="{name}_overhead.jpg" alt=""><img src="{name}_wrist.jpg" alt=""></div>'
        out += f"<span>{label}</span></div>"
    return out + "</div>"
