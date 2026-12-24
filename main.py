#!/usr/bin/env python3
"""Shiba barista latte-art picture, drawn with the standard library only.

Renders one 1024x1024 PNG to /output/entry.png.  The scene is drawn at
twice the final size on an RGB bytearray and box-downscaled, which gives
clean anti-aliased edges without any third-party imaging library.
Everything is fixed geometry: no clock, no system fonts, no unseeded
randomness, so repeated runs produce identical bytes.
"""

import math
import struct
import zlib

SIZE = 1024
SS = 2                      # supersampling factor
W = SIZE * SS
H = SIZE * SS
OUTPUT_PATH = "/output/entry.png"


def _blend_table(src, alpha):
    """256-entry table mapping a destination byte to the blended byte."""
    inv = 255 - alpha
    return bytes((src * alpha + d * inv) // 255 for d in range(256))


class Canvas:
    def __init__(self):
        self.px = bytearray(W * H * 3)
        self._tables = {}

    # -- low level -----------------------------------------------------
    def hspan(self, y, x0, x1, color, alpha=255):
        """Fill one horizontal run, coordinates already supersampled."""
        if y < 0 or y >= H:
            return
        if x0 < 0:
            x0 = 0
        if x1 > W:
            x1 = W
        if x1 <= x0:
            return
        row = y * W * 3
        a = row + x0 * 3
        b = row + x1 * 3
        if alpha >= 255:
            self.px[a:b] = bytes(color) * (x1 - x0)
        elif alpha > 0:
            key = (color, alpha)
            tables = self._tables.get(key)
            if tables is None:
                tables = tuple(_blend_table(c, alpha) for c in color)
                self._tables[key] = tables
            for ch in range(3):
                seg = bytes(self.px[a + ch:b:3]).translate(tables[ch])
                self.px[a + ch:b:3] = seg

    def rect(self, x, y, w, h, color, alpha=255):
        x0, x1 = int(x * SS), int((x + w) * SS)
        for yy in range(int(y * SS), int((y + h) * SS)):
            self.hspan(yy, x0, x1, color, alpha)

    def vgradient(self, x, y, w, h, top, bottom):
        rows = int(h * SS)
        x0, x1 = int(x * SS), int((x + w) * SS)
        for i in range(rows):
            t = i / max(1, rows - 1)
            color = tuple(int(top[c] + (bottom[c] - top[c]) * t)
                          for c in range(3))
            self.hspan(int(y * SS) + i, x0, x1, color)

    # -- shapes (1024-space coordinates) --------------------------------
    def polygon(self, points, color, alpha=255):
        pts = [(x * SS, y * SS) for x, y in points]
        ys = [p[1] for p in pts]
        y_lo = max(0, int(math.floor(min(ys))))
        y_hi = min(H - 1, int(math.ceil(max(ys))))
        n = len(pts)
        for y in range(y_lo, y_hi + 1):
            yc = y + 0.5
            nodes = []
            for i in range(n):
                x1, y1 = pts[i]
                x2, y2 = pts[(i + 1) % n]
                if (y1 <= yc < y2) or (y2 <= yc < y1):
                    nodes.append(x1 + (yc - y1) * (x2 - x1) / (y2 - y1))
            nodes.sort()
            for i in range(0, len(nodes) - 1, 2):
                self.hspan(y, int(math.ceil(nodes[i])),
                           int(math.floor(nodes[i + 1])), color, alpha)

    def ellipse(self, cx, cy, rx, ry, color, alpha=255, rot=0.0):
        if rot:
            pts = []
            cr, sr = math.cos(rot), math.sin(rot)
            for i in range(48):
                t = 2 * math.pi * i / 48
                ex, ey = rx * math.cos(t), ry * math.sin(t)
                pts.append((cx + ex * cr - ey * sr, cy + ex * sr + ey * cr))
            self.polygon(pts, color, alpha)
            return
        y_lo = max(0, int((cy - ry) * SS))
        y_hi = min(H - 1, int((cy + ry) * SS))
        for y in range(y_lo, y_hi + 1):
            dy = (y + 0.5) / SS - cy
            k = 1.0 - (dy / ry) ** 2
            if k < 0:
                continue
            dx = rx * math.sqrt(k)
            self.hspan(y, int((cx - dx) * SS), int((cx + dx) * SS),
                       color, alpha)

    def circle(self, cx, cy, r, color, alpha=255):
        self.ellipse(cx, cy, r, r, color, alpha)

    def thick_line(self, points, width, color, alpha=255):
        r = width / 2.0
        step = max(1.5, r * 0.55)
        for i in range(len(points) - 1):
            x1, y1 = points[i]
            x2, y2 = points[i + 1]
            dist = math.hypot(x2 - x1, y2 - y1)
            steps = max(1, int(dist / step))
            for s in range(steps + 1):
                t = s / steps
                self.circle(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t,
                            r, color, alpha)

    def outline(self, points, width, color, alpha=255):
        self.thick_line(list(points) + [points[0]], width, color, alpha)

    def arc(self, cx, cy, rx, ry, a0, a1, width, color, alpha=255):
        pts = []
        steps = max(8, int(abs(a1 - a0) * max(rx, ry) / 6))
        for i in range(steps + 1):
            t = a0 + (a1 - a0) * i / steps
            pts.append((cx + rx * math.cos(t), cy + ry * math.sin(t)))
        self.thick_line(pts, width, color, alpha)


def bezier(p0, p1, p2, p3, n=40):
    pts = []
    for i in range(n + 1):
        t = i / n
        u = 1 - t
        x = (u ** 3 * p0[0] + 3 * u * u * t * p1[0]
             + 3 * u * t * t * p2[0] + t ** 3 * p3[0])
        y = (u ** 3 * p0[1] + 3 * u * u * t * p1[1]
             + 3 * u * t * t * p2[1] + t ** 3 * p3[1])
        pts.append((x, y))
    return pts


class Lcg:
    """Tiny deterministic generator for paper-like speckle texture."""

    def __init__(self, seed):
        self.state = seed & 0x7FFFFFFF

    def next(self):
        self.state = (self.state * 1103515245 + 12345) & 0x7FFFFFFF
        return self.state

    def below(self, n):
        return self.next() % n


# ----------------------------------------------------------------------
# Scene.  Three style variants share one composition so the candidate
# comparison is about rendering and pattern, not about layout luck:
#   A painterly warm cafe, rosetta pattern, no outlines
#   B flat bold-outline cartoon, heart pattern, tongue out
#   C picture-book, shiba-face pattern, dotted texture
# ----------------------------------------------------------------------

INK = (74, 44, 30)
FUR = (216, 124, 54)
FUR_DARK = (186, 96, 38)
FUR_LIGHT = (236, 158, 86)
CREAM = (252, 240, 218)
CREAM_SHADE = (240, 218, 182)
CREMA = (104, 60, 34)
FOAM = (253, 244, 224)
TEAL = (38, 128, 124)
TEAL_DARK = (27, 98, 96)
WOOD = (146, 94, 58)
WOOD_DARK = (116, 70, 42)
STEEL = (196, 204, 210)
STEEL_DARK = (140, 152, 160)
STEEL_LIGHT = (232, 238, 242)
PINK = (244, 150, 150)

STYLES = {
    "A": dict(outline=0, wall_top=(250, 226, 188), wall_bot=(238, 196, 152),
              pattern="rosetta", tongue=0.0, sweat=True, speckle=900,
              glow=90, apron=TEAL, sign=True),
    "B": dict(outline=9, wall_top=(214, 238, 230), wall_bot=(186, 226, 214),
              pattern="heart", tongue=1.0, sweat=False, speckle=0,
              glow=0, apron=(28, 140, 140), sign=True),
    "C": dict(outline=5, wall_top=(246, 234, 204), wall_bot=(232, 214, 176),
              pattern="face", tongue=0.55, sweat=False, speckle=2600,
              glow=40, apron=(52, 138, 112), sign=True),
    # Selected cut: candidate B's bold outline, heart and tongue, with
    # candidate A's warm cafe palette and glow (see candidates/).
    "FINAL": dict(outline=8, wall_top=(250, 228, 192),
                  wall_bot=(240, 202, 158), pattern="heart", tongue=1.0,
                  sweat=False, speckle=700, glow=64,
                  apron=(30, 134, 130), sign=True),
}


def soft_circle(cv, cx, cy, r, color, alpha_max, steps=26):
    """Radial falloff built from concentric translucent discs."""
    per = max(1, alpha_max // steps)
    for i in range(steps):
        cv.circle(cx, cy, r * (1 - i / steps), color, per)


def _speckle(cv, count, seed, color, alpha, region):
    rng = Lcg(seed)
    x0, y0, x1, y1 = region
    for _ in range(count):
        x = x0 + rng.below(max(1, x1 - x0))
        y = y0 + rng.below(max(1, y1 - y0))
        cv.circle(x, y, 1.6, color, alpha)


def draw_background(cv, st):
    cv.vgradient(0, 0, SIZE, SIZE, st["wall_top"], st["wall_bot"])
    ow = st["outline"]
    if st["glow"]:
        # Warm halo behind the barista, strongest in the painterly cut.
        soft_circle(cv, 452, 440, 360, (255, 242, 210), st["glow"])

    # Arched window, left, with warm daylight.
    cv.polygon([(70, 560), (70, 250), (110, 150), (190, 105), (270, 150),
                (310, 250), (310, 560)], (120, 78, 48))
    cv.polygon([(92, 545), (92, 258), (126, 172), (190, 132), (254, 172),
                (288, 258), (288, 545)], (252, 236, 196))
    cv.circle(225, 235, 42, (255, 206, 110))
    cv.circle(225, 235, 58, (255, 220, 150), 90)
    cv.polygon([(92, 470), (170, 405), (245, 455), (288, 430), (288, 545),
                (92, 545)], (196, 206, 160))
    cv.rect(182, 140, 14, 405, (120, 78, 48))
    cv.rect(92, 330, 196, 13, (120, 78, 48))
    if ow:
        cv.outline([(70, 560), (70, 250), (110, 150), (190, 105),
                    (270, 150), (310, 250), (310, 560)], ow, INK)

    # Shelf with cups and jars, right.
    cv.rect(712, 268, 262, 16, WOOD)
    cv.rect(712, 268, 262, 6, WOOD_DARK)
    for i, (cx, col) in enumerate([(752, TEAL), (812, (206, 92, 70)),
                                   (872, (232, 178, 84))]):
        cv.polygon([(cx - 26, 268), (cx - 21, 222), (cx + 21, 222),
                    (cx + 26, 268)], col)
        cv.arc(cx + 30, 245, 13, 15, -1.2, 1.2, 7, col)
        if ow:
            cv.outline([(cx - 26, 268), (cx - 21, 222), (cx + 21, 222),
                        (cx + 26, 268)], ow - 2, INK)
    cv.polygon([(922, 268), (928, 205), (962, 205), (968, 268)],
               (150, 104, 66))
    cv.ellipse(945, 205, 18, 7, (104, 66, 40))
    cv.ellipse(945, 232, 13, 20, (120, 76, 44))

    # Round wooden sign with a paw print (no lettering to misread).
    if st["sign"]:
        cv.circle(862, 128, 74, WOOD)
        cv.circle(862, 128, 64, (172, 118, 74))
        if ow:
            cv.arc(862, 128, 74, 74, 0, 2 * math.pi, ow, INK)
        cv.ellipse(862, 148, 27, 21, CREAM)
        for dx, dy in [(-38, 112), (-14, 98), (14, 98), (38, 112)]:
            cv.ellipse(862 + dx, dy + 14, 11, 14, CREAM)

    # Hanging lamps with a soft glow.
    for lx, shade in [(512, TEAL_DARK), (668, (196, 104, 62))]:
        cv.rect(lx - 3, 0, 6, 92, INK)
        if st["glow"]:
            cv.circle(lx, 150, 105, (255, 224, 160), st["glow"] // 2)
        cv.polygon([(lx - 58, 150), (lx - 20, 88), (lx + 20, 88),
                    (lx + 58, 150)], shade)
        cv.ellipse(lx, 152, 58, 12, (255, 214, 140))
        cv.circle(lx, 156, 15, (255, 238, 190))
        if ow:
            cv.outline([(lx - 58, 150), (lx - 20, 88), (lx + 20, 88),
                        (lx + 58, 150)], ow - 2, INK)

    # Counter: top surface then wooden front with plank seams.
    cv.polygon([(0, 742), (1024, 742), (1024, 800), (0, 800)],
               (196, 140, 92))
    cv.rect(0, 742, 1024, 10, (222, 172, 118))
    cv.rect(0, 800, 1024, 224, WOOD)
    for x in range(90, 1024, 128):
        cv.rect(x, 806, 5, 218, WOOD_DARK)
    rng = Lcg(777)
    for _ in range(46):
        gx = rng.below(980)
        gy = 822 + rng.below(186)
        gl = 40 + rng.below(90)
        cv.thick_line([(gx, gy), (gx + gl // 2, gy + 3), (gx + gl, gy)],
                      3, WOOD_DARK, 70)
    cv.rect(0, 800, 1024, 8, WOOD_DARK)
    if ow:
        cv.thick_line([(0, 742), (1024, 742)], ow, INK)

    # Small potted plant on the counter, far left.
    cv.polygon([(96, 742), (104, 688), (168, 688), (176, 742)],
               (198, 96, 66))
    cv.rect(100, 680, 72, 14, (172, 76, 52))
    for ang, ln in [(-1.9, 62), (-1.35, 78), (-0.8, 66), (-2.4, 48)]:
        tip = (136 + ln * math.cos(ang), 682 + ln * math.sin(ang))
        cv.thick_line([(136, 684), ((136 + tip[0]) / 2,
                                    (684 + tip[1]) / 2 - 12), tip],
                      13, (84, 150, 92))
    if st["speckle"]:
        _speckle(cv, st["speckle"], 20261225, (120, 84, 52), 26,
                 (0, 0, 1024, 742))


def draw_dog(cv, st):
    ow = st["outline"]

    # Curled tail rising behind the right shoulder: orange outside,
    # cream underside, drawn as a tapering spiral stroke.
    tail_pts = []
    for i in range(41):
        t = i / 40
        ang = 2.4 - t * 4.9
        rad = 104 - 66 * t
        tail_pts.append((634 + rad * math.cos(ang),
                         514 + rad * math.sin(ang) * 0.92))
    if ow:
        cv.thick_line(tail_pts, 58 + ow, INK)
    cv.thick_line(tail_pts, 58, FUR_DARK)
    cv.thick_line(tail_pts, 46, FUR)
    cv.thick_line(tail_pts[18:], 32, CREAM)

    # Torso: cream shirt, then the apron over it.
    cv.polygon([(302, 566), (552, 566), (584, 762), (270, 762)],
               (250, 240, 224))
    cv.ellipse(428, 592, 76, 50, CREAM)
    apron = [(338, 606), (518, 606), (548, 762), (308, 762)]
    cv.polygon(apron, st["apron"])
    cv.polygon([(338, 606), (518, 606), (528, 680), (328, 680)],
               tuple(min(255, c + 22) for c in st["apron"]))
    cv.thick_line([(352, 606), (372, 548)], 20, st["apron"])
    cv.thick_line([(504, 606), (484, 548)], 20, st["apron"])
    # Apron pocket with a small cream paw print.
    cv.polygon([(392, 700), (464, 700), (458, 752), (398, 752)],
               TEAL_DARK if st["apron"] == TEAL else
               tuple(max(0, c - 26) for c in st["apron"]))
    cv.ellipse(428, 734, 15, 11, CREAM)
    for dx, dy in [(-20, 718), (-7, 711), (7, 711), (20, 718)]:
        cv.ellipse(428 + dx, dy, 6, 8, CREAM)
    if ow:
        cv.outline(apron, ow, INK)

    # Red neckerchief with a knot.
    cv.polygon([(368, 552), (488, 552), (428, 648)], (198, 70, 58))
    cv.polygon([(368, 552), (488, 552), (462, 596), (394, 596)],
               (214, 88, 72))
    cv.circle(428, 566, 19, (172, 52, 44))
    if ow:
        cv.outline([(368, 552), (488, 552), (428, 648)], ow - 2, INK)

    # Left foreleg resting on the counter.
    cv.thick_line([(322, 648), (292, 714)], 60, FUR)
    cv.ellipse(284, 736, 52, 30, FUR_LIGHT)
    cv.ellipse(284, 744, 43, 21, CREAM)
    for dx in (-20, 0, 20):
        cv.arc(284 + dx, 742, 10, 13, math.pi * 1.1, math.pi * 1.9,
               5, FUR_DARK)
    if ow:
        cv.arc(284, 736, 52, 30, 0, math.pi, ow - 2, INK)

    # Ears first so the head overlaps their bases.  Small upright
    # triangles, tilted slightly forward.
    for ear, inner in [
            ([(282, 318), (306, 128), (414, 238)], (322, 262, 58, 96)),
            ([(574, 318), (552, 128), (444, 238)], (534, 262, 58, 96))]:
        cv.polygon(ear, FUR_DARK)
        cv.polygon([(ear[0][0] + 16, ear[0][1] - 18),
                    (ear[1][0] + (14 if ear[1][0] < 428 else -14),
                     ear[1][1] + 42),
                    (ear[2][0] - (26 if ear[2][0] < 428 else -26),
                     ear[2][1] + 6)], FUR)
        cv.ellipse(inner[0], inner[1], inner[2] // 2, inner[3] // 2,
                   (246, 196, 168), 255,
                   rot=0.32 if inner[0] < 428 else -0.32)
        if ow:
            cv.outline(ear, ow, INK)

    # Head: red fur, cream cheeks and muzzle (urajiro), soft shading.
    cv.ellipse(428, 398, 184, 164, FUR)
    cv.ellipse(512, 398, 82, 138, FUR_DARK, 64)
    cv.ellipse(344, 372, 76, 118, FUR_LIGHT, 72)
    cv.ellipse(342, 472, 98, 82, CREAM)
    cv.ellipse(514, 472, 98, 82, CREAM)
    cv.ellipse(428, 512, 96, 62, CREAM)
    cv.ellipse(428, 502, 80, 54, (255, 248, 232))
    # Forehead tuft.
    cv.polygon([(398, 252), (428, 214), (446, 250), (470, 222),
                (472, 262), (428, 244), (392, 266)], FUR)
    if ow:
        cv.arc(428, 398, 184, 164, 0, 2 * math.pi, ow, INK)

    # Concentrated brows angled down toward the nose.
    cv.thick_line([(316, 350), (380, 368)], 15, (122, 64, 34))
    cv.thick_line([(540, 350), (476, 368)], 15, (122, 64, 34))

    # Eyes looking down and to the right, at the cup: irises pushed
    # toward the lower-right and heavy upper lids for concentration.
    for ex in (356, 500):
        cv.ellipse(ex, 410, 31, 35, (255, 250, 240))
        cv.ellipse(ex + 10, 422, 24, 27, (52, 32, 24))
        cv.ellipse(ex + 13, 426, 14, 17, (28, 16, 12))
        cv.circle(ex + 19, 414, 7, (255, 252, 246))
        cv.circle(ex + 4, 436, 4, (255, 252, 246), 200)
        cv.arc(ex, 406, 34, 37, math.pi * 1.05, math.pi * 1.95, 13, INK)
        cv.thick_line([(ex - 30, 392), (ex + 30, 388)], 10, FUR_DARK, 160)

    # Blush, nose, mouth.
    cv.ellipse(306, 468, 34, 20, PINK, 110, rot=-0.25)
    cv.ellipse(550, 468, 34, 20, PINK, 110, rot=0.25)
    cv.ellipse(428, 478, 27, 19, (58, 36, 30))
    cv.ellipse(419, 471, 9, 6, (150, 116, 104))
    cv.thick_line([(428, 496), (428, 512)], 6, (122, 76, 56))
    cv.arc(406, 508, 23, 16, 0.15 * math.pi, 0.85 * math.pi, 6,
           (122, 76, 56))
    cv.arc(450, 508, 23, 16, 0.15 * math.pi, 0.85 * math.pi, 6,
           (122, 76, 56))
    for dx, dy in [(-52, 492), (-40, 504), (52, 492), (40, 504)]:
        cv.circle(428 + dx, dy, 3, (196, 160, 128))

    # The single humour beat: a tongue tip (B/C) or one sweat drop (A).
    if st["tongue"] > 0:
        tw = 21 * st["tongue"] + 8
        th = 34 * st["tongue"] + 10
        cv.polygon([(428 - tw, 522), (428 + tw, 522),
                    (428 + tw - 4, 522 + th), (428, 522 + th + 10),
                    (428 - tw + 4, 522 + th)], (244, 132, 148))
        cv.thick_line([(428, 528), (428, 522 + th)], 5, (216, 96, 116))
        if ow:
            cv.outline([(428 - tw, 522), (428 + tw, 522),
                        (428 + tw - 4, 522 + th), (428, 522 + th + 10),
                        (428 - tw + 4, 522 + th)], ow - 3, INK)
    if st["sweat"]:
        cv.polygon([(618, 268), (600, 312), (636, 312)], (150, 205, 232))
        cv.circle(618, 312, 19, (150, 205, 232))
        cv.circle(611, 306, 6, (226, 244, 252))


# Cup geometry, fixed so the quality bands can be measured from it:
# cup width 372px (36.3% of frame), head width 368px (35.9%),
# latte pattern about 232px wide (22.7%).
CUP_CX, CUP_CY, CUP_RX, CUP_RY = 648, 752, 186, 66


def draw_pattern(cv, st):
    kind = st["pattern"]
    if kind == "rosetta":
        # Symmetric leaves along a central stem, squashed into the
        # ellipse of the latte surface.  Each leaf keeps a crema gap
        # and a crema edge so the rosetta reads at thumbnail size.
        for i in range(6):
            t = i / 5
            x = 562 + t * 138
            leaf = 27 + 17 * t
            for side in (-1, 1):
                cy = CUP_CY + side * (13 + 15 * t)
                cv.ellipse(x, cy, leaf, leaf * 0.36, FOAM, 255,
                           rot=side * 0.66)
                cv.arc(x, cy, leaf, leaf * 0.36, 0, 2 * math.pi, 4,
                       CREMA)
        cv.ellipse(744, CUP_CY, 38, 29, FOAM)          # heart tip
        cv.polygon([(714, CUP_CY - 25), (714, CUP_CY + 25),
                    (788, CUP_CY)], FOAM)
        cv.arc(744, CUP_CY, 38, 29, 0, 2 * math.pi, 4, CREMA)
        cv.thick_line([(536, CUP_CY), (784, CUP_CY)], 8, CREMA)
        cv.thick_line([(536, CUP_CY), (592, CUP_CY)], 12, FOAM)
    elif kind == "heart":
        pts = []
        for i in range(61):
            t = 2 * math.pi * i / 60
            x = 16 * math.sin(t) ** 3
            y = (13 * math.cos(t) - 5 * math.cos(2 * t)
                 - 2 * math.cos(3 * t) - math.cos(4 * t))
            pts.append((CUP_CX + x * 7.4, CUP_CY - y * 4.1 + 6))
        cv.polygon(pts, FOAM)
        cv.arc(CUP_CX - 52, CUP_CY - 22, 34, 17, math.pi * 0.9,
               math.pi * 1.7, 10, (255, 255, 250))
    else:  # shiba face in the foam, offset so the pour lands beside it
        fx = CUP_CX + 26
        cv.polygon([(fx - 84, 726), (fx - 70, 684), (fx - 24, 714)], FOAM)
        cv.polygon([(fx + 84, 726), (fx + 70, 684), (fx + 24, 714)], FOAM)
        cv.polygon([(fx - 72, 718), (fx - 64, 698), (fx - 40, 714)],
                   CREMA)
        cv.polygon([(fx + 72, 718), (fx + 64, 698), (fx + 40, 714)],
                   CREMA)
        cv.ellipse(fx, CUP_CY + 4, 94, 50, FOAM)
        cv.ellipse(fx, CUP_CY + 24, 54, 28, (255, 250, 238))
        for dx in (-40, 40):
            cv.ellipse(fx + dx, CUP_CY - 6, 10, 13, CREMA)
        cv.ellipse(fx, CUP_CY + 18, 14, 9, CREMA)
        cv.arc(fx, CUP_CY + 24, 21, 11, 0.15 * math.pi,
               0.85 * math.pi, 5, CREMA)


def draw_cup_and_pitcher(cv, st):
    ow = st["outline"]

    # Soft shadow on the counter under cup and saucer.
    cv.ellipse(CUP_CX + 14, 962, 252, 34, (90, 54, 32), 90)

    # Saucer.
    cv.ellipse(CUP_CX, 946, 238, 42, (238, 230, 214))
    cv.ellipse(CUP_CX, 940, 238, 42, (252, 246, 232))
    cv.ellipse(CUP_CX, 940, 150, 25, (232, 220, 198))
    if ow:
        cv.arc(CUP_CX, 940, 238, 42, 0, math.pi, ow, INK)

    # Cup body: ceramic, teal band, handle on the right.
    body = [(CUP_CX - CUP_RX, CUP_CY), (CUP_CX + CUP_RX, CUP_CY),
            (CUP_CX + 148, 918), (CUP_CX + 96, 946),
            (CUP_CX - 96, 946), (CUP_CX - 148, 918)]
    cv.arc(CUP_CX + 182, 840, 56, 64, -1.92, 1.92, 30, (252, 246, 232))
    cv.arc(CUP_CX + 182, 840, 56, 64, -1.92, 1.92, 30,
           (238, 226, 204), 120)
    if ow:
        cv.arc(CUP_CX + 182, 840, 71, 79, -1.92, 1.92, ow, INK)
        cv.arc(CUP_CX + 182, 840, 41, 49, -1.92, 1.92, ow, INK)
    cv.polygon(body, (252, 246, 232))
    cv.polygon([(CUP_CX - 176, 812), (CUP_CX + 176, 812),
                (CUP_CX + 160, 884), (CUP_CX - 160, 884)], st["apron"])
    cv.polygon([(CUP_CX - 176, 812), (CUP_CX + 176, 812),
                (CUP_CX + 172, 838), (CUP_CX - 172, 838)],
               tuple(min(255, c + 26) for c in st["apron"]))
    # Small cream paw print on the band.
    cv.ellipse(CUP_CX, 862, 17, 12, CREAM)
    for dx, dy in [(-23, 844), (-8, 837), (8, 837), (23, 844)]:
        cv.ellipse(CUP_CX + dx, dy, 7, 9, CREAM)
    cv.polygon([(CUP_CX - CUP_RX, CUP_CY), (CUP_CX - 128, CUP_CY),
                (CUP_CX - 108, 946), (CUP_CX - 148, 918)],
               (255, 255, 250), 130)
    if ow:
        cv.outline(body, ow, INK)

    # Latte surface: dark crema, pattern, rim light.
    cv.ellipse(CUP_CX, CUP_CY, CUP_RX, CUP_RY, (252, 246, 232))
    cv.ellipse(CUP_CX, CUP_CY, CUP_RX - 14, CUP_RY - 10, CREMA)
    cv.ellipse(CUP_CX - 40, CUP_CY - 12, 120, 36, (128, 78, 44), 120)
    draw_pattern(cv, st)
    cv.arc(CUP_CX, CUP_CY, CUP_RX - 4, CUP_RY - 3, math.pi * 1.05,
           math.pi * 1.95, 7, (255, 255, 250))
    if ow:
        cv.arc(CUP_CX, CUP_CY, CUP_RX, CUP_RY, 0, 2 * math.pi, ow, INK)

    # Steam curls, kept clear of the pour stream.
    for sx, phase in [(520, 0), (806, 1)]:
        pts = bezier((sx, 700), (sx - 26, 648), (sx + 30, 612),
                     (sx - 6, 556))
        cv.thick_line(pts, 15, (196, 178, 164), 110)
        cv.thick_line(pts, 7, (255, 255, 252), 170)

    # Right foreleg reaching to the pitcher handle.
    cv.thick_line([(528, 652), (668, 646), (796, 612)], 58, FUR)
    cv.thick_line([(528, 652), (668, 646), (796, 612)], 58, FUR_DARK, 40)

    # Milk pitcher, tilted so the spout hovers just over the surface.
    jug = [(592, 646), (648, 566), (700, 540), (792, 556),
           (824, 626), (792, 700), (688, 712), (622, 690)]
    cv.arc(812, 622, 44, 52, -1.35, 1.35, 24, STEEL_DARK)
    cv.polygon(jug, STEEL)
    cv.polygon([(648, 566), (700, 540), (730, 548), (700, 712),
                (688, 712), (622, 690), (592, 646)], STEEL_LIGHT)
    cv.polygon([(760, 550), (792, 556), (824, 626), (792, 700),
                (748, 708)], STEEL_DARK, 150)
    cv.ellipse(722, 552, 76, 24, STEEL_LIGHT, 255, rot=0.10)
    cv.ellipse(722, 552, 64, 18, FOAM, 255, rot=0.10)
    cv.polygon([(592, 646), (648, 566), (676, 576), (626, 664)],
               STEEL_LIGHT)
    # Spout lip jutting toward the cup; the stream leaves its tip.
    cv.polygon([(612, 618), (556, 664), (566, 682), (634, 662)],
               STEEL_LIGHT)
    cv.polygon([(612, 618), (556, 664), (588, 660), (634, 640)],
               STEEL)
    if ow:
        cv.outline(jug, ow, INK)
        cv.outline([(612, 618), (556, 664), (566, 682), (634, 662)],
                   ow - 2, INK)
        cv.arc(812, 622, 56, 64, -1.35, 1.35, ow - 2, INK)

    # Paw gripping the handle.
    cv.ellipse(800, 606, 42, 36, FUR_LIGHT, 255, rot=-0.4)
    cv.ellipse(792, 618, 30, 22, CREAM, 255, rot=-0.4)
    for dx, dy in [(-16, -8), (2, -14), (18, -6)]:
        cv.thick_line([(800 + dx, 596 + dy), (796 + dx, 618 + dy)],
                      5, FUR_DARK)
    if ow:
        cv.arc(800, 606, 42, 36, 0, 2 * math.pi, ow - 2, INK)

    # The pour: one continuous, tapering stream of milk from the spout
    # lip down to the latte surface, with a small splash ring.
    stream = bezier((566, 672), (584, 700), (602, 722), (618, 740))
    for i in range(len(stream) - 1):
        wdt = 13 - 6 * i / max(1, len(stream) - 1)
        cv.thick_line([stream[i], stream[i + 1]], wdt, FOAM)
    cv.ellipse(620, 742, 30, 10, FOAM)
    cv.ellipse(620, 742, 17, 6, (255, 255, 252))


def render(variant="A"):
    st = STYLES[variant]
    cv = Canvas()
    draw_background(cv, st)
    draw_dog(cv, st)
    draw_cup_and_pitcher(cv, st)
    if variant in ("A", "FINAL"):
        # Gentle vignette to finish the warm cuts.
        for cx, cy in [(-60, -60), (1084, -60), (-60, 1084),
                       (1084, 1084)]:
            soft_circle(cv, cx, cy, 440, (122, 74, 44), 52)
    return downscale(cv)


def downscale(cv):
    """Box-average the supersampled canvas to SIZE x SIZE RGB bytes."""
    src = cv.px
    out = bytearray(SIZE * SIZE * 3)
    row = W * 3
    for y in range(SIZE):
        r0 = (2 * y) * row
        r1 = r0 + row
        o = y * SIZE * 3
        for x in range(SIZE):
            i = r0 + x * 6
            j = r1 + x * 6
            out[o] = (src[i] + src[i + 3] + src[j] + src[j + 3]) >> 2
            out[o + 1] = (src[i + 1] + src[i + 4]
                          + src[j + 1] + src[j + 4]) >> 2
            out[o + 2] = (src[i + 2] + src[i + 5]
                          + src[j + 2] + src[j + 5]) >> 2
            o += 3
    return bytes(out)


def png_bytes(rgb):
    raw = bytearray()
    stride = SIZE * 3
    for y in range(SIZE):
        raw.append(0)
        raw += rgb[y * stride:(y + 1) * stride]

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
            + chunk(b"IEND", b""))


def main():
    data = png_bytes(render("FINAL"))
    with open(OUTPUT_PATH, "wb") as fh:
        fh.write(data)


if __name__ == "__main__":
    main()
