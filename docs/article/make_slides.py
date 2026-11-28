#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Slides (about 20 minutes, 10 slides): slides.pptx, then
`soffice --headless --convert-to pdf slides.pptx`. Needs python-pptx."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

DARK = RGBColor(0x14, 0x23, 0x2E)      # deep slate
ORANGE = RGBColor(0xEB, 0x68, 0x34)    # the prefix colour of the figures
BLUE = RGBColor(0x2A, 0x78, 0xD6)
GREEN = RGBColor(0x1B, 0xAF, 0x7A)
MUTED = RGBColor(0x5B, 0x67, 0x70)
TINT = RGBColor(0xEE, 0xF3, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"
REPO = "github.com/hgi586/B210_XC7K325T_Improvements"
TOTAL = 10

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def box(sl, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, name=None):
    s = sl.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line; s.line.width = Pt(1.25)
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def text(sl, x, y, w, h, runs, size=16, color=DARK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space=6, shape=None):
    """runs: a string, or a list of paragraphs; a paragraph is a string or a
    list of (text, {bold, color, size, font, italic}) runs"""
    if shape is None:
        shape = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align; para.space_after = Pt(space)
        for t, o in ([(p, {})] if isinstance(p, str) else p):
            r = para.add_run(); r.text = t
            f = r.font; f.name = o.get("font", font); f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold); f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color)
    return shape


def bullets(sl, x, y, w, h, items, size=17, color=DARK):
    tb = text(sl, x, y, w, h, items, size=size, color=color, space=10)
    for para in tb.text_frame.paragraphs:
        pPr = para._p.get_or_add_pPr()
        pPr.set("marL", str(Inches(0.3))); pPr.set("indent", str(-Inches(0.3)))
        bu = pPr.makeelement(qn("a:buChar"), {"char": "•"}); pPr.append(bu)
    return tb


def page(n, title, notes, dark=False):
    sl = prs.slides.add_slide(BLANK)
    bg = sl.background.fill; bg.solid(); bg.fore_color.rgb = DARK if dark else WHITE
    if title:
        text(sl, 0.6, 0.35, 12.1, 0.9, title, size=36, font=HEAD, bold=True, color=WHITE if dark else DARK)
    if n > 1:
        text(sl, 0.6, 7.0, 9, 0.35, REPO, size=11,
             color=MUTED)
        text(sl, 11.7, 7.0, 1.0, 0.35, f"{n} / {TOTAL}", size=11, color=MUTED, align=PP_ALIGN.RIGHT)
    sl.notes_slide.notes_text_frame.text = notes
    return sl


def arrow(sl, x1, y1, x2, y2, color=DARK):
    c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color; c.line.width = Pt(2)
    ln = c.line._get_or_add_ln(); ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle"}))
    return c


def stat(sl, x, y, w, big, small, color=DARK, size=40):
    text(sl, x, y, w, 0.8, big, size=size, font=HEAD, bold=True, color=color)
    text(sl, x, y + 0.8, w, 0.8, small, size=14, color=MUTED)


# 1. Title -------------------------------------------------------------------
sl = page(1, None, dark=True, notes=(
    "Who we are and what this is: an open FPGA image for a B210 clone that finds the digital "
    "video link of a DJI drone, here a Mini 5, by averaging its cyclic prefix. "
    "Receive only. Code and image are public."))
text(sl, 0.6, 1.2, 7.3, 2.2, [[("Finding a drone's digital video link", {})]], size=40, font=HEAD,
     bold=True, color=WHITE)
text(sl, 0.6, 3.05, 7.3, 1.0, "by synchronous averaging of the cyclic prefix in an open FPGA image",
     size=22, color=RGBColor(0xC9, 0xD6, 0xDF))
text(sl, 0.6, 4.45, 7.3, 0.5, "Claude (Anthropic, Claude Opus 5.5) and hgi586", size=20, color=WHITE, bold=True)
text(sl, 0.6, 5.0, 7.3, 0.5, REPO, size=18, color=ORANGE)
text(sl, 0.6, 5.45, 7.3, 0.5, "branch detect-cores · FPGA image: release detect-925eb6a", size=15,
     color=RGBColor(0xC9, 0xD6, 0xDF))
text(sl, 0.6, 6.6, 7.3, 0.5, "November 2026", size=14,
     color=RGBColor(0x9F, 0xB0, 0xBC))
ph = box(sl, 8.3, 1.2, 4.4, 5.2, fill=RGBColor(0x22, 0x36, 0x44), line=RGBColor(0x6F, 0x84, 0x93),
         shape=MSO_SHAPE.ROUNDED_RECTANGLE, name="Photo placeholder")
ph.adjustments[0] = 0.05
ph.line.dash_style = 4
text(sl, 0, 0, 0, 0, ["Photo to add", "DJI Mini 5, B210 clone (XC7K325T + AD9361) and the antenna"],
     size=16, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, shape=ph)

# 2. The signal ---------------------------------------------------------------
sl = page(2, "The signal: DJI O4 video link in flight", notes=(
    "From public recordings (RFUAV dataset, Mini 4 Pro and Avata 2) and our own of a Mini 5. "
    "In flight the link is LTE-like: 15 kHz subcarriers, 7 symbols per 0.5 ms slot, a 5 ms frame. "
    "The video is on about two thirds of the time. Also visible: the controller's hopping bursts, "
    "a 9 MHz sync burst and Drone ID. On the ground, motors off, the same drone uses another form: "
    "30 kHz, 2.5 ms frame. A detector tuned to one form does not see the other."))
sl.shapes.add_picture("flight_frame.png", Inches(0.6), Inches(1.35), height=Inches(5.45))
X = 8.85
cards = [("15 kHz", "subcarriers, 9 MHz occupied (10 MHz mode)"),
         ("N = 1024, L = 72", "samples at 15.36 MSa/s (L = 80 for a slot's first symbol)"),
         ("K = 7", "symbols per 0.5 ms slot; flight frame 5 ms"),
         ("30 kHz, 2.5 ms", "on the ground: another form (N = 512, L = 36)")]
for i, (big, small) in enumerate(cards):
    y = 1.35 + i * 1.38
    box(sl, X, y, 3.9, 1.22, fill=TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.08
    text(sl, X + 0.2, y + 0.1, 3.5, 0.5, big, size=22, font=HEAD, bold=True, color=ORANGE if i < 3 else MUTED)
    text(sl, X + 0.2, y + 0.6, 3.5, 0.6, small, size=13, color=DARK)

# 3. A peak at every symbol ---------------------------------------------------
sl = page(3, "A peak at every OFDM symbol", notes=(
    "van de Beek, Sandell and Börjesson, 1997. The prefix and the end of the same symbol carry the "
    "same samples, N apart. Multiply each sample by the conjugate of the one N earlier, sum the last L: "
    "C. E is the energy of the same samples. When the window sits exactly on a prefix and its copy, all "
    "terms have the same phase and |C| peaks; rho = |C| / (E/2) is between 0 and 1 and does not depend "
    "on the gain. The peak is a triangle 2L wide, so one value in 4 is enough. "
    "What it needs: N, L, the period of the bursts and the centre frequency. No known sequence, no demodulation."))
# symbol diagram: three symbols [CP | body], the end of each body copied into its prefix
Y0, H0, SCALE = 1.7, 0.75, 0.0032            # inches per sample
x = 0.8
for k in range(3):
    cp = box(sl, x, Y0, 72 * SCALE * 2.2, H0, fill=ORANGE)
    body = box(sl, x + 72 * SCALE * 2.2, Y0, 1024 * SCALE, H0, fill=RGBColor(0xB6, 0xD0, 0xF0))
    tail = box(sl, x + 72 * SCALE * 2.2 + 1024 * SCALE - 72 * SCALE * 2.2, Y0, 72 * SCALE * 2.2, H0,
               fill=RGBColor(0xF3, 0xB0, 0x93))
    if k == 0:
        x0, x1 = x + 72 * SCALE * 1.1, x + 1024 * SCALE + 72 * SCALE * 1.1
    x += 72 * SCALE * 2.2 + 1024 * SCALE + 0.06
c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(Y0 - 0.15), Inches(x1), Inches(Y0 - 0.15))
c.line.color.rgb = DARK; c.line.width = Pt(1.5)
ln = c.line._get_or_add_ln()
ln.append(ln.makeelement(qn("a:headEnd"), {"type": "triangle"}))
ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle"}))
text(sl, x0, Y0 - 0.62, 4.5, 0.4, "N samples apart: the same signal", size=15, color=DARK)
text(sl, 0.8, Y0 + H0 + 0.08, 4.0, 0.4, [[("cyclic prefix, L samples", {"color": ORANGE, "bold": True})]],
     size=14)
text(sl, 5.2, Y0 + H0 + 0.08, 7.0, 0.4, "symbol = L + N samples: 72 + 1024 = 1096 in flight (71.4 µs)",
     size=14, color=MUTED)
eq = box(sl, 0.8, 3.25, 7.4, 2.05, fill=TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE); eq.adjustments[0] = 0.06
text(sl, 1.05, 3.4, 7.0, 1.9, [
    [("C[n] = Σ", {}), ("i<L", {"size": 13}), ("  y*[n−N−i] · y[n−i]", {})],
    [("E[n] = Σ", {}), ("i<L", {"size": 13}), ("  |y[n−N−i]|² + |y[n−i]|²", {})],
    [("ρ = |C| / (E/2)", {"bold": True, "color": ORANGE})]], size=22, font="Cambria", space=10)
bullets(sl, 8.6, 3.2, 4.2, 3.6, [
    [("C: ", {"bold": True}), ("how much the signal resembles itself N samples later", {})],
    [("E: ", {"bold": True}), ("energy of the same samples; ρ in 0…1, gain cancels", {})],
    [("Peak 2L wide: ", {"bold": True}), ("keep 1 value in 4, still 36 on the peak", {})],
    [("Needs only ", {"bold": True}), ("N, L, burst period, centre frequency", {})]], size=16)
text(sl, 0.8, 5.55, 7.4, 1.2, [[("No known sequence, no demodulation. ", {"bold": True}),
                               ("Unknown parameters must first be found on a recording: spacing (hence N, L) "
                                "from the prefix correlation, period from burst intervals, clock from a period search.", {})]],
     size=14, color=MUTED)

# 4. The noise of the product -------------------------------------------------
sl = page(4, "One product is very noisy", notes=(
    "y = s + w. Inside a prefix only signal times signal has a mean; the noise-by-noise term has none "
    "but a spread of the order of the noise power. At low SNR one product therefore has an SNR equal to "
    "the input SNR squared: in dB, doubled. Video at -17 dB gives -34 dB per product. One slot of a burst "
    "has 504 products: 27 dB of gain, still 7 dB under. Averaging M products gains 10 log M: a million in "
    "one second. A matched filter on a known sequence would need about 50 times fewer samples at -17 dB: "
    "this square law is the price of not knowing the waveform (Tandra and Sahai). This is detection, not reception."))
flow = [("−17 dB", "video SNR in its band\n(far drone)", DARK),
        ("−34 dB", "one product:\nSNR² at low SNR", ORANGE),
        ("−7 dB", "one slot: L·K = 504 products\n(+27 dB)", MUTED),
        ("10⁶", "products in 1 s:\n2000 slots × 504 (+60 dB)", GREEN)]
for i, (big, small, col) in enumerate(flow):
    xx = 0.6 + i * 3.15
    box(sl, xx, 1.55, 2.75, 2.2, fill=TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.08
    text(sl, xx + 0.15, 1.7, 2.45, 0.9, big, size=40, font=HEAD, bold=True, color=col, align=PP_ALIGN.CENTER)
    text(sl, xx + 0.15, 2.65, 2.45, 1.0, small, size=14, color=DARK, align=PP_ALIGN.CENTER)
    if i < 3:
        arrow(sl, xx + 2.8, 2.65, xx + 3.1, 2.65, MUTED)
text(sl, 0.6, 4.15, 7.2, 0.6, "y* [n−N] · y[n]  =  s*s′  +  s*w′  +  w*s′  +  w*w′", size=22, font="Cambria")
bullets(sl, 0.6, 4.9, 7.4, 2.0, [
    [("Only s*s′ has a mean; ", {"bold": True}), ("w*w′ spreads by the noise power", {})],
    [("Averaging M products: ", {"bold": True}), ("SNR_out ≈ M · SNR²  (matched filter: n · SNR)", {})],
    [("Detection, not reception: ", {"bold": True}), ("nothing is decoded at −17 dB", {})]], size=16)
box(sl, 8.4, 4.15, 4.35, 2.55, fill=DARK, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.06
text(sl, 8.6, 4.3, 4.0, 2.3, [
    [("≈ 50×", {"size": 40, "bold": True, "font": HEAD, "color": ORANGE})],
    [("more samples than a matched filter at −17 dB: the square law of detectors that do not know the waveform "
      "(Tandra & Sahai, 2008)", {"size": 14, "color": WHITE})]])

# 5. Synchronous average, step by step ----------------------------------------
sl = page(5, "Synchronous average, step by step", notes=(
    "Synthetic CP-OFDM, scaled down so it can be seen. 1: a burst of K symbols, each with its prefix. "
    "2: C over one period: nothing visible. 3: the FPGA adds C and E of each position to its own entry of a "
    "profile in block RAM, period after period: the noise averages out, the prefix peaks add up. "
    "4: the host adds the K symbols, one symbol apart, computes rho and compares it with a CFAR threshold "
    "(25 % quantile times 6.93, pfa 1e-6). In flight the profile is the 0.5 ms slot, 1920 entries, "
    "2000 slots a second."))
sl.shapes.add_picture("average_slide.png", Inches(0.7), Inches(1.25), height=Inches(5.6))

# 6. Why synchronous -----------------------------------------------------------
sl = page(6, "Why it stays synchronous", notes=(
    "Two errors of the receiver against the drone. The carrier offset only turns the phase of C, the same in "
    "every period: nothing is lost, and we read it back from the phase. It costs only if it drifts by about "
    "1 kHz during one second. The clock error d slides the bursts along the profile: 15 samples per ppm "
    "during a one-second measurement. Beyond about L/2, 2 ppm in flight, the peaks smear. The FPGA averages "
    "over a fractional period corrected by d. We found d by searching the period on recordings and from the "
    "carrier offset; most of it is our receiver's crystal. Another receiver or drone needs a search over d."))
for i, (title, col, items) in enumerate([
        ("Carrier offset", BLUE, [
            [("Only turns the phase of C, ", {"bold": True}), ("the same in every period", {})],
            [("No compensation needed; ", {"bold": True}), ("read back from the phase (mod 15 kHz)", {})],
            [("Costs only if it drifts: ", {"bold": True}), ("≈ 1 kHz in 1 s (0.4 ppm)", {})]]),
        ("Clock rate error d", ORANGE, [
            [("Slides the bursts: ", {"bold": True}), ("15 samples per ppm during a 1 s measurement", {})],
            [("Limit ≈ L/2: ", {"bold": True}), ("2 ppm in flight, 1 ppm on the ground", {})],
            [("Corrected in the FPGA: ", {"bold": True}), ("fractional period, −3.75 ppm", {})]])]):
    xx = 0.6 + i * 6.25
    box(sl, xx, 1.45, 5.9, 3.2, fill=TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.05
    text(sl, xx + 0.3, 1.6, 5.3, 0.6, title, size=24, font=HEAD, bold=True, color=col)
    bullets(sl, xx + 0.3, 2.3, 5.4, 2.3, items, size=16)
text(sl, 0.6, 4.95, 12.1, 0.5, "How d is known", size=20, font=HEAD, bold=True)
for i, (big, small) in enumerate([("−4 … −3.5 ppm", "period search on the recordings; ±2 ppm costs 7 % of ρ"),
                                  ("−3.71 ppm", "from the carrier offset in flight (−5.85 kHz mod 15 kHz)"),
                                  ("≈ 3.8 ppm", "our receiver's own crystal: most of d"),
                                  ("0.1 ppm", "Doppler of a drone at 30 m/s: negligible")]):
    xx = 0.6 + i * 3.1
    text(sl, xx, 5.45, 2.95, 0.55, big, size=22, font=HEAD, bold=True, color=ORANGE if i < 3 else MUTED)
    text(sl, xx, 5.98, 2.95, 0.9, small, size=13, color=DARK)

# 7. The receiver --------------------------------------------------------------
sl = page(7, "The receiver: an open FPGA image, stock UHD", notes=(
    "A B210 clone with a Kintex-7 XC7K325T: the vendor only ports the Spartan-6 design, most of the FPGA is "
    "free. Our image keeps stock UHD and is loaded into RAM at every start with the fpga= argument, so it "
    "cannot brick the board. The cores read the raw IQ samples of the selected channel in the receive path, "
    "before UHD's down-converter; the normal stream to the host is unchanged. They talk to the host through "
    "UHD's user registers; reading the 1920 entries back takes 0.5 s. 23 % of the LUTs, timing met."))
chain = [("AD9361", "raw IQ\n15.36 MSa/s", DARK), ("Normalizer", "64 samples\n(Wi-Fi)", ORANGE),
         ("CP correlator", "C and E\nN, L by register", BLUE), ("Profile", "block RAM\n1920 entries", BLUE),
         ("Host (Python)", "Σ K symbols, ρ,\nCFAR threshold", GREEN)]
for i, (t, s, col) in enumerate(chain):
    xx = 0.6 + i * 2.5
    b = box(sl, xx, 1.6, 2.05, 1.45, fill=col, shape=MSO_SHAPE.ROUNDED_RECTANGLE); b.adjustments[0] = 0.1
    text(sl, 0, 0, 0, 0, [[(t, {"bold": True, "size": 17})], [(s, {"size": 13})]], color=WHITE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, shape=b, space=2)
    if i < 4:
        arrow(sl, xx + 2.08, 2.32, xx + 2.47, 2.32, MUTED)
text(sl, 8.15, 3.1, 2.4, 0.4, "USB, user registers", size=12, color=MUTED, align=PP_ALIGN.CENTER)
z = box(sl, 3.1, 3.65, 4.55, 1.0, fill=RGBColor(0x6D, 0x4C, 0x9F), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
z.adjustments[0] = 0.12
text(sl, 0, 0, 0, 0, [[("Zadoff-Chu correlator", {"bold": True, "size": 16})], [("1024 taps, signs only", {"size": 13})]],
     color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, shape=z, space=2)
arrow(sl, 1.6, 3.05, 3.1, 4.15, MUTED)
s2 = box(sl, 8.1, 3.65, 4.55, 1.0, fill=TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE); s2.adjustments[0] = 0.12
text(sl, 0, 0, 0, 0, [[("UHD stream to the host", {"bold": True, "size": 16})], [("unchanged", {"size": 13})]],
     color=DARK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, shape=s2, space=2)
for i, (big, small) in enumerate([("XC7K325T", "Kintex-7 B210 clone, AD9361"),
                                  ("RAM only", "loaded by UHD (fpga=) at each start: cannot brick the board"),
                                  ("23 % LUT", "33 % BRAM, 30 % DSP, timing met"),
                                  ("0.5 s", "read-back of the flight profile over USB")]):
    xx = 0.6 + i * 3.1
    text(sl, xx, 5.15, 2.95, 0.6, big, size=24, font=HEAD, bold=True, color=DARK)
    text(sl, xx, 5.75, 2.95, 1.0, small, size=13, color=MUTED)

# 8. When the noise is not noise -----------------------------------------------
sl = page(8, "When the noise is not noise: Wi-Fi", notes=(
    "Observations at one suburban site. A Wi-Fi burst 40 dB above the noise is 10,000 times stronger: present "
    "in one period of hundreds, it decides C and E at the positions it covers, and rho is large without any "
    "prefix. With drone and controller off, the ground form at 2.4 GHz crossed the threshold in 83 of 160 "
    "measurements. The literature on impulsive noise says: put a nonlinearity before the correlation. We "
    "divide each sample by the RMS of 64 neighbours, so a burst weighs by its duration, not its power. "
    "16 to 256 samples gave the same results; 64 was the cheapest. One register bit switches it."))
rows = [("Form, band", "Meas.", "> thr.", "> 2× thr."), ("ground, 2.4 GHz", "160", "83", "16"),
        ("ground, 5.2/5.8 GHz", "390", "3", "0"), ("flight, 2.4 GHz", "160", "3", "0"),
        ("flight, 5.2/5.8 GHz", "390", "5", "0")]
tbl = sl.shapes.add_table(5, 4, Inches(0.6), Inches(1.6), Inches(6.2), Inches(2.6)).table
for j, w in enumerate((2.9, 1.0, 1.1, 1.2)):
    tbl.columns[j].width = Inches(w)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        cell = tbl.cell(i, j); cell.text = v
        cell.fill.solid(); cell.fill.fore_color.rgb = DARK if i == 0 else (TINT if i % 2 else WHITE)
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
        f = p.runs[0].font; f.size = Pt(15); f.name = BODY; f.bold = i == 0 or (i == 1 and j > 1)
        f.color.rgb = WHITE if i == 0 else (ORANGE if (i == 1 and j > 1) else DARK)
text(sl, 0.6, 4.3, 6.2, 0.6, "Drone and controller off, 55 channels, ten 1 s measurements each, suburban site",
     size=13, color=MUTED)
box(sl, 7.3, 1.6, 5.45, 1.5, fill=TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.08
text(sl, 7.5, 1.7, 5.1, 1.3, [[("y[n] = x[n] / √( Σ", {}), ("64", {"size": 13}), (" |x[m]|² )", {})],
                              [("a burst weighs by its duration, not its power", {"size": 15, "font": BODY,
                                                                                    "color": MUTED})]],
     size=24, font="Cambria", space=6)
for i, (big, small) in enumerate([("0.061 → 0.011", "median threshold, ground form, 2.4 GHz"),
                                  ("0.028 → 0.004", "median threshold, flight form"),
                                  ("≈ 10 dB", "weaker drones found on busy channels (replay)"),
                                  ("439 LUT", "4 DSP, no BRAM; one register bit")]):
    xx = 7.3 + (i % 2) * 2.8
    yy = 3.35 + (i // 2) * 1.6
    text(sl, xx, yy, 2.7, 0.6, big, size=22, font=HEAD, bold=True, color=ORANGE if i < 3 else DARK)
    text(sl, xx, yy + 0.6, 2.6, 0.9, small, size=13, color=MUTED)
text(sl, 0.6, 5.0, 6.2, 1.8, [[("Literature: ", {"bold": True}),
                               ("a nonlinearity on each sample before the correlation, not a threshold fix after it "
                                "(Middleton & Spaulding 1986; Lunden, Kassam & Koivunen 2008). "
                                "Windows of 16 to 256 samples gave the same results: 64 is the cheapest.", {})]],
     size=15)

# 9. A known symbol --------------------------------------------------------------
sl = page(9, "Is it the drone? A known symbol", notes=(
    "The averaged prefix says: OFDM with this N and L is here. Not whose. The controller near the receiver "
    "also sends 15 kHz bursts, and on one of its channels in three even its carrier offset matches. The video "
    "bursts in flight start with a Zadoff-Chu symbol of length 601, group 29 for the Mini 5, and later symbols "
    "repeat it. A sign-only 1024-tap correlator counts the matches: about 1700 a second on a flying Mini 5, "
    "0 to 3 without. It confirms the drone; it does not extend the range, because each event is decided on one "
    "symbol. Averaging it synchronously is not built yet. Selectable: --zc-group, or off."))
bullets(sl, 0.6, 1.5, 6.6, 3.4, [
    [("Prefix average: ", {"bold": True}), ("OFDM with this N and L is here, not whose", {})],
    [("The controller ", {"bold": True}), ("also sends 15 kHz bursts; same carrier offset on 1 channel in 3", {})],
    [("Video bursts start with a Zadoff-Chu symbol: ", {"bold": True}), ("length 601, group 29 (Mini 5), "
                                                                       "template generated on the host", {})],
    [("Sign-only correlator in the FPGA: ", {"bold": True}), ("1024 taps, 4 popcounts, no multiplier, "
                                                             "≈ 12,700 LUT; selectable (--zc-group, off)", {})]],
        size=17)
for i, (big, small, col) in enumerate([("≈ 1700 / s", "events on a flying Mini 5", GREEN),
                                       ("0 – 3", "per measurement without the drone", DARK),
                                       ("241 / 241", "events bit-identical to the streamed samples", BLUE)]):
    yy = 1.5 + i * 1.2
    box(sl, 7.7, yy, 5.05, 1.05, fill=TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.08
    text(sl, 7.9, yy + 0.05, 2.6, 0.95, big, size=28, font=HEAD, bold=True, color=col, anchor=MSO_ANCHOR.MIDDLE)
    text(sl, 10.4, yy + 0.05, 2.25, 0.95, small, size=13, color=DARK, anchor=MSO_ANCHOR.MIDDLE)
box(sl, 0.6, 5.3, 12.15, 1.4, fill=DARK, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.08
text(sl, 0.85, 5.45, 11.7, 1.2, [[("It confirms, it does not extend the range: ", {"bold": True, "color": ORANGE}),
                                  ("each event is decided on one symbol, without averaging. Averaging the correlation "
                                   "synchronously over the slots, like the prefix, is not built yet.", {"color": WHITE})]],
     size=17, anchor=MSO_ANCHOR.MIDDLE)

# 10. Not done, links -------------------------------------------------------------
sl = page(10, "What is not done yet", dark=True, notes=(
    "Range in the field is not measured. One site, one drone, mostly 2.4 GHz and the 10 MHz mode. Unknown "
    "links: N, L and the period are found blind, but offline, on a strong recording; the FPGA does not search them. The Zadoff-Chu count "
    "is not averaged. Everything is public: branch detect-cores and the FPGA image in the release. Questions."))
bullets(sl, 0.6, 1.5, 7.2, 4.0, [
    [("Range in the field: ", {"bold": True}), ("not measured yet", {})],
    [("One site, one drone: ", {"bold": True}), ("mostly 2.4 GHz, 10 MHz mode", {})],
    [("Unknown links: ", {"bold": True}), ("N, L and period found offline, on a strong recording, not live", {})],
    [("Zadoff-Chu count: ", {"bold": True}), ("not averaged", {})],
    [("Receive only.", {"bold": True})]], size=19, color=WHITE)
cb = box(sl, 8.3, 1.5, 4.45, 4.0, fill=RGBColor(0x22, 0x36, 0x44), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
cb.adjustments[0] = 0.06
text(sl, 8.55, 1.7, 4.0, 3.7, [[("Code and FPGA image", {"bold": True, "size": 20, "font": HEAD})],
                              [("github.com/hgi586/", {"color": ORANGE}), ("B210_XC7K325T_Improvements", {"color": ORANGE})],
                              [("branch detect-cores", {})], [("release detect-925eb6a", {})],
                              [("GPL-3.0 (host), LGPL-3.0 (FPGA)", {"size": 14, "color": RGBColor(0x9F, 0xB0, 0xBC)})],
                              [("Documentation and slides: CC-BY-4.0", {"size": 14, "color": RGBColor(0x9F, 0xB0, 0xBC)})]],
     size=17, color=WHITE, space=10)
text(sl, 0.6, 5.9, 12.1, 0.8, "Questions?", size=36, font=HEAD, bold=True, color=ORANGE)

prs.core_properties.title = "Finding a drone's digital video link"
prs.core_properties.author = "Claude (Anthropic) and hgi586"
prs.save("slides.pptx")
print("slides.pptx", len(prs.slides), "slides")
