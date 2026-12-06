"""Fill the CPSC 490 poster template (poster/poster_template.pptx) and write
poster/poster.pptx. Run poster/make_figures.py first.

The template is one 10 x 7.5 in slide of grouped shapes. Shapes are found by
their name and the order in which they appear, since the template reuses
names (three "Google Shape;132;p25" section groups, two chart groups). The
text keeps the template's fonts and sizes: headers Encode Sans Condensed
10 pt bold in navy, body Open Sans 7 pt, the findings box white on navy.
The placeholder photo and the two sample-chart pictures are removed and the
figures are placed as pictures in their own positions. The layout is moved
from the template's so each figure sits by its text: left, the project, the
example board, idea 1 (the Gaussian model); middle, idea 2 (the GBT model),
idea 3 (policy iteration), V; right, the key finding in a large navy box,
the win-rate chart, next steps. The reader is assumed to know Codenames.

Content is from the thesis (Codenames Spymaster Agents for Human Guessers).

    python poster/build_poster.py

If LibreOffice and poppler are installed (soffice, pdftoppm), the build also
renders poster/poster.png for a quick look. LibreOffice keeps its profile in
cache/libreoffice_profile, inside the project. Fonts it lacks (Encode Sans
Condensed) are substituted, so the headers are a little off in the preview.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from xml.dom import minidom
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "poster_template.pptx"
OUT = ROOT / "poster.pptx"
FIG = ROOT / "figures"
EMU = 914400
NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"')
NAVY = "002060"

# -- content ------------------------------------------------------------------

TITLE = "Codenames Spymaster Agents for Human Guessers"
AUTHORS = "Shane Lee \u00b7 Advisor: Manolis Zampetakis \u00b7 Computer Science, Yale University"

def F(name: str) -> tuple:
    """A displayed equation: the picture figures/<name>.png (make_figures.py).
    The section's text is cut there into separate text boxes, stacked with the
    pictures at fixed positions (see build), so the layout does not depend on
    how an app sizes lines: Google Slides and LibreOffice differ."""
    return ("formula", name)


SECTIONS = {
    # key: (header, [paragraphs]); a paragraph is a str, a list of (text, bold) runs, or F(equation)
    "project": ("THE PROJECT", [
        "The goal of this project is to \u201csolve\u201d Codenames without an algorithm that is close to "
        "cheating, such as a spymaster and guesser that share the same word model: a spymaster agent that "
        "performs well with any human guesser, with no shared knowledge.",
        "We have LLMs guess as a stand-in for humans, and optimize spymasters for them without overfitting, "
        "so that they generalize to humans. We train against gpt-oss-120b and evaluate with Claude Sonnet 5.5.",
    ]),
    "idea1": ("IDEA 1: GAUSSIAN MODEL", [
        "We can\u2019t assume our guesser associates words exactly as we do, but we can assume their "
        "associations are similar, with some noise. So for the similarity s(x) between the clue and a board "
        "word x (from ConceptNet Numberbatch), we model the guesser\u2019s similarity as",
        F("eq_noise"),
        "If the guesser reveals words from the highest \u015d down, this gives a probability for every "
        "outcome of a clue. We choose the clue and number with the highest expected reward, summed over the "
        "words revealed:",
        F("eq_reward"),
    ]),
    "idea2": ("IDEA 2: GBT MODEL", [
        "The Gaussian model is a big simplification of how humans and LLMs guess, so we learn from actual "
        "data instead. We train a gradient-boosted tree (GBT) to predict gpt-oss-120b\u2019s guesses from 72 "
        "features: six word embeddings, human and gpt-oss free associations, and word properties. A "
        "Plackett\u2013Luce model turns its scores into pick probabilities. On held-out words its McFadden "
        "R\u00b2 is 0.35, against 0.25 for the Gaussian.",
    ]),
    "idea3": ("IDEA 3: POLICY ITERATION", [
        "The best reward depends on the situation. If the opponent has one word left, they will almost "
        "surely win next turn, so we should try to clue all our remaining words, however unlikely the "
        "guesser is to find them. In general, we should favor high-variance clues when behind and "
        "low-variance ones when ahead. So we maximize the win probability instead,",
        F("eq_win"),
        "where the turn reveals n of our words and leaves the opponent b\u2032, and V(a, b) is our chance "
        "of winning with a words left against b, estimated by policy iteration (self-play under the current "
        "V, refit V, repeat).",
    ]),
    "next": ("NEXT STEPS", [
        [("History. ", True), ("When a guesser misses one of the intended words and picks something else "
                               "instead, we can often expect them to go back for it on a later turn. Thus, "
                               "we should prefer to clue new words, since clueing the same word again is "
                               "often a waste.", False)],
        [("Blocking (minimax). ", True), ("Sometimes our opponent would have a very good clue if not for "
                                          "one of our words that interferes with it. In that case, we "
                                          "should avoid clueing that word, even if it would otherwise be a "
                                          "good clue.", False)],
    ]),
}

FINDING_HEAD = "FINAL RESULT"
FINDING_NUMBER = "60.5%"
FINDING_TEXT = ("Idea 3\u2019s win rate against Claude Sonnet 5.5 as the opposing spymaster, "
                "with Sonnet guessing for both teams")

CAPTION = "An example board from the spymaster\u2019s view."

CHART_TITLES = ["Win rate against Claude Sonnet 5.5", "Learned win probability V(a, b)"]

# Pictures: (file, rId, (x, y, w, h) in inches, alt text). Sizes match make_figures.SIZES.
PICTURES = [
    ("example_board.png", "rIdPoster1", (0.37, 3.06, 2.50, 1.55), "An example Codenames board from the spymaster's view"),
    ("win_rates.png", "rIdPoster2", (6.87, 3.22, 2.95, 2.35), "Bar chart: win rate against Claude Sonnet 5.5 for idea 1, the Gaussian model (34.0%), idea 2, the GBT model (49.0%) and idea 3, policy iteration (60.5%), with 95% intervals"),
    ("value_heatmap.png", "rIdPoster3", (3.50, 5.30, 2.95, 1.72), "Heatmap of the learned win probability V(a, b)"),
]
CAPTION_BOX = (0.15, 4.64, 2.96, 0.30)          # under the board
HEATMAP_CAPTION = "Our chance to win on our turn, with a words left against b."
HEATMAP_CAPTION_BOX = (3.50, 7.05, 2.96, 0.20)
MIDDLE_TOP_BODY_HEIGHT = 1.40     # inches; was 1.77, Idea 3 sits below it

# Where things move (inches): top-level groups by (name, occurrence) -> new top-left,
# and the findings box (navy rectangle and its text) -> (x, y, w, h).
# Columns: each section group is 3.00 wide, at x = 0.107 (left), 3.454 (middle), 6.81
# (right), so the gutters match and the right column ends under the Yale shield.
MOVE_GROUPS = {("Google Shape;158;p25", 0): (3.454, 1.436),   # Idea 2, top of the middle column
               ("Google Shape;132;p25", 1): (3.454, 2.88),    # Idea 3, under Idea 2
               ("Google Shape;142;p25", 1): (3.57, 5.10),     # heatmap title, under Idea 3
               ("Google Shape;142;p25", 0): (6.94, 2.96),     # win-rate title, under the findings box
               ("Google Shape;153;p25", 0): (6.81, 5.68),     # Next steps, under the chart
               ("Google Shape;132;p25", 2): (0.107, 4.96)}    # Idea 1, under the board
# Body text boxes shortened so they end above the figure below them (inches).
BODY_HEIGHTS = {("Google Shape;132;p25", 0, "Google Shape;136;p25"): 1.45,    # The project, above the board
                ("Google Shape;132;p25", 1, "Google Shape;136;p25"): 1.85}    # Idea 3, above V
FINDINGS_RECT = (6.85, 1.47, 2.97, 1.40)       # larger than the template's, to draw the eye
FINDINGS_TEXT = (6.95, 1.50, 2.77, 1.34)

# -- XML helpers ----------------------------------------------------------------


def frag(xml: str) -> list:
    """Nodes parsed from an XML fragment that uses the a:/p:/r: prefixes."""
    return [n for n in minidom.parseString(f"<root {NS}>{xml}</root>").documentElement.childNodes
            if n.nodeType == n.ELEMENT_NODE]


def rpr(size: int, bold: bool = False, color: str | None = None, font: str | None = "Open Sans",
        scheme: str | None = None) -> str:
    fill = (f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>' if color else
            f'<a:solidFill><a:schemeClr val="{scheme}"/></a:solidFill>' if scheme else "")
    faces = "".join(f'<a:{t} typeface="{font}"/>' for t in ("latin", "ea", "cs", "sym")) if font else ""
    return f'<a:rPr lang="en-US" sz="{size}"{" b=\"1\"" if bold else ""} dirty="0">{fill}{faces}</a:rPr>'


def run(text: str, props: str) -> str:
    return f"<a:r>{props}<a:t>{escape(text)}</a:t></a:r>"


def para(runs: str, ppr: str = "") -> str:
    return f"<a:p>{ppr}{runs}</a:p>"


def name_of(el) -> str:
    c = el.getElementsByTagName("p:cNvPr")
    return c[0].getAttribute("name") if c else ""


def find(doc, tag: str, name: str, nth: int = 0, within=None):
    hits = [e for e in (within or doc).getElementsByTagName(tag) if name_of(e) == name]
    return hits[nth]


def set_text(sp, paragraphs: list[str]) -> None:
    body = sp.getElementsByTagName("p:txBody")[0]
    for p in [c for c in body.childNodes if getattr(c, "tagName", "") == "a:p"]:
        body.removeChild(p)
    doc = sp.ownerDocument
    for xml in paragraphs:
        for n in frag(xml):
            body.appendChild(doc.importNode(n, True))


def remove(el) -> None:
    el.parentNode.removeChild(el)


def xfrm_of(el):
    return el.getElementsByTagName("a:xfrm")[0]


def set_child_height(group, child, inches: float) -> None:
    """Set a direct child's height in the group's child coordinates."""
    gx = group.getElementsByTagName("a:xfrm")[0]
    ext, chext = gx.getElementsByTagName("a:ext")[0], gx.getElementsByTagName("a:chExt")[0]
    scale = int(chext.getAttribute("cy")) / int(ext.getAttribute("cy"))
    xfrm_of(child).getElementsByTagName("a:ext")[0].setAttribute("cy", str(round(inches * EMU * scale)))


def emu(v: float) -> str:
    return str(round(v * EMU))


def place(el, x: float, y: float, w: float | None = None, h: float | None = None) -> None:
    """Top-level shape or group: new top-left (and size, for a shape). A group's
    children follow its offset, since they are placed relative to chOff."""
    xf = el.getElementsByTagName("a:xfrm")[0]
    off = xf.getElementsByTagName("a:off")[0]
    off.setAttribute("x", emu(x))
    off.setAttribute("y", emu(y))
    if w is not None:
        ext = xf.getElementsByTagName("a:ext")[0]
        ext.setAttribute("cx", emu(w))
        ext.setAttribute("cy", emu(h))


def caption_box(template, sid: str, name: str, box, text: str):
    """A copy of the template's caption text box at `box`, holding `text` in italics."""
    c = template.cloneNode(True)
    c.getElementsByTagName("p:cNvPr")[0].setAttribute("id", sid)
    c.getElementsByTagName("p:cNvPr")[0].setAttribute("name", name)
    place(c, *box)
    set_text(c, [para(run(text, rpr(700)).replace('lang="en-US"', 'lang="en-US" i="1"'), '<a:pPr algn="just"/>')])
    return c


# -- build ----------------------------------------------------------------------


def body_paragraphs(paragraphs, marker: str | None = None) -> list[str]:
    """Text paragraphs; `marker` (measuring builds only) ends the last one with
    a 1 pt white line, whose position in a render gives the text's last baseline."""
    out = []
    for i, p in enumerate(paragraphs):
        ppr = "" if i == 0 else '<a:pPr><a:spcBef><a:spcPts val="400"/></a:spcBef></a:pPr>'
        out.append(para("".join(run(t, rpr(700, bold=b)) for t, b in ([(p, False)] if isinstance(p, str) else p)),
                        ppr))
    if marker:      # its own 1 pt line: LibreOffice drops it from the PDF's text when it shares a line
        out.append(para(run(MARK + marker, rpr(100, color="FFFFFF")),
                        '<a:pPr><a:lnSpc><a:spcPts val="100"/></a:lnSpc></a:pPr>'))
    return out


def chunks(paragraphs) -> list[tuple]:
    """A section's paragraphs as ("text", [paragraphs]) and ("eq", name) items, in order."""
    out: list[tuple] = []
    for p in paragraphs:
        if isinstance(p, tuple):
            out.append(("eq", p[1]))
        elif out and out[-1][0] == "text":
            out[-1][1].append(p)
        else:
            out.append(("text", [p]))
    return out


def header_paragraph(text: str) -> list[str]:
    return [para(run(text, rpr(1000, bold=True, color=NAVY, font="Encode Sans Condensed Thin")))]


def fill_section(group, header_name: str, body_name: str, key: str, measuring: bool) -> list[tuple]:
    """Header and the body's first text chunk; returns the items after it."""
    header, paragraphs = SECTIONS[key]
    items = chunks(paragraphs)
    set_text(find(group, "p:sp", header_name), header_paragraph(header))
    marker = f"{key}0" if measuring and len(items) > 1 else None
    set_text(find(group, "p:sp", body_name), body_paragraphs(items[0][1], marker))
    return items[1:]


MARK = "EQMARK"         # prefix of the marker words (measuring builds only)
EQ_DPI = 600            # make_figures.DPI
EQ_GAP_ABOVE = 0.05     # inches from the text's last baseline to an equation's top
EQ_GAP_BELOW = 0.04     # inches from an equation's bottom to the next text box's top
GUESS_HEIGHT = 0.5      # a text chunk's height before it has been measured


def abs_box(group, child) -> tuple[float, float, float, float]:
    """A group's direct child's (x, y, w, h) on the slide, in inches."""
    gx = group.getElementsByTagName("a:xfrm")[0]
    g = lambda tag, i=0: gx.getElementsByTagName(tag)[0]
    sx = int(g("a:ext").getAttribute("cx")) / int(g("a:chExt").getAttribute("cx"))
    sy = int(g("a:ext").getAttribute("cy")) / int(g("a:chExt").getAttribute("cy"))
    cx = xfrm_of(child)
    off, ext = cx.getElementsByTagName("a:off")[0], cx.getElementsByTagName("a:ext")[0]
    x = int(g("a:off").getAttribute("x")) + (int(off.getAttribute("x")) - int(g("a:chOff").getAttribute("x"))) * sx
    y = int(g("a:off").getAttribute("y")) + (int(off.getAttribute("y")) - int(g("a:chOff").getAttribute("y"))) * sy
    return x / EMU, y / EMU, int(ext.getAttribute("cx")) * sx / EMU, int(ext.getAttribute("cy")) * sy / EMU


def solid_bars(doc) -> None:
    """The template's header bars are a small PNG (rId3) that Google Slides
    drops; each becomes a plain dark-gray rectangle of the same size."""
    for pic in list(doc.getElementsByTagName("p:pic")):
        blips = pic.getElementsByTagName("a:blip")
        if not blips or blips[0].getAttribute("r:embed") != "rId3":
            continue
        cnv = pic.getElementsByTagName("p:cNvPr")[0]
        xf = xfrm_of(pic).toxml()
        sp = frag(f'<p:sp><p:nvSpPr><p:cNvPr id="{cnv.getAttribute("id")}" name="{cnv.getAttribute("name")}" '
                  'descr="Header bar"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                  f'<p:spPr>{xf}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
                  '<a:solidFill><a:srgbClr val="2A2A2A"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr></p:sp>')[0]
        pic.parentNode.replaceChild(doc.importNode(sp, True), pic)


def equation_size(name: str) -> tuple[float, float]:
    """(width, height) in inches of figures/<name>.png at the figures' DPI."""
    from PIL import Image
    with Image.open(FIG / f"{name}.png") as im:
        return im.size[0] / EQ_DPI, im.size[1] / EQ_DPI


def build(heights: dict[str, float] | None = None) -> dict[str, float]:
    """Write poster.pptx. `heights` maps a text chunk to the distance from its
    box's top to its last baseline (measure_heights); without it the chunks
    get GUESS_HEIGHT and carry markers, for measuring. Returns each chunk's box top."""
    measuring = heights is None
    heights = heights or {}
    zin = zipfile.ZipFile(SRC)
    doc = minidom.parseString(zin.read("ppt/slides/slide1.xml"))
    rels = minidom.parseString(zin.read("ppt/slides/_rels/slide1.xml.rels"))
    tree = doc.getElementsByTagName("p:spTree")[0]

    set_text(find(doc, "p:sp", "Google Shape;130;p25"),
             [para(run(TITLE, rpr(2000, bold=True, color=NAVY, font="Encode Sans Condensed Thin")),
                   '<a:pPr><a:buClr><a:srgbClr val="FFFFFF"/></a:buClr><a:buSzPts val="3000"/></a:pPr>')])
    set_text(find(doc, "p:sp", "Google Shape;131;p25"),
             [para(run(AUTHORS, rpr(1200, color=NAVY)), '<a:pPr algn="ctr"/>')])

    # Sections, by document order of the reused group names.
    fill_section(find(doc, "p:grpSp", "Google Shape;132;p25", 0), "Google Shape;134;p25", "Google Shape;136;p25", "project", measuring)
    rest = {"idea1": fill_section(find(doc, "p:grpSp", "Google Shape;132;p25", 2), "Google Shape;134;p25",
                                  "Google Shape;136;p25", "idea1", measuring)}
    mid_top = find(doc, "p:grpSp", "Google Shape;158;p25")
    fill_section(mid_top, "Google Shape;160;p25", "Google Shape;162;p25", "idea2", measuring)
    set_child_height(mid_top, find(mid_top, "p:sp", "Google Shape;162;p25"), MIDDLE_TOP_BODY_HEIGHT)
    rest["idea3"] = fill_section(find(doc, "p:grpSp", "Google Shape;132;p25", 1), "Google Shape;134;p25",
                                 "Google Shape;136;p25", "idea3", measuring)
    fill_section(find(doc, "p:grpSp", "Google Shape;153;p25"), "Google Shape;155;p25", "Google Shape;157;p25", "next", measuring)

    # The findings box: one number, large.
    ctr = '<a:pPr algn="ctr"/>'
    set_text(find(doc, "p:sp", "Google Shape;151;p25"),
             [para(run(FINDING_HEAD, rpr(1000, bold=True, scheme="lt1", font="Encode Sans Condensed Thin")), ctr),
              para(run(FINDING_NUMBER, rpr(4000, bold=True, color="FFFFFF", font="Calibri")),
                   '<a:pPr algn="ctr"><a:lnSpc><a:spcPct val="90000"/></a:lnSpc></a:pPr>'),
              para(run(FINDING_TEXT, rpr(800, color="FFFFFF", font="Calibri")), ctr)])

    # Charts: keep each group's title, drop the sample picture and axis labels.
    for i, title in enumerate(CHART_TITLES):
        g = find(doc, "p:grpSp", "Google Shape;142;p25", i)
        set_text(find(g, "p:sp", "Google Shape;145;p25"),
                 [para(run(title, rpr(1000, bold=True, color=NAVY, font=None)), '<a:pPr algn="ctr"/>')])
        for n in ("Google Shape;144;p25", "Google Shape;146;p25"):
            remove(find(g, "p:sp", n))
        remove(find(g, "p:pic", "Google Shape;143;p25"))

    # The photo slot: replaced by the board (left column) and captions at the top level.
    photo = find(doc, "p:grpSp", "Google Shape;137;p25")
    template_caption = find(photo, "p:sp", "Google Shape;139;p25")
    tree.appendChild(caption_box(template_caption, "2001", "Board caption", CAPTION_BOX, CAPTION))
    tree.appendChild(caption_box(template_caption, "2010", "Heatmap caption", HEATMAP_CAPTION_BOX, HEATMAP_CAPTION))
    remove(photo)

    # The new layout.
    for (gname, nth), (x, y) in MOVE_GROUPS.items():
        place(find(doc, "p:grpSp", gname, nth), x, y)
    for (gname, nth, body), h in BODY_HEIGHTS.items():
        g = find(doc, "p:grpSp", gname, nth)
        set_child_height(g, find(g, "p:sp", body), h)
    place(find(doc, "p:sp", "Rectangle 22"), *FINDINGS_RECT)
    place(find(doc, "p:sp", "Google Shape;151;p25"), *FINDINGS_TEXT)

    solid_bars(doc)

    # Equations and the text after them, stacked under each section's first chunk.
    pictures = list(PICTURES)
    tops: dict[str, float] = {}
    sid = 2100
    for key, items in rest.items():
        group = find(doc, "p:grpSp", "Google Shape;132;p25", {"idea3": 1, "idea1": 2}[key])
        body = find(group, "p:sp", "Google Shape;136;p25")
        bx, by, bw, _ = abs_box(group, body)
        tops[f"{key}0"] = by
        y = by + heights.get(f"{key}0", GUESS_HEIGHT)
        for i, (kind, content) in enumerate(items, start=1):
            if kind == "eq":
                w, h = equation_size(content)
                y += EQ_GAP_ABOVE
                pictures.append((f"{content}.png", f"rIdEq_{content}", (bx + (bw - w) / 2, y, w, h),
                                 EQUATION_ALT[content]))
                y += h + EQ_GAP_BELOW
                continue
            name = f"{key}{i}"
            box = body.cloneNode(True)
            box.getElementsByTagName("p:cNvPr")[0].setAttribute("id", str(sid))
            box.getElementsByTagName("p:cNvPr")[0].setAttribute("name", f"{key} text {i}")
            sid += 1
            followed = i < len(items)
            set_text(box, body_paragraphs(content, name if measuring and followed else None))
            hh = heights.get(name, GUESS_HEIGHT)
            place(box, bx, y, bw, hh + 0.1)
            tree.appendChild(box)
            tops[name] = y
            y += hh
    rel_root = rels.documentElement
    for k, (fname, rid, (x, y, w, h), alt) in enumerate(pictures):
        pic = frag(
            f'<p:pic><p:nvPicPr><p:cNvPr id="{2002 + k}" name="{escape(fname)}" descr="{escape(alt)}"/>'
            '<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')[0]
        tree.appendChild(doc.importNode(pic, True))
        r = rels.createElement("Relationship")
        r.setAttribute("Id", rid)
        r.setAttribute("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
        r.setAttribute("Target", f"../media/poster_{fname}")
        rel_root.appendChild(r)

    decl = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    slide_xml = decl + doc.documentElement.toxml()
    rels_xml = decl + rel_root.toxml()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "ppt/slides/slide1.xml":
                data = slide_xml.encode()
            elif item.filename == "ppt/slides/_rels/slide1.xml.rels":
                data = rels_xml.encode()
            zout.writestr(item, data)
        for fname, *_ in pictures:
            zout.write(FIG / fname, f"ppt/media/poster_{fname}")
    print("wrote", OUT)
    return tops


EQUATION_ALT = {
    "eq_noise": "s-hat(x) = s(x) + epsilon(x), epsilon(x) ~ N(0, sigma squared)",
    "eq_reward": "R(x) = 1 if x is ours, -0.2 if neutral, -1 if the opponent's, -10 if the assassin",
    "eq_win": "W(c, k) = sum over outcomes of P(outcome) times (1 - V(b', a - n))",
}


def to_pdf(tmp: str) -> Path:
    """poster.pptx as a PDF in `tmp`, through LibreOffice."""
    profile = (ROOT.parent / "cache" / "libreoffice_profile").resolve()
    subprocess.run(["soffice", f"-env:UserInstallation=file://{profile}", "--headless",
                    "--convert-to", "pdf", "--outdir", tmp, str(OUT)], check=True, capture_output=True)
    return Path(tmp) / "poster.pdf"


def measure_heights(tops: dict[str, float]) -> dict[str, float]:
    """Each marked text chunk's last baseline below its box top, in inches,
    from the markers' boxes in a LibreOffice render (pdftotext -bbox, points)."""
    import re
    with tempfile.TemporaryDirectory() as tmp:
        pdf = to_pdf(tmp)
        html = subprocess.run(["pdftotext", "-bbox", str(pdf), "-"], check=True, capture_output=True,
                              text=True).stdout
    out = {}
    for y1, t in re.findall(r'yMax="([\d.]+)">([^<]*)<', html):
        if t.startswith(MARK):
            out[t[len(MARK):]] = float(y1) / 72 - tops[t[len(MARK):]]
    return out


def render() -> None:
    """poster/poster.png from the .pptx, through LibreOffice (PDF) and pdftoppm."""
    if not (shutil.which("soffice") and shutil.which("pdftoppm")):
        print("no soffice/pdftoppm: skipping the PNG preview")
        return
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", str(to_pdf(tmp)),
                        str(ROOT / "poster")], check=True)
    print("wrote", ROOT / "poster.png")


if __name__ == "__main__":
    tops = build()
    if shutil.which("soffice") and shutil.which("pdftotext"):
        build(measure_heights(tops))
    else:
        print("no soffice/pdftotext: text after each equation left at a guessed position")
    render()
