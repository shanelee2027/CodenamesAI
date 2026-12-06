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
    """A displayed equation: the picture figures/<name>.png (make_figures.py),
    on its own line. The text keeps an empty centered line of the picture's
    height, holding only a 1 pt white marker; build() finds the marker in a
    LibreOffice render and places the picture over the line."""
    return ("formula", name)


SECTIONS = {
    # key: (header, [paragraphs]); a paragraph is a str, a list of (text, bold) runs, or F(equation)
    "project": ("THE PROJECT", [
        "The goal of this project is to \u201csolve\u201d Codenames without an algorithm that is close to "
        "cheating, such as a spymaster and guesser that share the same word model. That is, to create a "
        "spymaster agent that performs well with any human as the guesser, even with no prior connection "
        "or shared knowledge.",
        "To do this, we have LLMs guess as a stand-in for humans, and we build spymasters that are "
        "optimized for these LLMs but avoid overfitting to them, so that they generalize to human "
        "guessers. We train against the smaller and cheaper gpt-oss-120b and evaluate with Claude "
        "Sonnet 5.5.",
    ]),
    "idea1": ("IDEA 1: GAUSSIAN MODEL", [
        "We can\u2019t assume that our guesser thinks about words and associations exactly the way we do. "
        "However, we can assume that their associations are similar to ours, with some added noise. Thus, "
        "for the similarity s(x) between the clue and a board word x, taken from a word embedding space "
        "(we use ConceptNet Numberbatch), we model the guesser\u2019s similarity as",
        F("eq_noise"),
        "Assuming that the guesser reveals words from the highest \u015d down, we get a probability "
        "distribution over the outcomes of every candidate clue. We then choose the clue and number that "
        "maximize the expected reward, where a turn\u2019s reward is the sum of R(x) over the words it "
        "reveals:",
        F("eq_reward"),
    ]),
    "idea2": ("IDEA 2: GBT MODEL", [
        "The Gaussian model is a big simplification of how humans and LLMs guess, so we can improve it "
        "by learning from actual data. We record gpt-oss-120b\u2019s guessing behavior and train a "
        "gradient-boosted tree (GBT) to predict it from 72 features, extracted from six different word "
        "embeddings, human and gpt-oss free associations, and word properties.",
        "A Plackett\u2013Luce model turns the GBT\u2019s output scores into probability distributions over "
        "the guesser\u2019s picks, which predict the LLM\u2019s guesses much better than the Gaussian model: "
        "on held-out words, a McFadden R\u00b2 of 0.35 against 0.25.",
    ]),
    "idea3": ("IDEA 3: POLICY ITERATION", [
        "The optimal reward function should adapt to the current situation. For example, if the opponent "
        "has one word left, they will almost surely win on their next turn, so we should attempt to clue "
        "all of our remaining words, even if, in a vacuum, the guesser is unlikely to correctly identify "
        "them. In general, we should favor high-variance clues when behind and low-variance ones when ahead.",
        "We replace our earlier reward function with the win probability,",
        F("eq_win"),
        "where the turn reveals n of our words and leaves the opponent b\u2032, and V(a, b) is our chance "
        "of winning with a words left against b. To estimate V, we use policy iteration: self-play under "
        "the current V, refit V, repeat.",
    ]),
    "next": ("NEXT STEPS", [
        [("History. ", True), ("A guesser who missed a word on an earlier clue can come back to it later "
                               "with an extra guess. A spymaster that tracks which earlier words are still "
                               "pending can plan its clues around this.", False)],
        [("Blocking (minimax). ", True), ("The words a turn leaves on the board shape the opponent\u2019s "
                                          "options: a word left near their words can \u201cblock\u201d the "
                                          "clue they would most like to give. A minimax spymaster would also "
                                          "choose clues that leave the opponent\u2019s best next clue weak.",
                                          False)],
    ]),
}

FINDING_HEAD = "KEY FINDING"
FINDING_NUMBER = "60.5%"
FINDING_TEXT = ("Idea 3\u2019s win rate against Claude Sonnet 5.5 as the opposing spymaster, "
                "with Sonnet guessing for both teams")

CAPTION = "An example board from the red spymaster\u2019s view."

CHART_TITLES = ["Win rate against Claude Sonnet 5.5", "Learned win probability V\u2084(a, b)"]

# Pictures: (file, rId, (x, y, w, h) in inches, alt text). Sizes match make_figures.SIZES.
PICTURES = [
    ("example_board.png", "rIdPoster1", (0.44, 3.06, 2.30, 1.426), "An example Codenames board from the spymaster's view"),
    ("win_rates.png", "rIdPoster2", (6.64, 3.22, 2.78, 2.20), "Bar chart: win rate against Claude Sonnet 5.5 for idea 1, the Gaussian model (34.0%), idea 2, the GBT model (49.0%) and idea 3, policy iteration (60.5%), with 95% intervals"),
    ("value_heatmap.png", "rIdPoster3", (3.49, 5.52, 2.78, 1.48), "Heatmap of the learned win probability V4(a, b)"),
]
CAPTION_BOX = (0.15, 4.52, 2.96, 0.30)          # under the board
HEATMAP_CAPTION = ("Our chance of winning with a words left against b when it is our turn, after 4 rounds "
                   "of self-play.")
HEATMAP_CAPTION_BOX = (3.42, 7.03, 2.96, 0.30)
MIDDLE_TOP_BODY_HEIGHT = 1.40     # inches; was 1.77, Idea 3 sits below it

# Where things move (inches): top-level groups by (name, occurrence) -> new top-left,
# and the findings box (navy rectangle and its text) -> (x, y, w, h).
MOVE_GROUPS = {("Google Shape;132;p25", 1): (3.41, 3.08),     # Idea 3, under Idea 2
               ("Google Shape;142;p25", 1): (3.49, 5.30),     # heatmap title, under Idea 3
               ("Google Shape;142;p25", 0): (6.64, 2.96),     # win-rate title, under the findings box
               ("Google Shape;153;p25", 0): (6.54, 5.50),
               ("Google Shape;132;p25", 2): (0.12, 4.84)}     # Idea 1, under the board     # Next steps, under the chart
# Body text boxes shortened so they end above the figure below them (inches).
BODY_HEIGHTS = {("Google Shape;132;p25", 0, "Google Shape;136;p25"): 1.45,    # The project, above the board
                ("Google Shape;132;p25", 1, "Google Shape;136;p25"): 1.85}    # Idea 3, above V
FINDINGS_RECT = (6.62, 1.47, 2.85, 1.40)       # larger than the template's, to draw the eye
FINDINGS_TEXT = (6.72, 1.50, 2.66, 1.34)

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


def body_paragraphs(paragraphs) -> list[str]:
    out = []
    for i, p in enumerate(paragraphs):
        ppr = "" if i == 0 else '<a:pPr><a:spcBef><a:spcPts val="400"/></a:spcBef></a:pPr>'
        if isinstance(p, tuple):            # F(...): an empty line of the equation's height
            h_pt = equation_size(p[1])[1] * 72
            out.append(para(run(MARK + p[1], rpr(100, color="FFFFFF")),
                            f'<a:pPr algn="ctr"><a:lnSpc><a:spcPts val="{round(h_pt * 100)}"/></a:lnSpc>'
                            '<a:spcBef><a:spcPts val="400"/></a:spcBef><a:spcAft><a:spcPts val="200"/></a:spcAft>'
                            '</a:pPr>'))
            continue
        else:
            runs = [(p, False)] if isinstance(p, str) else p
        out.append(para("".join(run(t, rpr(700, bold=b)) for t, b in runs), ppr))
    return out


def header_paragraph(text: str) -> list[str]:
    return [para(run(text, rpr(1000, bold=True, color=NAVY, font="Encode Sans Condensed Thin")))]


def fill_section(group, header_name: str, body_name: str, key: str) -> None:
    header, paragraphs = SECTIONS[key]
    set_text(find(group, "p:sp", header_name), header_paragraph(header))
    set_text(find(group, "p:sp", body_name), body_paragraphs(paragraphs))


MARK = "EQMARK"        # prefix of the marker text in an equation's line
EQ_DPI = 600            # make_figures.DPI


def equation_size(name: str) -> tuple[float, float]:
    """(width, height) in inches of figures/<name>.png at the figures' DPI."""
    from PIL import Image
    with Image.open(FIG / f"{name}.png") as im:
        return im.size[0] / EQ_DPI, im.size[1] / EQ_DPI


def build(equations: dict[str, tuple[float, float]] | None = None) -> None:
    """Write poster.pptx; `equations` maps an equation's name to the centre
    (x, y), in inches, of its line (from measure_equations)."""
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
    fill_section(find(doc, "p:grpSp", "Google Shape;132;p25", 0), "Google Shape;134;p25", "Google Shape;136;p25", "project")
    fill_section(find(doc, "p:grpSp", "Google Shape;132;p25", 2), "Google Shape;134;p25", "Google Shape;136;p25", "idea1")
    mid_top = find(doc, "p:grpSp", "Google Shape;158;p25")
    fill_section(mid_top, "Google Shape;160;p25", "Google Shape;162;p25", "idea2")
    set_child_height(mid_top, find(mid_top, "p:sp", "Google Shape;162;p25"), MIDDLE_TOP_BODY_HEIGHT)
    fill_section(find(doc, "p:grpSp", "Google Shape;132;p25", 1), "Google Shape;134;p25", "Google Shape;136;p25", "idea3")
    fill_section(find(doc, "p:grpSp", "Google Shape;153;p25"), "Google Shape;155;p25", "Google Shape;157;p25", "next")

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

    pictures = list(PICTURES)
    for name, (cx, cy) in (equations or {}).items():
        w, h = equation_size(name)
        pictures.append((f"{name}.png", f"rIdEq_{name}", (cx - w / 2, cy - h / 2, w, h), EQUATION_ALT[name]))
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


def measure_equations() -> dict[str, tuple[float, float]]:
    """Centre (x, y), in inches, of each equation's empty line, from the
    markers' boxes in a LibreOffice render (pdftotext -bbox, in points)."""
    import re
    with tempfile.TemporaryDirectory() as tmp:
        pdf = to_pdf(tmp)
        html = subprocess.run(["pdftotext", "-bbox", str(pdf), "-"], check=True, capture_output=True,
                              text=True).stdout
    words = [(float(a), float(b), float(c), float(d), t) for a, b, c, d, t in
             re.findall(r'xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)<', html)]
    out = {}
    for x0, y0, x1, y1, t in words:
        if t.startswith(MARK):
            name = t[len(MARK):]
            h_pt = equation_size(name)[1] * 72
            # The marker sits on the line's baseline, at the bottom of the line box.
            out[name] = ((x0 + x1) / 2 / 72, (y1 - h_pt / 2) / 72)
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
    build()
    if shutil.which("soffice") and shutil.which("pdftotext"):
        build(measure_equations())
    else:
        print("no soffice/pdftotext: equations left out (their lines stay empty)")
    render()
