"""Fill the CPSC 490 poster template (poster/poster_template.pptx) and write
poster/poster.pptx. Run poster/make_figures.py first.

The template is one 10 x 7.5 in slide of grouped shapes. Shapes are found by
their name and the order in which they appear, since the template reuses
names (three "Google Shape;132;p25" section groups, two chart groups). The
text keeps the template's fonts and sizes: headers Encode Sans Condensed
10 pt bold in navy, body Open Sans 7 pt, the findings box white on navy.
The placeholder photo and the two sample-chart pictures are removed and the
figures are placed as pictures in their own positions. The layout is moved
from the template's so each figure sits by its text: left, the game, the
example board, LLMs as guessers; middle, the guesser model, playing to win,
V; right, a two-row findings box, the win-rate chart, results.

Content is from the thesis (Codenames Spymaster Agents for Human Guessers).

    python poster/build_poster.py
"""

from __future__ import annotations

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

SECTIONS = {
    # key: (header, [paragraphs]); a paragraph is a str or a list of (text, bold) runs
    "game": ("THE GAME", [
        "Two teams share a 5\u00d75 board of 25 words. Each spymaster knows which words are their "
        "team's and gives a one-word clue with a number, such as OCEAN 3. Their guessers reveal words "
        "one at a time, until they reveal a word that is not theirs or run out of guesses. Revealing "
        "the assassin loses at once.",
        "Unlike chess or poker, Codenames cannot be solved by search: the spymaster cannot know "
        "exactly how its guessers read a clue.",
    ]),
    "llm": ("LLMS AS STAND-IN GUESSERS", [
        "Earlier agents pair a spymaster with a guesser built on the same word embeddings, so the "
        "spymaster overfits to its partner and can confuse a human. A word2vec spymaster may clue SLUG "
        "with duke, which a word2vec guesser gets right but a human most likely would not.",
        "We let an LLM guess instead and optimize only the spymaster. We train against gpt-oss-120b "
        "and evaluate with Claude Sonnet 5.5, so the spymaster is never tuned to the guesser it is "
        "tested with.",
    ]),
    "model": ("MODELLING THE GUESSER", [
        "To pick a clue, the spymaster must predict which words the guesser will reveal. Our first "
        "model ranks words by ConceptNet Numberbatch similarity plus Gaussian noise.",
        "Our second is a gradient-boosted tree (GBT) over 72 features: six embeddings, human and "
        "gpt-oss free associations, and word properties. It is trained on gpt-oss's rankings, and its "
        "scores become pick probabilities through a Plackett\u2013Luce model with a temperature for "
        "each pick.",
    ]),
    "win": ("PLAYING TO WIN", [
        "A fixed reward for each revealed word does not maximize wins. Instead we score a clue c with "
        "number k by its win probability under the GBT,",
        [("W(c, k) = \u03a3 P(outcome) \u00b7 (1 \u2212 V(b\u2032, a \u2212 n)),", True)],
        "where the turn reveals n of our words and leaves the opponent b\u2032, and V(a, b) is the "
        "chance of winning with a words left against b. V depends on how both sides play, so we "
        "estimate it by policy iteration: self-play under the current V, refit V by logistic "
        "regression, repeat.",
    ]),
    "results": ("RESULTS", [
        "Each step raises the win rate against Sonnet as the opposing spymaster, with Sonnet guessing "
        "for both teams (100 boards, each played twice).",
        "The GBT spymaster wins by caution, revealing the assassin in only 2.5% of games. Playing for "
        "wins makes it bolder (mean number 1.96 \u2192 2.46, assassin 8.0%), and it wins more.",
        "Next: games with human guessers.",
    ]),
}

FINDINGS = ("KEY FINDINGS", [
    ("60.5%", "win rate against Claude Sonnet 5.5 as the opposing spymaster"),
    ("+11.5 points", "from playing to win instead of for words (49.0% \u2192 60.5%, same boards)"),
])

CAPTION = ("An example board from the spymaster's view: red moves first, tan words are neutral and black "
           "is the assassin. OCEAN 3 aims at WHALE, WAVE and SHIP, but blue BEACH is close too.")

CHART_TITLES = ["Win rate against Claude Sonnet 5.5", "Learned win probability V\u2084(a, b)"]

# Pictures: (file, rId, (x, y, w, h) in inches, alt text). Sizes match make_figures.SIZES.
PICTURES = [
    ("example_board.png", "rIdPoster1", (0.34, 3.10, 2.50, 1.55), "An example Codenames board from the spymaster's view"),
    ("win_rates.png", "rIdPoster2", (6.64, 2.88, 2.78, 2.20), "Bar chart: win rate against Claude Sonnet 5.5 for the Gaussian spymaster (34.0%), the GBT spymaster (49.0%) and the GBT with policy iteration (60.5%), with 95% intervals"),
    ("value_heatmap.png", "rIdPoster3", (3.49, 5.17, 2.78, 1.48), "Heatmap of the learned win probability V4(a, b)"),
]
CAPTION_BOX = (0.15, 4.70, 2.96, 0.55)          # under the board
HEATMAP_CAPTION = ("The chance that the team to move wins with a words left against b, after 4 rounds of "
                   "self-play. W uses it to value the board a turn leaves.")
HEATMAP_CAPTION_BOX = (3.42, 6.68, 2.96, 0.40)
MIDDLE_TOP_BODY_HEIGHT = 1.40     # inches; was 1.77, Playing to Win sits below it

# Where things move (inches): top-level groups by (name, occurrence) -> new top-left,
# and the findings box (navy rectangle and its text) -> (x, y, w, h).
MOVE_GROUPS = {("Google Shape;132;p25", 1): (3.41, 3.20),     # Playing to Win, under Modelling
               ("Google Shape;142;p25", 1): (3.49, 4.95),     # heatmap title, under Playing to Win
               ("Google Shape;142;p25", 0): (6.64, 2.62),     # win-rate title, under the findings box
               ("Google Shape;153;p25", 0): (6.54, 5.30)}     # Results, under the larger chart
# Body text boxes shortened so they end above the figure below them (inches).
BODY_HEIGHTS = {("Google Shape;132;p25", 0, "Google Shape;136;p25"): 1.30,    # The Game, above the board
                ("Google Shape;132;p25", 1, "Google Shape;136;p25"): 1.38}    # Playing to Win, above V
FINDINGS_RECT = (6.62, 1.47, 2.85, 0.98)
FINDINGS_TEXT = (6.72, 1.54, 2.66, 0.88)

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
        runs = [(p, False)] if isinstance(p, str) else p
        if not isinstance(p, str):
            ppr = '<a:pPr algn="ctr"><a:spcBef><a:spcPts val="400"/></a:spcBef></a:pPr>'
        out.append(para("".join(run(t, rpr(700, bold=b)) for t, b in runs), ppr))
    return out


def header_paragraph(text: str) -> list[str]:
    return [para(run(text, rpr(1000, bold=True, color=NAVY, font="Encode Sans Condensed Thin")))]


def fill_section(group, header_name: str, body_name: str, key: str) -> None:
    header, paragraphs = SECTIONS[key]
    set_text(find(group, "p:sp", header_name), header_paragraph(header))
    set_text(find(group, "p:sp", body_name), body_paragraphs(paragraphs))


def build() -> None:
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
    fill_section(find(doc, "p:grpSp", "Google Shape;132;p25", 0), "Google Shape;134;p25", "Google Shape;136;p25", "game")
    fill_section(find(doc, "p:grpSp", "Google Shape;132;p25", 2), "Google Shape;134;p25", "Google Shape;136;p25", "llm")
    mid_top = find(doc, "p:grpSp", "Google Shape;158;p25")
    fill_section(mid_top, "Google Shape;160;p25", "Google Shape;162;p25", "model")
    set_child_height(mid_top, find(mid_top, "p:sp", "Google Shape;162;p25"), MIDDLE_TOP_BODY_HEIGHT)
    fill_section(find(doc, "p:grpSp", "Google Shape;132;p25", 1), "Google Shape;134;p25", "Google Shape;136;p25", "win")
    fill_section(find(doc, "p:grpSp", "Google Shape;153;p25"), "Google Shape;155;p25", "Google Shape;157;p25", "results")

    # The findings box.
    head, rows = FINDINGS
    white = dict(color="FFFFFF", font="Calibri")
    spc = '<a:pPr><a:spcBef><a:spcPts val="300"/></a:spcBef></a:pPr>'
    set_text(find(doc, "p:sp", "Google Shape;151;p25"),
             [para(run(head, rpr(1000, bold=True, scheme="lt1", font="Encode Sans Condensed Thin")))]
             + [para(run("> ", rpr(700, bold=True, scheme="lt1", font="Calibri"))
                     + run(num, rpr(700, bold=True, **white)) + run(" " + label, rpr(700, **white)), spc)
                for num, label in rows])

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

    rel_root = rels.documentElement
    for k, (fname, rid, (x, y, w, h), alt) in enumerate(PICTURES):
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
        for fname, *_ in PICTURES:
            zout.write(FIG / fname, f"ppt/media/poster_{fname}")
    print("wrote", OUT)


if __name__ == "__main__":
    build()
