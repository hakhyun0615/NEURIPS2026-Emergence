"""Use the same embedded Nimbus Roman faces as the TeX manuscript."""

from copy import copy
from subprocess import check_output

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas as PDFCanvas

INK = "#1D2C38"
GRAY = "#525D66"
GRID = "#DBE0E4"
BLUE = "#185C8D"
ORANGE = "#C65718"


def tex_file(name):
    return check_output(["kpsewhich", name], text=True).strip()


def register(stem, alias, encoding="WinAnsiEncoding", substitute=None):
    face = pdfmetrics.EmbeddedType1Face(tex_file(stem + ".afm"), tex_file(stem + ".pfb"))
    pdfmetrics.registerTypeFace(face)
    font = pdfmetrics.Font(alias, face.name, encoding, substitutionFonts=substitute)
    pdfmetrics.registerFont(font)
    return font


# WinAnsi lacks the mathematical minus. Use an embedded Symbol face for it.
symbol = register("usyr", "PlotSymbol", "SymbolEncoding")
# Core Graphics needs explicit character-to-glyph mappings for this Type 1
# font. Keep Symbol's byte mapping but emit it as PDF Encoding Differences.
symbol.encoding = copy(symbol.encoding)
symbol.encoding.baseEncodingName = "WinAnsiEncoding"
REGULAR = register("utmr8a", "PlotRoman", substitute=[symbol]).fontName
BOLD = register("utmb8a", "PlotBold", substitute=[symbol]).fontName


def Canvas(filename, **kwargs):
    return PDFCanvas(filename, initialFontName=REGULAR, **kwargs)
