"""Reproduce the revision's vector layout from the analytical Matplotlib PDFs.

This combines the original panel, larger type, SHAP arrow, tick, color and
S11b layout passes. Coordinates are PDF points, with the origin at top left.
Only PyMuPDF and the Python standard library are required in this process.
"""
import argparse
from pathlib import Path
import re

import pymupdf as pdf

INK = (.08, .105, .14)
GREY = (.37, .40, .44)
RED = (.68, .11, .21)
BLUE = (.02, .32, .6)
BLACK = (0, 0, 0)
DISTRIBUTIONS = ("03ab", "S02ab", "S05ab", "S09ab")
SHAP = ("04ab", "S03ab", "S06ab")
FEATURE_NAMES = {
    "Mean corpuscular hemoglobin concentration": "MCHC",
    "Mean corpuscular hemoglobin": "MCH",
    "International normalized ratio (INR)": "INR",
    "Mchc": "MCHC",
    "Hemo time rel noaf": "Hemo time rel NOAF",
    "Time to new-onset atrial fibrillation": "Time to new-onset AF",
    "Blood oxygen partial pressure": "Blood pO₂",
    "Blood carbon dioxide partial pressure": "Blood pCO₂",
    "End-tidal carbon dioxide": "End-tidal CO₂",
    "Alanine aminotransferase": "ALT",
    "Aspartate aminotransferase": "AST",
    "Systolic blood pressure": "Systolic BP",
    "Diastolic blood pressure": "Diastolic BP",
    "Partial thromboplastin time": "PTT",
    "Fraction of inspired oxygen": "Inspired oxygen (FiO₂)",
}


def axes(drawings):
    """Find consecutive left/bottom spines without relying on fixed object IDs."""
    rects = [drawing["rect"] for drawing in drawings]
    return [i for i, (left, bottom) in enumerate(zip(rects, rects[1:]))
            if left.width < .01 and left.height > 45
            and bottom.width > 45 and bottom.height < .01
            and abs(left.x0 - bottom.x0) < .01 and abs(left.y1 - bottom.y1) < .01]


class Layout:
    def __init__(self, token, source, output, fonts):
        self.token, self.source, self.output, self.fonts = token, source, output, fonts
        self.page = source[0]
        self.drawings = self.page.get_drawings()
        self.axes = axes(self.drawings)
        expected = 0 if token == "S08" else 2 if token.endswith("ab") or token == "S10" else 1
        if len(self.axes) != expected:
            raise ValueError(f"{token}: expected {expected} axes, found {len(self.axes)}")
        self.spans = []
        for block in self.page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    text = span["text"].strip()
                    if text:
                        x, y, x1, y1 = span["bbox"]
                        self.spans.append((text, (x + x1) / 2, (y + y1) / 2))
        # Preserve vector marks but replace the Matplotlib headings and labels.
        for ref in self.page.get_contents():
            stream = re.sub(rb"\bBT\b.*?\bET\b", b"", source.xref_stream(ref), flags=re.S)
            source.update_stream(ref, stream)

    def start(self, w, h):
        self.canvas = self.output.new_page(width=w, height=h)
        self.canvas.insert_font(fontname="Reg", fontbuffer=self.fonts[0].buffer)

    def text(self, x, y, label, size=10, bold=False, color=INK, align=.5,
             vertical=False, limit=0):
        if bold:
            self.canvas.insert_font(fontname="Bld", fontbuffer=self.fonts[1].buffer)
        if "₂" in label:
            left, right = label.split("₂")
            dx = self.fonts[0].text_length(right, fontsize=size)
            self.text(x - dx - 4, y, left, size, align=1)
            self.text(x - dx, y + 2, "2", size * .73, align=1)
            if right:
                self.text(x, y, right, size, align=1)
            return
        font = self.fonts[bold]
        if not all(font.has_glyph(ord(ch)) for ch in label):
            raise ValueError(f"Missing font glyph in {label}")
        length = font.text_length(label, fontsize=size)
        if limit and length > limit:
            size *= limit / length
            length = limit
        pos = ((x + .34 * size, y + length * align) if vertical
               else (x - align * length, y + .34 * size))
        style = {}
        if self.token == "04ab" and label in ("Less benefit", "More benefit"):
            style = dict(render_mode=2, border_width=.018, fill=color)
        self.canvas.insert_text(pos, label, fontsize=size, fontname="Bld" if bold else "Reg",
                                color=color, rotate=90 if vertical else 0, **style)

    def line(self, x, y, u, v, color=INK, width=.8, dashes=None):
        self.canvas.draw_line((x, y), (u, v), color=color, width=width, dashes=dashes)

    def head(self, j):
        self.text(self.left, 9, "ab"[j], 13, True, align=0)
        size = 12.5 if self.token in DISTRIBUTIONS + SHAP else 11.7
        self.text((self.left + self.right) / 2, 9, ("MIMIC-IV", "AUMCdb")[j], size, True)

    def arrows(self, zero, y, shap=False):
        thin = self.token == "04ab"
        for sign, end, color, label in (
                (-1, self.left, RED, "Less benefit" if shap else "No benefit"),
                (1, self.right, BLUE, "More benefit" if shap else "Benefit")):
            if shap:
                color = BLACK
            start = zero + sign * 2.7
            self.text((start + end) / 2 + sign * (1.9 if shap else 0), y - 9, label,
                      10.3 if shap else 11.6, not thin, color, limit=abs(end - start) + 1)
            self.line(start, y, end - 4 * sign, y, color, .93 if thin else 1.4)
            tail = end - sign * (4.4 if thin else 5)
            dy = 1.95 if thin else 2.4
            self.canvas.draw_polyline([(end, y), (tail, y - dy), (tail, y + dy)], color=None, fill=color)

    def scale(self, index, left, top, right, bottom):
        self.left, self.top, self.right, self.bottom = left, top, right, bottom
        self.target = pdf.Rect(left, top, right, bottom)
        # Explicit coordinates also work when the spines have zero width/height.
        spine = self.drawings[index]["rect"]
        self.clip = pdf.Rect(spine.x0, spine.y0, self.drawings[index + 1]["rect"].x1, spine.y1)

    def x(self, value):
        return self.left + (value - self.clip.x0) * self.target.width / self.clip.width

    def y(self, value):
        return self.top + (value - self.clip.y0) * self.target.height / self.clip.height

    def data(self):
        self.canvas.show_pdf_page(self.target, self.source, 0, clip=self.clip, keep_proportion=False)

    def ticks(self, size=10, ys=None, features=False, skip=1):
        left, top, right, bottom = self.target
        r = self.clip
        self.line(left, top, left, bottom)
        self.line(left, bottom, right, bottom)
        for label, x, y in self.spans:
            if (r.y1 + 3 < y < r.y1 + 14 and r.x0 - .1 <= x <= r.x1 + .1
                    and re.fullmatch(r"[−0-9.Q%]+|Concordant|Discordant", label)):
                self.line(self.x(x), bottom, self.x(x), bottom + 3.4)
                self.text(self.x(x), bottom + 10, label, size)
        if features:
            return
        if ys is None:
            ys = [(s, y) for s, x, y in self.spans if r.x0 - 30 < x < r.x0
                  and r.y0 - .3 <= y <= r.y1 + .4 and re.fullmatch(r"[−0-9.%]+", s)]
        if not ys:
            raise ValueError(f"{self.token}: missing y axis labels")
        for label, y in ys[::skip]:
            yy = self.y(y - (.27 if self.token.startswith("S13") else .065))
            self.line(left - 3.4, yy, left, yy)
            self.text(left - 5.3, yy, f"{float(label):.2f}" if self.token == "03ab" else label,
                      size, align=1)
        return ys

    def bars(self, start, count, no_edge=False):
        for drawing in self.drawings[start:start + count]:
            x, y, right, bottom = drawing["rect"]
            if bottom - y < .001:
                continue
            self.canvas.draw_rect((self.x(x), self.y(y), self.x(right), self.y(bottom)),
                                  color=None if no_edge else INK, width=.48,
                                  fill=drawing["fill"], fill_opacity=drawing["fill_opacity"])

    def zero(self, index):
        zero = self.x(self.drawings[index]["rect"].x0)
        self.line(zero, self.top, zero, self.bottom, GREY, .8, "[2 1.8] 0")
        return zero

    def distributions(self):
        survival = self.token == "S09ab"
        self.start(462, 225)
        ys = None
        for j, i in enumerate(self.axes):
            self.scale(i, 44 + 221 * j, 45, 229 + 221 * j, 186)
            self.head(j)
            n = 62 if survival else 80
            self.bars(i - 1 - n, n)
            self.arrows(self.zero(i - 1), 37)
            ys = self.ticks(11, ys, skip=2 if self.token == "03ab" else 1)
            if not j:
                self.text(8, 115, "Density", 12, vertical=True)
            xlabel = "Predicted RMST benefit (h)" if survival else "Predicted ITE (percentage points)"
            self.text((self.left + self.right) / 2, 214, xlabel, 11.65)

    def propensity(self):
        self.start(464, 200)
        mins = [s.split(" = ")[1] for s, x, y in self.spans if s.startswith("min e(")]
        for j, i in enumerate(self.axes):
            self.scale(i, 41 + 230 * j, 22, 227 + 230 * j, 164)
            self.head(j)
            self.bars(i - 82, 80, True)
            self.ticks()
            self.text(self.left - 33, 93, "Number of stays", 10.6, vertical=True)
            self.text((self.left + self.right) / 2, 191, "Predicted propensity score", 10.6)
            for k, color in enumerate([(1, 0, 0), (0, 0, 1)]):
                x0 = self.x(self.drawings[i - 2 + k]["rect"].x0)
                self.line(x0, self.top, x0, self.bottom, color, .9, "[2 1.6] 0")
                x, y = self.left + 64, 42 + k * 41
                self.canvas.draw_rect((x, y - 3.5, x + 12, y + 3.5), color=None,
                                      fill=color, fill_opacity=.55)
                self.text(x + 17, y, ["Treated (T = 1)", "Untreated (T = 0)"][k], 10.2, align=0)
                self.line(x, y + 14, x + 12, y + 14, color, .9, "[2 1.6] 0")
                self.text(x + 17, y + 14, "Minimum " + mins[2 * j + k], 9.7, align=0)

    def validation(self):
        self.start(210, 167)
        self.scale(self.axes[0], 40, 8, 204, 128)
        self.data()
        self.ticks(10.3)
        if self.token.endswith("a"):
            label = {"05a": "Hemodynamic control", "S04a": "Rhythm control",
                     "S07a": "Rate control", "S11a": "Stability restored"}[self.token]
            self.text(8, 68, label + " (%)", 10.3, vertical=True, limit=134)
            self.line(42, 155, 59, 155, GREY, .9, "[2 1.6] 0")
            self.text(64, 155, "Current practice (full cohort)", 9.9, align=0)
        else:
            label = "RMST difference (h)" if self.token == "S11b" else "AIPW effect (percentage points)"
            self.text(8, 68, label, 10.5, vertical=True, limit=133)
            self.text(120, 155, "Quartile of predicted benefit", 10.4)

    def refutation(self):
        self.start(162, 149)
        self.scale(self.axes[0], 40, 22, 152, 112)
        self.bars(2, 80)
        self.zero(82)
        self.ticks(9.4, skip=1 if self.token == "S12c" else 2)
        self.text(6.6, 67, "Density", 10, vertical=True)
        self.text(94, 139, "Predicted ITE (pp)", 10)
        for j, x in enumerate((16, 86)):
            self.canvas.draw_rect((x, 6, x + 10, 13), fill=self.drawings[2 + 40 * j]["fill"],
                                  fill_opacity=.5, color=INK, width=.6)
            self.text(x + 14, 9.5, ("Observed", "Refutation")[j], 9.5, align=0)

    def calibration(self):
        self.start(212, 156)
        self.scale(self.axes[0], 44, 7, 197, 118)
        self.data()
        self.ticks()
        self.text(8, 62, "Observed proportion", 10.6, vertical=True)
        self.text(119, 146, "Mean predicted probability", 10.6)

    def image(self, rect, index=0):
        image = self.source.extract_image(self.page.get_images()[index][0])["image"]
        self.canvas.insert_image(rect, stream=image, keep_proportion=False)

    def heatmap(self):
        self.start(258, 184)
        for i, rect in enumerate([(56, 9, 212, 165), (221, 9, 230, 165)]):
            self.image(rect, i)
            self.canvas.draw_rect(rect, color=GREY, width=.6)
        for i, (label, _, _) in enumerate(self.spans[:3]):
            x, y = 82 + i * 52, 35 + i * 52
            self.text(x, 175, label, 10.1)
            self.text(50, y, label, 10.1, align=1)
            self.line(x, 165, x, 168)
            self.line(53, y, 56, y)
            for j in range(3):
                value = self.spans[6 + i * 3 + j][0]
                self.text(82 + j * 52, y, value, 13, True, (1, 1, 1) if value == "1" else INK)
        for i, label in enumerate(["1.0", "0.5", "0", "−0.5", "−1.0"]):
            y = 9 + i * 39
            self.line(230, y, 233, y)
            self.text(235, y, label, 9.8, align=0)

    def feature_labels(self):
        labels = []
        for label, x, y in sorted(self.spans, key=lambda a: a[2]):
            if self.clip.x0 - 115 < x < self.clip.x0 and self.clip.y0 < y < self.clip.y1:
                if labels and y - labels[-1][1] < 9:
                    labels[-1] = (labels[-1][0] + " " + label, (labels[-1][1] + y) / 2)
                else:
                    labels.append((label, y))
        if len(labels) != 20:
            raise ValueError(f"{self.token}: expected 20 feature labels, found {len(labels)}")
        return labels

    def features(self):
        importance = self.token == "S10"
        width, height = (474, 306) if importance else (490, 400)
        self.start(width, height)
        for j, i in enumerate(self.axes):
            if importance:
                self.scale(i, 147 + j * 169, 21, 294 + j * 169, 269)
            else:
                self.scale(i, 109 + j * 246, 43, 237 + j * 246, 342)
            self.head(j)
            self.data()
            self.ticks(9.4 if importance else 10.3, features=True)
            if not importance:
                self.arrows(self.x(self.drawings[i - 1]["rect"].x0), 35, True)
            if not importance or not j:
                labels = self.feature_labels()
            for label, y in labels:
                yy = self.y(y - .065)
                self.line(self.left - 2.8, yy, self.left, yy, width=.65)
                if not importance or not j:
                    self.text(self.left - 5, yy, FEATURE_NAMES.get(label, label),
                              10 if importance else 10.55, align=1, limit=139 if importance else 101)
            if importance:
                self.text((self.left + self.right) / 2, 296, "Prediction sensitivity (h)", 10.7)
        if not importance:
            self.text(245, 369, "SHAP contribution to predicted benefit (percentage points)", 11.55)
            self.text(31, 387, "Feature value", 11.3, True, align=0)
            self.text(131, 387, "Low", 11.1)
            self.image((147, 383, 299, 391))
            self.text(315, 387, "High", 11.1)
            self.canvas.draw_circle((361, 387), 3.7, color=None, fill=(.63,) * 3)
            self.text(370, 387, "Missing", 11.1, align=0)

    def draw(self):
        if self.token == "S01ab":
            self.propensity()
        elif self.token in DISTRIBUTIONS:
            self.distributions()
        elif self.token in SHAP or self.token == "S10":
            self.features()
        elif self.token == "S08":
            self.heatmap()
        elif self.token.startswith("S12"):
            self.refutation()
        elif self.token.startswith("S13"):
            self.calibration()
        else:
            self.validation()


def render(source, dest, regular, bold):
    fonts = [pdf.Font(fontfile=path) for path in (regular, bold)]
    for path in sorted(source.glob("Figure_*.pdf")):
        token = path.name.split("_")[1]
        with pdf.open(path) as document, pdf.open() as output:
            Layout(token, document, output, fonts).draw()
            output.subset_fonts()
            output.save(dest / path.name, garbage=4, deflate=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("regular")
    parser.add_argument("bold")
    render(**vars(parser.parse_args()))
