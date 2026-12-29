"""Render the paired results from comparison.csv. Requires Pillow."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
METHODS = {"Bayes": "Bayesian rule", "VoI": "One-step VoI", "DDQN": "DDQN", "CEDI": "CEDI"}
COLORS = {
    "success": ("#167E77", "Arrival"),
    "invalid": ("#CE4738", "Invalid compensation"),
    "pre_guard": ("#E9AB37", "Safety stop before compensation"),
    "post_guard": ("#7957A7", "Safety stop after compensation"),
    "stall": ("#314D6C", "Stall"),
    "abort": ("#D86094", "Policy abort"),
}


def font(size, bold=False):
    for face in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            pass
    raise RuntimeError("Install Arial or DejaVu Sans to render this plot.")


def main():
    data = defaultdict(dict)
    with (HERE / "comparison.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            data[float(r["width_cm"]), r["method"]][r["case_id"]] = r
    widths = sorted({k[0] for k in data})
    keys = sorted(data[widths[0], "CEDI"])
    if len(keys) != 480 or any(set(d) != set(keys) for d in data.values()):
        raise ValueError("Expected 480 matched scenarios in each row")
    canvas = Image.new("RGB", (2200, 958), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)
    ink, muted = "#142F43", "#465E71"
    def title(x, y, s, size=31, bold=False, align="lm", color=ink):
        draw.text((x, y), s, fill=color, font=font(size, bold), anchor=align)

    title(39, 54, "Mission outcomes in Gazebo", 50, True)
    title(2160, 55, "480 matched scenarios per row", 32, align="rm", color=muted)
    title(40, 136, "Deck", 29, True)
    title(210, 136, "Policy", 29, True)
    title(476, 136, "LF", 30, True)
    title(926, 136, "LM", 30, True)
    title(1376, 136, "LR", 30, True)
    title(2029, 136, "Success", 29, True, "rm")
    title(2160, 136, "Return", 29, True, "rm")
    for g, width in enumerate(widths):
        y0 = 174 + 216*g
        draw.line((40, y0-10, 2160, y0-10), "#AEC1CA", width=2)
        title(40, y0+97, f"{width:.2f} cm", 28, True)
        for row, (code, name) in enumerate(METHODS.items()):
            panel = data[width, code]
            y = y0 + 49*row
            bold = code == "CEDI"
            title(210, y+24, name, 31, bold)
            for i, key in enumerate(keys):
                x = 476 + (11*i)//4 + 10*(i//160)
                draw.rectangle((x, y+4, x+((11*(i+1))//4 - (11*i)//4)-1, y+43), fill=COLORS[panel[key]["label"]][0])
            hits = sum(int(t["success"]) for t in panel.values())
            value = mean(float(t["score"]) for t in panel.values())
            title(2029, y+24, f"{100*hits/480:.1f}%", 29, bold, "rm")
            title(2160, y+24, f"{value:.2f}", 29, bold, "rm")
    draw.line((40, 814, 2160, 814), "#AEC1CA", width=2)
    for i, (color, label) in enumerate(COLORS.values()):
        x = (40, 770, 1490)[i % 3]
        y = 861 + 54 * (i//3)
        draw.rectangle((x, y-14, x+28, y+14), color)
        title(x+46, y, label, 30)
    canvas.save(HERE / "outcomes.png", optimize=True)


if __name__ == "__main__":
    main()
