"""Build the study figure from the portable summary using only the standard library."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def draw():
    with (ROOT/"results/results.csv").open() as f:
        data = {r["condition"]: float(r["early_pct"]) for r in csv.DictReader(f)
                if r["study"]=="V15b" and r["model"]=="M"}
    values = [data[f"d{i}"] for i in range(5)]
    def y(v):
        return 267-7.4*(v-49)
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 353" role="img" aria-labelledby="title desc">',
                '<title id="title">Early accuracy and input selection</title>',
                '<desc id="desc">Early accuracy increases with the number of relevant inputs retained. Three correct inputs are needed on average to exceed the unfiltered model.</desc>',
                '<rect width="850" height="353" rx="10" fill="#f2f5fb"/>',
                '<g font-family="Inter,Arial,sans-serif" fill="#1a2b44">',
                '<text x="36" y="40" font-size="20" font-weight="bold">Accuracy on a new task</text>',
                '<text x="814" y="40" text-anchor="end" font-size="13">Lucy RT · V15b · model M</text>']
    for v in (50,55,60,65,70,75):
        elements.extend([f'<path stroke="#d9dfeb" d="M80 {y(v):.2f}H809"/>',
                         f'<text x="67" y="{y(v)+5:.2f}" font-size="13" text-anchor="end">{v}%</text>'])
    ref = data["native"]
    elements += [f'<path d="M80 {y(ref):.2f}H809" stroke="#536073" stroke-dasharray="5 5"/>',
                 f'<text x="91" y="{y(ref)-10:.2f}" font-size="13">All 12 inputs · {ref:.2f}%</text>']
    points = " ".join(f"{106+i*169},{y(v):.2f}" for i,v in enumerate(values))
    elements.append(f'<polyline fill="none" stroke="#214fb4" stroke-width="3.5" points="{points}"/>')
    for i,v in enumerate(values):
        x = 106+i*169
        elements.extend([f'<circle cx="{x}" cy="{y(v):.2f}" r="6" fill="#214fb4" stroke="#fff" stroke-width="2"/>',
                         f'<text x="{x}" y="{y(v)+(27 if i==2 else -14):.2f}" font-size="14" text-anchor="middle" fill="#214fb4" font-weight="bold">{v:.2f}%</text>',
                         f'<text x="{x}" y="292" text-anchor="middle" font-size="15">{i}</text>'])
    elements.extend(['<text x="440" y="330" text-anchor="middle" font-size="15">Relevant inputs among the four kept</text>', '</g></svg>'])
    return "\n".join(elements)+"\n"


if __name__=="__main__":
    (ROOT/"docs/input-selection.svg").write_text(draw(),encoding="utf-8")
