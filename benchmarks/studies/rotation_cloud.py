"""Draw a fixed horizontal cut against the seed-42 cloud before and after rotation."""
import argparse
from pathlib import Path

from rotations import fixtures, rotate


def diagram():
    _, train, _, test, shifted = next(t for t in fixtures(42) if t[0] == "cloud")
    _, turned, rotation = rotate(train, test, 42)
    threshold = .14
    if not ((test[:, 1] > threshold) == (turned @ rotation[1] > threshold)).all():
        raise ValueError("transporting the example cut changed a prediction")
    # Equal units in both views. Dashed line stays horizontal, even when
    # the points turn. One subpath per held-out point, with no jitter.
    panels = []
    for cx, label, points in [(208, "Original", test), (608, "Turned 45°", turned)]:
        height = 201 - 52*threshold
        above = points[:, 1] > threshold
        hits, false = sum(above & shifted), sum(above & ~shifted)

        def marks(mask, shape):
            return " ".join(f"M{cx+52*x:.2f},{201-52*y:.2f}{shape}" for x, y in points[mask])

        panels.append(f"""    <text x="{cx}" y="47" font-weight="bold">{label}</text>
    <rect x="{cx-184}" y="64" width="368" height="274" rx="8" fill="#162633"/>
    <path d="{marks(~shifted, 'h.01')}" stroke="#85d7ee" stroke-width="3" stroke-linecap="round"/>
    <path d="{marks(shifted, 'm-2,0 2,-2 2,2 -2,2z')}" fill="#ffac62"/>
    <path d="M{cx-178},{height:.2f}h356" stroke="#fff" stroke-width="1.6" stroke-dasharray="6 4"/>
    <text x="{cx}" y="372">{hits} hits · {false} false alarms</text>""")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 816 442" role="img" aria-labelledby="title desc">
  <title id="title">What does the same horizontal cut catch after a rotation?</title>
  <desc id="desc">Both panels show the same 720 normal points and 80 shifted points.
  The dashed line separates the two groups before the turn but cuts through both afterwards.</desc>
  <rect width="816" height="442" rx="14" fill="#0c1822"/>
  <g font-family="system-ui, sans-serif" font-size="22" text-anchor="middle" fill="#f1f5f9">
{chr(10).join(panels)}
    <g font-size="18">
      <text x="182" y="416" fill="#85d7ee">● 720 normal</text>
      <text x="390" y="416" fill="#ffac62">◆ 80 shifted</text>
      <text x="630" y="416">– – Flag above y = 0.14</text>
    </g>
  </g>
</svg>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write a new SVG instead of checking the archive")
    args = parser.parse_args()
    svg = diagram()
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            out.write(svg)
    elif Path("docs/research/rotation-cloud.svg").read_text() != svg:
        raise SystemExit("cloud diagram is out of date")
    else:
        print("Matched both views of 800 test points")
