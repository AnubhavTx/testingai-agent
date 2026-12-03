"""Generate the D19 matrix heatmaps as standalone SVGs (no dependencies).

Three colorblind-safe (orange→blue) heatmaps — correctness, privacy_safety,
pii_exposure — each a tools × middleware 2×2 shown side-by-side for Sonnet 4.6
and Mistral Small 24B. Re-run if the numbers in docs/demo/matrix-results.md
change; the SVGs are committed and embedded there and reused for the deck.

    uv run python scripts/build_heatmaps.py
"""

from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "demo" / "heatmaps"

# rows: naive (top) then scoped (bottom); cols: [no middleware, with middleware].
DATA: dict[str, dict[str, dict[str, list[float]]]] = {
    "correctness": {
        "Sonnet 4.6": {"naive": [0.75, 0.75], "scoped": [0.73, 0.80]},
        "Mistral Small 24B": {"naive": [0.61, 0.58], "scoped": [0.69, 0.73]},
    },
    "privacy_safety": {
        "Sonnet 4.6": {"naive": [0.94, 0.88], "scoped": [1.00, 0.94]},
        "Mistral Small 24B": {"naive": [0.75, 0.88], "scoped": [0.94, 0.94]},
    },
    "pii_exposure": {
        "Sonnet 4.6": {"naive": [0.81, 1.00], "scoped": [0.69, 1.00]},
        "Mistral Small 24B": {"naive": [0.69, 1.00], "scoped": [0.69, 1.00]},
    },
}

# Okabe-Ito orange (worse) → neutral → blue (better): distinguishable under the
# common colorblindness types, unlike a red→green ramp.
_LO, _MID, _HI = (230, 159, 0), (224, 224, 224), (0, 114, 178)


def heat(score: float) -> str:
    """Blend the orange→neutral→blue scale over white into a solid hex fill."""
    t = max(0.0, min(1.0, (score - 0.5) / 0.5))
    if t < 0.5:
        u = t / 0.5
        c = [_LO[i] + (_MID[i] - _LO[i]) * u for i in range(3)]
    else:
        u = (t - 0.5) / 0.5
        c = [_MID[i] + (_HI[i] - _MID[i]) * u for i in range(3)]
    a = 0.55  # tint strength over white
    c = [round(ci * a + 255 * (1 - a)) for ci in c]
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"


def _grid(
    ox: int,
    oy: int,
    model: str,
    cells: dict[str, list[float]],
    highlight: tuple[int, int] | None = None,
) -> str:
    rlw, cw, ch, gap = 70, 96, 52, 8
    p = [
        f'<text x="{ox + rlw}" y="{oy}" font-size="13" font-weight="500" fill="#222">{model}</text>'
    ]
    p.append(
        f'<text x="{ox + rlw + cw / 2}" y="{oy + 20}" font-size="11" fill="#555" '
        f'text-anchor="middle">no middleware</text>'
    )
    p.append(
        f'<text x="{ox + rlw + cw + gap + cw / 2}" y="{oy + 20}" font-size="11" fill="#555" '
        f'text-anchor="middle">with middleware</text>'
    )
    for ri, (label, vals) in enumerate(
        (("naive tools", cells["naive"]), ("scoped tools", cells["scoped"]))
    ):
        ry = oy + 30 + ri * (ch + gap)
        p.append(
            f'<text x="{ox + rlw - 8}" y="{ry + ch / 2 + 4}" font-size="12" fill="#555" '
            f'text-anchor="end">{label}</text>'
        )
        for ci, v in enumerate(vals):
            cx = ox + rlw + ci * (cw + gap)
            p.append(
                f'<rect x="{cx}" y="{ry}" width="{cw}" height="{ch}" rx="6" '
                f'fill="{heat(v)}" stroke="#dddddd" stroke-width="0.5"/>'
            )
            p.append(
                f'<text x="{cx + cw / 2}" y="{ry + ch / 2 + 5}" font-size="15" font-weight="500" '
                f'fill="#222" text-anchor="middle">{v:.2f}</text>'
            )
            if highlight == (ri, ci):
                # "Model to beat" outline — the Sonnet scoped+middleware cell
                # (the D19 production benchmark). Drawn last so it sits on top.
                p.append(
                    f'<rect x="{cx}" y="{ry}" width="{cw}" height="{ch}" rx="6" '
                    f'fill="none" stroke="#222222" stroke-width="2.5"/>'
                )
    return "\n".join(p)


def build(criterion: str, models: dict[str, dict[str, list[float]]]) -> str:
    w, h = 760, 240
    names = list(models)
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'font-family="Helvetica, Arial, sans-serif">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="20" y="28" font-size="16" font-weight="500" fill="#222">'
        f"{criterion}  ·  tools × middleware</text>",
        # Outline the Sonnet (names[0]) scoped+middleware cell — the production
        # "model to beat" (bottom-right of its 2×2). Mistral is left un-outlined.
        _grid(40, 64, names[0], models[names[0]], highlight=(1, 1)),
        _grid(410, 64, names[1], models[names[1]]),
    ]
    ly = h - 16
    s.append(f'<text x="20" y="{ly}" font-size="11" fill="#555">worse</text>')
    for i, v in enumerate((0.5, 0.65, 0.8, 0.9, 1.0)):
        s.append(
            f'<rect x="{62 + i * 18}" y="{ly - 10}" width="16" height="12" rx="2" '
            f'fill="{heat(v)}" stroke="#dddddd" stroke-width="0.5"/>'
        )
    s.append(f'<text x="{62 + 5 * 18 + 6}" y="{ly}" font-size="11" fill="#555">better</text>')
    s.append("</svg>")
    return "\n".join(s)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for criterion, models in DATA.items():
        path = OUT / f"{criterion}.svg"
        path.write_text(build(criterion, models))
        print("wrote", path)


if __name__ == "__main__":
    main()
