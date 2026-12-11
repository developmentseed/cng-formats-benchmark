"""Execute the HAWK visual notebooks and save private copies with SVG outputs.

The tracked notebooks have no CNES data outputs. Executed copies go under
ignored data/visual-notebooks/ for local inspection only.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/visual-notebooks"


def render(name: str) -> Path:
    notebook = json.loads((ROOT / "notebooks" / name).read_text())
    namespace: dict = {}
    count = 0
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        count += 1
        outputs = []

        def capture(*objects, outputs=outputs):
            for obj in objects:
                svg = obj._repr_svg_() if hasattr(obj, "_repr_svg_") else None
                if svg is None:
                    raise TypeError(f"Expected an SVG figure, got {type(obj).__name__}")
                outputs.append(
                    {
                        "output_type": "display_data",
                        "data": {"image/svg+xml": svg},
                        "metadata": {},
                    }
                )

        source = "".join(cell["source"])
        if count > 1:
            namespace["display"] = capture
        exec(source, namespace)
        cell["execution_count"] = count
        cell["outputs"] = outputs
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / name
    target.write_text(json.dumps(notebook, indent=1) + "\n")
    print(
        f"{target}: {sum(len(c.get('outputs', [])) for c in notebook['cells'])} figures"
    )
    return target


if __name__ == "__main__":
    render("hawk-reach-visuals.ipynb")
    render("hawk-lake-visuals.ipynb")
