"""Run with python code/checks_r.py [--rerun] or via the repository launcher."""

import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image


def _rscript():
    executable = shutil.which(os.environ.get("RSCRIPT") or "Rscript")
    if not executable:
        raise FileNotFoundError(
            "Install R and put Rscript on PATH or set RSCRIPT to the executable."
        )
    return executable


def _frame(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))[79:334, 79:659]


def _validate_image(path, size):
    with Image.open(path) as im:
        if im.size != size:
            raise ValueError(f"Unexpected dimensions for {path.name}: {im.size}")
        im.verify()


def check68(root, rerun):
    """Render the shared experiment. Preserve the original Figure 6 Windows check."""
    out = root / "reproduced"
    out.mkdir(exist_ok=True)
    r = _rscript()
    data = root / "data"
    if rerun:
        subprocess.run(
            [r, "--vanilla", root / "code" / "fig68.R", "0.505", out], check=True
        )
        np.testing.assert_allclose(
            np.fromfile(out / "fig68.bin", dtype="<f8"),
            np.fromfile(data / "fig68.bin", dtype="<f8"),
            rtol=1e-10, atol=1e-12,
        )
        print("All 16 simulated paths agree with the stored values.")
        data = out
    # The renderer checks exact agreement between the RDS and binary arrays.
    subprocess.run(
        [r, "--vanilla", root / "code" / "render68.R", data, out], check=True
    )
    for index in range(1, 5):
        name = f"figure-6-{index}.png"
        _validate_image(out / name, (700, 432))
        ref = root / "figures" / name
        if os.name == "nt" and ref.is_file():
            np.testing.assert_array_equal(_frame(out / name), _frame(ref))
        _validate_image(out / f"figure-8-{index}.png", (2040, 1260))

    paths = np.fromfile(data / "fig68.bin", dtype="<f8").reshape(16, 12500)[8:]
    with (out / "fig8_endpoints.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["panel", "initial_rate", "schedule", "epoch_exponent",
                         "updates", "final_squared_distance"])
        for i, step in enumerate((0.001, 0.0005, 0.0001, 0.00005)):
            for h, (name, beta) in enumerate((("fixed", 0), ("decreasing", 0.505))):
                writer.writerow(["abcd"[i], step, name, beta, 12500, paths[2*i+h, -1]])
    print("Figures 6 and 8 rendered. Exported eight Figure 8 endpoints.")


def check13(root, rerun):
    """Check independent means, export uncertainty estimates and redraw Figure 13."""
    from check13 import figure13
    from draw13 import draw

    out = root / "reproduced"
    out.mkdir(exist_ok=True)
    src = root / "data" / "fig13.npz"
    if rerun:
        from fig13 import simulate

        path = out / "fig13.npz"
        simulate(path, _rscript())
        with np.load(src) as saved, np.load(path) as new:
            if set(saved.files) != set(new.files):
                raise ValueError("Mismatched Figure 13 fields.")
            for key in saved.files:
                np.testing.assert_allclose(new[key], saved[key], rtol=1e-10, atol=1e-12)
        print("All 42 Figure 13 series and 4,200 trial endpoints agree with the reference.")
        src = path
    figure13(src, out / "fig13_endpoints.csv")
    draw(src, out)
    _validate_image(out / "figure-13.png", (3900, 2310))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="Regenerate the seeded simulations.")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent.parent
    check68(base, args.rerun)
    check13(base, args.rerun)
