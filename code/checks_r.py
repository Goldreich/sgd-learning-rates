"""Regenerate and check the references for Figures 6, 8 and 13."""

import os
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


def check68(root, rerun):
    """Validate the numerical files, render all eight panels and check Windows pixels."""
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
            rtol=1e-10,
            atol=1e-12,
        )
        print("All 16 simulated paths agree with the stored values.")
        data = out

    # The renderer checks that the RDS matrix and binary file agree exactly.
    subprocess.run(
        [r, "--vanilla", root / "code" / "render68.R", data, out], check=True
    )
    for number in (6, 8):
        for index in range(1, 5):
            name = f"figure-{number}-{index}.png"
            if os.name == "nt":
                np.testing.assert_array_equal(
                    _frame(out / name), _frame(root / "figures" / name)
                )
                print(name, "matches the plot area.")
            else:
                with Image.open(out / name) as image:
                    image.verify()
    if os.name != "nt":
        print(
            "Figures 6 and 8 rendered. The pixel comparison requires "
            "the Windows graphics device. Numerical checks remain active."
        )


def check13(root, rerun):
    """Compare the historical curves with the original composite and replot them."""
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
            for key in ("historical", "independent"):
                np.testing.assert_allclose(new[key], saved[key], rtol=1e-10, atol=1e-12)
        print("All 42 historical series and four independent means agree.")
        src = path
    figure13(src, root / "figures" / "figure-13.png", out / "fig13_distances.csv")
    draw(src, out)
