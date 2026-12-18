"""Group-specific operations. Invoke via run.py to select the right Python packages."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
OUT = ROOT / "reproduced"
OUT.mkdir(exist_ok=True)
SIDES = ("left", "right")
RERUN = "--rerun" in sys.argv
SELECTED = {int(x) for x in sys.argv[1:] if x != "--rerun"}


def rgb(file):
    with Image.open(file) as im:
        return np.asarray(im.convert("RGB"))


def exact(file):
    np.testing.assert_array_equal(rgb(OUT / file), rgb(FIG / file))
    print(file, "matches the reference pixel for pixel.")


def check23():
    from fig23 import calc, draw

    for num in sorted(SELECTED & {2, 3}):
        archive = f"figure-{num}-reconstructed.npz"
        curves = np.load(DATA / archive)["l3_error"]
        if RERUN:
            recomputed = calc(num)
            np.testing.assert_allclose(curves, recomputed, rtol=1e-9, atol=1e-10)
            curves = recomputed
            np.savez_compressed(OUT / archive, l3_error=curves)
        for side, tag in enumerate(SIDES):
            name = f"figure-{num}-{tag}.png"
            draw(num, curves, side).save(OUT / name)
            exact(name)


def check45():
    from expectile_figures import Experiment, save_outputs
    from panels45 import simulate, simulated_panels

    settings = json.loads((DATA / "expectile_metadata.json").read_bytes())
    archived = np.load(DATA / "expectile_l3_errors.npz")["l3_error"]
    if RERUN:
        ex = simulate()
        print(
            "Largest absolute difference in L3 error",
            np.max(abs(archived - ex.l3_error)),
        )
        np.testing.assert_allclose(archived, ex.l3_error, atol=1e-11, rtol=1e-12)
    else:
        ex = Experiment(
            settings["n_steps"],
            settings["runs"],
            settings["dimension"],
            settings["delta"],
            np.array(settings["betas"]),
            np.array(settings["omegas"]),
            settings["trial_seeds"][0] - 1,
            np.array(settings["truth"]),
            np.array(settings["initial"]),
            archived,
        )
    for attr in (
        "dimension",
        "runs",
        "delta",
        "n_steps",
        "omegas",
        "betas",
        "truth",
        "initial",
    ):
        np.testing.assert_allclose(getattr(ex, attr), settings[attr])
    assert settings["trial_seeds"] == list(range(ex.seed + 1, ex.seed + 1 + ex.runs))
    save_outputs(ex, OUT)
    for num in (4, 5):
        simulated_panels(num, ex, OUT)
        for side in SIDES:
            exact(f"figure-{num}-{side}.png")


def interior(im):
    ink = (im == 0).all(2)
    left, right = np.where(ink.sum(0) > 240)[0][[0, -1]]
    top, bottom = np.where(ink.sum(1) > 300)[0][[0, -1]]
    return im[top + 1 : bottom, left + 1 : right]


def check91012():
    import fig9_10
    import fig12

    for num in sorted(SELECTED & {9, 10, 12}):
        name = f"fig{num}.npz"
        with np.load(DATA / name) as saved:
            fields = dict(saved)
        values = fields["historical"]
        if RERUN:
            if num == 12:
                sums = fig12.recreate()
                new = sums / 101
                correct = sums / 100
                correct[:, 0] = np.mean((10.0 - 0.1 * np.arange(1, 11)) ** 2)
            else:
                new = fig9_10.recreate(num)
                d = fig9_10.SPECS[num][0]
                correct = new.copy()
                correct[:, 0] = np.mean((np.arange(1.0, d + 1) / d) ** 2)
            np.testing.assert_allclose(values, new, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(
                fields["per_coordinate_mse"], correct, rtol=1e-10, atol=1e-12
            )
            values = new
            fields.update(historical=new, per_coordinate_mse=correct)
            np.savez_compressed(OUT / name, **fields)
        for side, tag in enumerate(SIDES):
            file = f"figure-{num}-{tag}.png"
            new = (
                fig12.render(values, side)
                if num == 12
                else fig9_10.render(num, values, side)
            )
            Image.fromarray(new).save(OUT / file)
            a, b = interior(new), interior(rgb(FIG / file))
            assert a.shape == b.shape == (369, 495, 3)
            use = np.ones(a.shape[:2], bool)
            if num != 12:
                use[9:73, 305:489] = False
            elif side:
                use[229:368, 1:219] = False
            else:
                use[:133, 276:494] = False
            np.testing.assert_array_equal(a[use], b[use])
            print(file, "matches all", use.sum(), "tested pixels.")


if __name__ == "__main__":
    if SELECTED & {1, 7, 11}:
        from extra import run

        for number in sorted(SELECTED & {1, 7, 11}):
            run(number, ROOT, RERUN)
    if SELECTED & {2, 3}:
        check23()
    if SELECTED & {4, 5}:
        check45()
    if SELECTED & {6, 8}:
        from checks_r import check68

        check68(ROOT, RERUN)
    if SELECTED & {9, 10, 12}:
        check91012()
    if 13 in SELECTED:
        from checks_r import check13

        check13(ROOT, RERUN)
