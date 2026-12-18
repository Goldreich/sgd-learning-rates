"""Reproduce selected paper figures using versioned environments managed by uv."""

import argparse
import os
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# The different renderers reflect the environments used for each experiment.
ENVIRONMENTS = (
    ((1, 2, 3, 7, 11), ("2.5.4", "3.10.3", "0.68.1", "1.18.1")),
    ((4, 5), ("2.5.4", "3.11.2", "0.68.1", "1.18.1")),
    ((9, 10, 12), ("1.26.4", "3.8.0", "0.61.2", "1.17.1")),
    ((6, 8, 13), ("2.5.4", "3.10.3", "0.68.1", "1.18.1")),
)


def r_binary():
    if os.getenv("RSCRIPT"):
        return shutil.which(os.environ["RSCRIPT"])
    binary = shutil.which("Rscript")
    if binary or os.name != "nt":
        return binary
    # On Windows the standard R installer may leave Rscript off PATH.
    folder = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "R"
    preferred = folder / "R-4.5.1/bin/Rscript.exe"
    if preferred.is_file():
        return str(preferred)
    return next(
        (
            str(path)
            for path in sorted(folder.glob("R-*/bin/Rscript.exe"), reverse=True)
        ),
        None,
    )


def check_files():
    manifest = ROOT / "SHA256SUMS.txt"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, file = line.split("  ", 1)
        if sha256((ROOT / file).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Changed reference file: {file}")
    print(f"Checked {len(lines)} data and figure files.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures",
        nargs="+",
        type=int,
        choices=range(1, 14),
        metavar="N",
        help="Figure numbers from 1 to 13. The default is all figures.",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Regenerate the simulations and compare the numerical arrays.",
    )
    parser.add_argument(
        "--integrity",
        action="store_true",
        help="Only verify checksums of the data and reference images.",
    )
    options = parser.parse_args()
    check_files()
    if options.integrity:
        return
    if not shutil.which("uv"):
        parser.error("The figure runner requires uv on PATH.")
    figures = set(options.figures or range(1, 14))
    for pair in ({4, 5}, {6, 8}):
        if pair & figures:
            figures.update(pair)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MPLBACKEND="Agg",
        PYTHONUTF8="1",
        UV_LINK_MODE="copy",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if figures & {6, 8, 11} or (13 in figures and options.rerun):
        binary = r_binary()
        if not binary:
            parser.error(
                "Install R and add Rscript to PATH or set RSCRIPT to its full path."
            )
        env["RSCRIPT"] = binary
    for group, versions in ENVIRONMENTS:
        selection = sorted(set(group) & figures)
        if not selection:
            continue
        print("Reproducing figures", *selection, flush=True)
        cmd = ["uv", "run", "--no-project", "--python", "3.12"]
        for pkg, version in zip(
            ("numpy", "matplotlib", "numba", "scipy", "pillow"), (*versions, "13.0.0")
        ):
            cmd += ["--with", f"{pkg}=={version}"]
        cmd += [
            "python",
            "-u",
            str(ROOT / "code" / "run_group.py"),
            *map(str, selection),
        ]
        if options.rerun:
            cmd.append("--rerun")
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    print("All selected checks passed. Outputs are in reproduced/.")


if __name__ == "__main__":
    main()
