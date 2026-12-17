"""Reproduce the final H07 comparison and the proposed standalone section."""

import argparse
import base64
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
from scipy.stats import fisher_exact

from ajustar_mezcla_h07 import fit_h07

ROOT = Path(__file__).resolve().parents[1]
RECORD = "https://zenodo.org/records/25098904/files/04_study_records.zip"
RECORD_SHA256 = "27c7d1c5a62b6d1ba6d22085d5bfaff7454538ca6c4795f2f14c94db2021bbfd"
DATABASE_SHA256 = "a74490fbb14278900b5cc279609d69a37325c4122f79e261decf3da193921795"
POINT = "A_H0.10_D0.45_K0.05"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def get_record(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as work:
            temporary = Path(work) / path.name
            with urllib.request.urlopen(RECORD, timeout=60) as source, temporary.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            if digest(temporary) != RECORD_SHA256:
                raise ValueError("Downloaded Zenodo record does not match the reference SHA-256")
            temporary.replace(path)
    if digest(path) != RECORD_SHA256:
        raise ValueError("Local Zenodo record does not match the reference SHA-256")
    return path


def read_inputs(atlas, record, results):
    classification = json.loads(atlas.read_text(encoding="utf-8"))
    if classification["database_sha256"] != DATABASE_SHA256:
        raise ValueError("The atlas was not calculated from the audited pilot database")
    state = next(s for s in classification["states"] if s["condition"]["id"] == "H07")
    with zipfile.ZipFile(record) as archive:
        table = archive.read("study_records/analysis/o3/m0_branches.csv").decode()
        row = next(row for row in csv.DictReader(io.StringIO(table)) if row["point"] == POINT)
        reference = archive.read("study_records/analysis/figures/m0_branches.png")
    total = int(row["n"])
    high = round(total * float(row["frac_high"]))
    if (high, total - high, row["bimodal"]) != (23, 77, "True"):
        raise ValueError("Main-campaign branch counts differ from the reviewed section")
    if tuple(float(row[key]) for key in ("mean_high", "mean_low", "Q_high", "Q_low")) != (
        0.6758, 0.6366, -1.987, -3.037,
    ):
        raise ValueError("Main-campaign branch descriptors differ from the reviewed section")
    metrics = json.loads(results.read_text(encoding="utf-8"))
    if metrics["frequency_test"]["table"] != [[8, 42], [19, 31]]:
        raise ValueError("The H08–H12 contrast differs from the reviewed section")
    groups = state["groups"]
    observed = [(g["morphology"]["negative_cores"], g["count"], g["ambiguous"]) for g in groups]
    if observed != [(2, 40, 0), (3, 7, 0), (1, 3, 0)]:
        raise ValueError("The H07 family counts differ from the reviewed section")
    return state, classification["mask"], high, total, reference


def wilson(success, total):
    z = 1.959963984540054
    p = success / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return center - radius, center + radius


def section_statistics(state, high, total):
    mixture = fit_h07(state)
    if mixture["selected_components"]["icl"] != 2 or sorted(
        row["count"] for row in mixture["contingency"]
    ) != [3, 7, 40]:
        raise ValueError("The H07 mixture does not match the reviewed section")
    contingency = {row["morphology_group"]: row["mixture_component"]
                   for row in mixture["contingency"]}
    if contingency[2] != contingency[3] or contingency[1] == contingency[2]:
        raise ValueError("The H07 mixture does not reproduce the reported family merge")
    low_early, high_early = wilson(8, 50)
    low_late, high_late = wilson(19, 50)
    first, second = 8 / 50, 19 / 50
    contrast = second - first
    return {
        "h07_mixture": mixture,
        "h07_main_high_branch_wilson_95": wilson(high, total),
        "h07_pilot_wilson_95": [wilson(group["count"], len(state["replicas"]))
                                for group in state["groups"]],
        "h08_h12_three_core": {
            "early": [8, 50],
            "late": [19, 50],
            "difference": contrast,
            "newcombe_95": [contrast - math.hypot(second - low_late, high_early - first),
                             contrast + math.hypot(high_late - second, first - low_early)],
            "fisher_two_sided": float(fisher_exact([[19, 31], [8, 42]]).pvalue),
        },
    }


def draw_comparison(state, mask, high, total, paths):
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none",
                         "font.size": 9, "font.family": "DejaVu Sans",
                         "svg.hashsalt": "nanodiscos-H07"})
    fig = plt.figure(figsize=(6.28, 2.08))
    grid = fig.add_gridspec(1, 4, left=.12, right=.99, bottom=.29, top=.86,
                           wspace=.24, width_ratios=(1.65, 1, 1, 1))
    ax = fig.add_subplot(grid[0])
    counts = (high, total - high)
    ax.barh([1, 0], counts, color="#536c83", height=.38)
    ax.set(xlim=(0, total), ylim=(-.64, 1.66), yticks=[1, 0],
           yticklabels=["High", "Low"], xticks=[0, total//2, total],
           xlabel=f"Replicas out of {total}")
    for y, count in zip((1, 0), counts, strict=True):
        ax.text(count + 3, y, str(count), va="center", fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=2)
    mask = np.asarray(mask)
    replicas = {replica["replica"]: replica for replica in state["replicas"]}
    for i, group in enumerate(state["groups"], start=1):
        panel = fig.add_subplot(grid[0, i])
        medoid = replicas[group["medoid"]]
        pixels = np.frombuffer(base64.b64decode(medoid["texture"]), dtype=np.uint8)
        sz = np.ma.masked_where(~mask, pixels.reshape(mask.shape).astype(float) / 127.5 - 1)
        panel.imshow(sz, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
        n = group["morphology"]["negative_cores"]
        panel.text(.5, -.05, f"{n} {'core' if n == 1 else 'cores'}", ha="center",
                   va="top", transform=panel.transAxes, fontsize=9)
        panel.text(.5, -.27, f"{group['count']}/{len(replicas)}", ha="center", va="top",
                   transform=panel.transAxes, fontsize=9, weight="bold")
        panel.set_axis_off()
    cax = fig.add_axes([.56, .09, .33, .032])
    bar = fig.colorbar(ScalarMappable(norm=Normalize(-1, 1), cmap="RdBu_r"),
                       cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
    bar.ax.tick_params(labelsize=8, length=2, pad=1)
    bar.outline.set_linewidth(.5)
    fig.text(.515, .104, "Sz", ha="right", va="center", fontsize=9)
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(.025)
    bbox.y1 -= .078
    for path in paths:
        metadata = {"Date": None} if path.suffix == ".svg" else None
        fig.savefig(path, transparent=True, bbox_inches=bbox, dpi=180, metadata=metadata)
        if path.suffix == ".svg":
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def compile_section(figure, output):
    executable = shutil.which("pdflatex")
    if executable is None:
        return False
    with tempfile.TemporaryDirectory() as work:
        working = Path(work)
        shutil.copyfile(figure, working / "populations.pdf")
        shutil.copyfile(Path(__file__).with_name("seccion_poblaciones.tex"), working / "seccion.tex")
        command = [executable, "-halt-on-error", "-interaction=nonstopmode", "seccion.tex"]
        for _ in range(2):
            run = subprocess.run(command, cwd=working, stdout=subprocess.PIPE, text=True)
            if run.returncode:
                raise RuntimeError(run.stdout[-3000:])
        shutil.copyfile(working / "seccion.pdf", output)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "resultados_piloto_45")
    parser.add_argument("--figures", type=Path, default=ROOT / "figuras_finales")
    parser.add_argument("--record", type=Path,
                        default=ROOT / "Datos/estados_finales_45/zenodo_25098904_study_records.zip")
    args = parser.parse_args()
    record = get_record(args.record)
    state, mask, high, total, reference = read_inputs(
        args.output / "clasificacion/clasificacion.json", record,
        args.output / "diversidad/resultados.json",
    )
    statistics = section_statistics(state, high, total)
    (args.output / "estadisticas_seccion.json").write_text(
        json.dumps(statistics, indent=2) + "\n", encoding="utf-8"
    )
    args.figures.mkdir(parents=True, exist_ok=True)
    figure = args.output / "figura_comparacion_H07.pdf"
    svg = args.figures / "poblaciones_finales_H07.svg"
    png = args.figures / "poblaciones_finales_H07.png"
    draw_comparison(state, mask, high, total, [figure, svg, png])
    shutil.copyfile(png, args.output / "figura_comparacion_H07.png")
    (args.output / "figura_ramas_manuscrito.png").write_bytes(reference)
    print(f"H07: main campaign {high}/{total-high}; pilot 40/7/3. Figure: {svg.name}")
    if compile_section(figure, args.output / "seccion_poblaciones_finales_revision.pdf"):
        print("Section PDF: seccion_poblaciones_finales_revision.pdf")
    else:
        print("Install pdflatex to compile the section PDF; figures have been generated.")


if __name__ == "__main__":
    main()
