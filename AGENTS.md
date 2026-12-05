# AGENTS.md

Guide for coding agents working in this repository. Read `README.md` for the physics and the figures. This file says how to set up, run and change things.

## What this repository is

- `Scripts/Visualizar_hex_kdm.ipynb` is the only code. It reads the data and writes every figure.
- `datos_finales/` holds the versioned data: the pickles and `estado_inicial6525.csv` with the site coordinates.
- `Datos/` holds downloads from Kaggle. It is ignored by git and must stay out of commits.
- `figuras_finales/` holds the final figures, PNG and SVG. Do not create subfolders.

## Environment

Tested with Python 3.11 and these versions:

| Package | Version |
|---|---|
| numpy | 2.4.6 |
| pandas | 3.0.5 |
| matplotlib | 3.11.1 |
| scipy | 1.17.1 |
| seaborn | 0.13.2 |
| pillow | 12.3.0 |
| kagglehub | 1.0.2 |
| mayavi | 4.9.0 (with vtk 9.7.1 and PyQt5 5.15.11) |
| ipykernel / nbconvert | 7.3.0 / 7.17.1 |

Setup with conda, which is the simplest route for mayavi:

```bash
conda create -n nanodiscos python=3.11 -y
conda activate nanodiscos
conda install -c conda-forge numpy pandas matplotlib scipy seaborn pillow mayavi vtk pyqt ipykernel nbconvert -y
pip install kagglehub
python -m ipykernel install --user --name nanodiscos
```

- `mayavi` is used only by the 3D cells (`Mapa3D_conjunto`). On a machine without a display, run with `xvfb-run` or set `ETS_TOOLKIT=null`.
- The 3D cells write a temporary `Scripts/temp_mayavi.png`. It is ignored by git.

## Kaggle access

The notebook downloads from the dataset `sgarizado/datasets-unidos`, which is private. Give `kagglehub` the account credentials in one of these ways:

1. `~/.kaggle/kaggle.json` with `{"username": "...", "key": "..."}` and permissions `chmod 600`.
2. The environment variables `KAGGLE_USERNAME` and `KAGGLE_KEY`.
3. `kagglehub.login()` in an interactive session.

Never write credentials into the notebook, the repository or a commit.

## Running

```bash
cd Scripts
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=nanodiscos \
  --ExecutePreprocessor.timeout=-1 --output /tmp/ejecutado.ipynb Visualizar_hex_kdm.ipynb
```

- **Cell 0 (setup).** It builds the paths relative to the clone (`BASE`, `DATOS_FINALES`, `DATOS`, `FIGURAS`) and checks the files in `datos_finales/`. It downloads from Kaggle **only** the files in `ARCHIVOS_KAGGLE` that are missing from `Datos/`, one file at a time, from the dataset version set in `KAGGLE_VERSION` (3). When a new dataset version is published, update that number. Files already present are reused.
- **Last cell.** It needs `Datos/nanodisk_cooling_paths_hex0.npz`, with the keys `Kan1, Hex, kDM` (n,), `T` (201,) and `sz` (n, 201, 6525). If Kaggle returns 404 for that file, the dataset version that holds it is not published yet. That is a data problem, not a code problem.
- Execute into an output copy, as above, so the outputs do not bloat the versioned notebook. Commit the notebook only when its code changes.

## Conventions

- **Paths.** Always build them from `BASE`, `DATOS_FINALES`, `DATOS` and `FIGURAS` of cell 0. Never write absolute paths or `../figuras`.
- **Data.**
  - Never commit raw data or anything under `Datos/`. GitHub rejects files over 100 MB, and the dataset lives on Kaggle.
  - The site order of every `sz` vector is the row order of `datos_finales/estado_inicial6525.csv`: csv `x` is lattice axis 2, csv `y` is lattice axis 3, `z` is the layer.
  - To draw a disk, use `tripcolor` over the normalized `x, y` with `cmap=jet` and the range [-1, 1].
- **Figures.**
  - Labels and titles of figures for the paper are in English.
  - Keep the established style: serif font, STIX math, gray `#F4F4F8` axes background, dashed grid, `s_z (Magnetization)` colorbar.
- **Commits.**
  - Use Conventional Commits.
  - Do not add AI attribution lines.
  - Do not push without the owner's request.
