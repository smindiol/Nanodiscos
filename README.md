# Magnetic nanodisks: spin textures and thermal evolution

Monte Carlo simulation of a magnetic nanodisk and figures of its spin textures. The study looks at how domains, stripes and textures change with the Dzyaloshinskii–Moriya interaction ($k_{DM}$), the anisotropy ($K_{an}$) and the external field ($H_{ex}$), and how they form while cooling from 20 to 0 K.

## Model

The disk is a cubic lattice of 5 layers with radius $R_d = 20.3$ sites. It holds **6525 classical unit spins** (1305 per layer) with free edges. The site coordinates are in `datos_finales/estado_inicial6525.csv`.

The Hamiltonian has four terms:

$$
E = -J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j
\;+\; K_{an}\sum_i\left(s_x^2s_y^2+s_x^2s_z^2+s_y^2s_z^2\right)
\;-\; k_{DM}\sum_{i}\left[\hat{\mathbf x}\cdot\left(\mathbf S_i\times\mathbf S_{i+\hat x}\right)+\hat{\mathbf y}\cdot\left(\mathbf S_i\times\mathbf S_{i+\hat y}\right)\right]
\;-\; H_{ex}\sum_i\left(s_x\cos\gamma+s_z\sin\gamma\right)
$$

- **Exchange:** $J = 1$, with neighbors along x, y and z.
- **Cubic anisotropy:** $K_{an}$.
- **DMI:** on the in-plane x and y bonds, with $\mathbf D$ parallel to each bond, of strength $k_{DM}$.
- **Zeeman:** $H_{ex}$, with $\gamma = 90^\circ$, i.e. the field points along z.

With $K_{an} > 0$ the cubic anisotropy has the same minimum energy along x, y and z. That is why a uniform low-temperature state can end up magnetized out of plane ($s_z = \pm 1$, red or blue) or in plane ($s_z \approx 0$, green).

**Simulation:**
- Single-spin Metropolis on a checkerboard decomposition, run on GPU with JAX.
- Uniform proposals on the sphere.
- Cooling from 20.0 to 0.0 K in steps of 0.1 K (201 temperatures). Each temperature starts from the final configuration of the previous one, so a **path** is one configuration cooled from start to finish.

## Layout

```text
Scripts/Visualizar_hex_kdm.ipynb   Notebook that produces every figure
datos_finales/                     Versioned data (pickles) and disk coordinates
figuras_finales/                   Final figures (PNG and SVG)
Datos/                             Kaggle downloads (ignored by git)
```

## Data

### `datos_finales/` (in the repository)

| File | Content |
|---|---|
| `estado_inicial6525.csv` | `x, y, z` coordinates of the 6525 sites, in the same order as every `sz` vector |
| `bd_nanodiscos_2d.pkl` | Low-temperature states (`origen` = `kan_2d`, `hex_2d`) with `Kan1, Hex, kDM, T, id_camino, sz` |
| `bd_nanodiscos_3d.pkl` | Selected states with all three components `sx, sy, sz`, for the 3D views |
| `bd_curvas_energia_temperatura.pkl` | Curves against T per configuration: energy, magnetization, specific heat and susceptibility (`T, Ene, MAg, Cv, Sus`) |

### Kaggle: `sgarizado/datasets-unidos`

The notebook's first cell downloads into `Datos/` only the files that are missing there, from version 3 of the dataset (`KAGGLE_VERSION` in that cell). This requires Kaggle credentials; see `AGENTS.md`.

`nanodisk_cooling_paths_hex0.npz` holds whole cooling paths at $H_{ex} = 0$, one per configuration:

| Key | Shape | Content |
|---|---|---|
| `Kan1` | (67,) | anisotropy of each configuration |
| `Hex` | (67,) | field (0 everywhere) |
| `kDM` | (67,) | DMI of each configuration |
| `T` | (201,) | temperatures, from 20.0 to 0.0 K |
| `sz` | (67, 201, 6525) | $s_z$ of each site at each temperature (order of `estado_inicial6525.csv`) |

It covers $K_{an} \in \{0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.45\}$ × $k_{DM} \in \{0, 0.1, 0.33, 0.45, 0.6, 0.8, 1\}$, plus $k_{DM} = 0.05$ and $0.2$ for $K_{an} = 0$ and $0.4$. Each configuration ran 18 000 to 25 000 Monte Carlo sweeps per temperature.

## Figures (`figuras_finales/`)

| Figure | What it shows |
|---|---|
| `curvas_MAG_ENR_KAN` | Thermodynamic curves against T for several $k_{DM}$, one curve per $K_{an}$ |
| `curvas_MAG_ENR_HEX` | The same curves, one curve per $H_{ex}$ |
| `kan1_vs_kdmE` | Map of low-temperature states: $K_{an}$ (rows) against $k_{DM}$ (columns) |
| `hex_vs_kdmE` | Map of low-temperature states: $H_{ex}$ (rows) against $k_{DM}$ (columns) |
| `Mapa3D_conjunto` | 3D views of selected states (all three spin components) |
| `T_vs_kDM_thermal_evolution_Kan_<K>` | Thermal evolution of one path per column: T = 20, 18, …, 0 (rows) against $k_{DM}$ (columns), for each $K_{an}$, at $H_{ex} = 0$ |
| `T_vs_kDM_thermal_evolution_Kan_0.00_and_0.40` | The two evolutions above side by side, $K_{an} = 0$ and $K_{an} = 0.4$ |

Each disk shows $s_z$ on the `jet` colormap (−1 blue, +1 red).

## Reproducing the figures

```bash
git clone https://github.com/smindiol/Nanodiscos.git
cd Nanodiscos
# set up the environment and Kaggle credentials as described in AGENTS.md
jupyter notebook Scripts/Visualizar_hex_kdm.ipynb   # run all cells
```

Every path in the notebook is relative to the repository, and every figure is written to `figuras_finales/`.

## Reproducing the final texture comparison

[Estados_finales_45.ipynb](Scripts/Estados_finales_45.ipynb) reproduces the exploratory pilot with 45 conditions and 50 independent cooling runs per condition. It downloads the specific SQLite file from `sgarizado/datasets-unidos`, version 4, if a verified local copy is absent. Access to that dataset is required for the download. The notebook checks the database hash, regenerates the atlas, and verifies assignments and group counts against the audited pilot.

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 --output /tmp/Estados_finales_45_ejecutado.ipynb Scripts/Estados_finales_45.ipynb
```

The atlas is written to `resultados_piloto_45/clasificacion/informe.html`. The final cell runs `Scripts/generar_seccion_poblaciones.py`, which checks the [main campaign's archived branch statistics](https://doi.org/10.5281/zenodo.25098904), reproduces the H07 Gaussian mixture and the occupancy intervals, and writes `resultados_piloto_45/estadisticas_seccion.json`. The comparison figure is saved as SVG and PNG in `figuras_finales/`. The original branch figure is recovered from the Zenodo deposit as a reference.

With `pdflatex` available, the same script compiles `Scripts/seccion_poblaciones.tex` to `resultados_piloto_45/seccion_poblaciones_finales_revision.pdf`. The comparison uses the pilot with 5,425 spins and 30,000 sweeps per temperature and the separate manuscript campaign with 6,525 spins and 3,380 sweeps per temperature. The figure reports both ensembles independently.
