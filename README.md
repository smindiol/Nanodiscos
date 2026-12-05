# Nanodiscos quirales: estados magnéticos y evolución térmica

Simulación Monte Carlo de un nanodisco magnético quiral y figuras de sus texturas de espín. El estudio analiza cómo cambian los dominios, las franjas y las texturas al variar la interacción de Dzyaloshinskii–Moriya ($k_{DM}$), la anisotropía ($K_{an}$) y el campo externo ($H_{ex}$), y cómo se forman al enfriar de 20 a 0 K.

## Modelo

El disco es una red cúbica de 5 capas con radio $R_d = 20.3$ sitios. Tiene **6525 espines** clásicos unitarios (1305 por capa) y bordes libres. Sus coordenadas están en `datos_finales/estado_inicial6525.csv`.

El hamiltoniano tiene cuatro términos:

$$
E = -J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j
\;+\; K_{an}\sum_i\left(s_x^2s_y^2+s_x^2s_z^2+s_y^2s_z^2\right)
\;-\; k_{DM}\sum_{i}\left[\hat{\mathbf x}\cdot\left(\mathbf S_i\times\mathbf S_{i+\hat x}\right)+\hat{\mathbf y}\cdot\left(\mathbf S_i\times\mathbf S_{i+\hat y}\right)\right]
\;-\; H_{ex}\sum_i\left(s_x\cos\gamma+s_z\sin\gamma\right)
$$

- **Intercambio:** $J = 1$, con vecinos en x, y y z.
- **Anisotropía cúbica:** $K_{an}$.
- **DMI:** sobre los enlaces x e y del plano, con el vector $\mathbf D$ paralelo a cada enlace, e intensidad $k_{DM}$.
- **Zeeman:** $H_{ex}$, con $\gamma = 90^\circ$, es decir, campo a lo largo de z.

Con $K_{an} > 0$ la anisotropía cúbica tiene la misma energía mínima a lo largo de x, de y y de z. Por eso, a baja temperatura, un estado uniforme puede quedar magnetizado fuera del plano ($s_z = \pm 1$, rojo o azul) o en el plano ($s_z \approx 0$, verde).

**Simulación:**
- Metropolis de un solo espín sobre un tablero de ajedrez, en GPU con JAX.
- Propuesta uniforme sobre la esfera.
- Enfriamiento de 20.0 a 0.0 K en pasos de 0.1 K (201 temperaturas). Cada temperatura parte de la configuración final de la anterior, de modo que un **camino** es una sola configuración enfriada de principio a fin.

## Estructura

```text
Scripts/Visualizar_hex_kdm.ipynb   Cuaderno que genera todas las figuras
datos_finales/                     Bases de datos (pickle) y coordenadas del disco
figuras_finales/                   Figuras finales (PNG y SVG)
Datos/                             Descargas de Kaggle (excluida de git)
```

## Datos

### `datos_finales/` (en el repositorio)

| Archivo | Contenido |
|---|---|
| `estado_inicial6525.csv` | Coordenadas `x, y, z` de los 6525 sitios, en el mismo orden que los vectores `sz` |
| `bd_nanodiscos_2d.pkl` | Estados de baja temperatura (`origen` = `kan_2d`, `hex_2d`) con `Kan1, Hex, kDM, T, id_camino, sz` |
| `bd_nanodiscos_3d.pkl` | Estados seleccionados con las tres componentes `sx, sy, sz`, para las vistas 3D |
| `bd_curvas_energia_temperatura.pkl` | Curvas contra T por configuración: energía, magnetización, calor específico y susceptibilidad (`T, Ene, MAg, Cv, Sus`) |

### Kaggle: `sgarizado/datasets-unidos`

La última celda del cuaderno lo descarga a `Datos/` con `kagglehub`. Hace falta tener credenciales de Kaggle configuradas.

`nanodisk_cooling_paths_hex0.npz` guarda caminos de enfriamiento completos con $H_{ex} = 0$, uno por configuración:

| Clave | Forma | Contenido |
|---|---|---|
| `Kan1` | (67,) | anisotropía de cada configuración |
| `Hex` | (67,) | campo (0 en todas) |
| `kDM` | (67,) | DMI de cada configuración |
| `T` | (201,) | temperaturas, de 20.0 a 0.0 K |
| `sz` | (67, 201, 6525) | $s_z$ de cada sitio a cada temperatura (orden de `estado_inicial6525.csv`) |

Cubre $K_{an} \in \{0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.45\}$ × $k_{DM} \in \{0, 0.1, 0.33, 0.45, 0.6, 0.8, 1\}$. Para $K_{an} = 0$ y $0.4$ agrega además $k_{DM} = 0.05$ y $0.2$. Cada configuración se simuló con 18 000 a 25 000 barridos Monte Carlo por temperatura.

## Figuras (`figuras_finales/`)

| Figura | Qué muestra |
|---|---|
| `curvas_MAG_ENR_KAN` | Curvas termodinámicas contra T para varios $k_{DM}$, una curva por $K_{an}$ |
| `curvas_MAG_ENR_HEX` | Las mismas curvas, con una curva por $H_{ex}$ |
| `kan1_vs_kdmE` | Mapa de estados de baja temperatura: $K_{an}$ (filas) contra $k_{DM}$ (columnas) |
| `hex_vs_kdmE` | Mapa de estados de baja temperatura: $H_{ex}$ (filas) contra $k_{DM}$ (columnas) |
| `Mapa3D_conjunto` | Vistas 3D de estados seleccionados (las tres componentes del espín) |
| `T_vs_kDM_thermal_evolution_Kan_<K>` | Evolución térmica de un camino por columna: T = 20, 18, …, 0 (filas) contra $k_{DM}$ (columnas), para cada $K_{an}$, con $H_{ex} = 0$ |
| `T_vs_kDM_thermal_evolution_Kan_0.00_and_0.40` | Las dos evoluciones anteriores lado a lado, $K_{an} = 0$ y $K_{an} = 0.4$ |

Cada disco muestra $s_z$ con la escala `jet` (−1 azul, +1 rojo).

## Cómo reproducir las figuras

```bash
git clone https://github.com/smindiol/Nanodiscos.git
cd Nanodiscos
pip install numpy pandas matplotlib scipy seaborn kagglehub
jupyter notebook Scripts/Visualizar_hex_kdm.ipynb
```

- **Evolución térmica** (última celda): no necesita ajustes. Usa rutas relativas al repositorio, descarga el dataset de Kaggle y escribe las figuras en `figuras_finales/`.
- **Celdas anteriores:** usan rutas absolutas de la máquina original (`/home/perelman/Documentos/Nanodiscos/...`). Para correrlas en otro equipo, reemplazá ese prefijo por la ruta del repositorio clonado.
- **Vistas 3D:** la celda de `Mapa3D_conjunto` necesita además `mayavi`.
