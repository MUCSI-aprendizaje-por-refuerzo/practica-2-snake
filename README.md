# Snake con REINFORCE

Aprendizaje por refuerzo (520292) · Actividad 2, Implementación evaluable.
Se mejora un agente REINFORCE en `DeustoSnake-v0` y se documenta el proceso en `docs/DIARIO.md`.
Entrega: lunes 14 de diciembre, 23:59.

Todos los comandos se lanzan desde la raíz del repositorio. Se escriben con `python`:
con uv se antepone `uv run` (`uv run python scripts/...`) y con Python normal se activa antes el entorno virtual.

## Entorno

Python 3.12. Probado con torch 2.14, gymnasium 1.3 y stable-baselines3 2.9.

### Con uv

```bash
uv venv --python 3.12
uv pip install torch gymnasium numpy matplotlib stable-baselines3 opencv-python imageio

uv run python scripts/lab_3_3_reinforce.py --check
```

`uv run` usa el `.venv` de la carpeta, así que no hace falta activarlo.

### Con Python normal

```bash
python3 -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install torch gymnasium numpy matplotlib stable-baselines3 opencv-python imageio

python scripts/lab_3_3_reinforce.py --check
```

El entorno se activa una vez por terminal; después, `python` basta.

`opencv-python` solo hace falta para `--watch` con ventana e `imageio` para `--gif`.

## Archivos

| Archivo | Para qué |
|---|---|
| `scripts/lab_3_3_reinforce.py` | REINFORCE (TODO 1 a 5), autocomprobaciones, entrenamiento y `--watch` |
| `scripts/snake_design.py` | Observación (TODO 6) y recompensa (TODO 7) |
| `scripts/lab_3_3_referencia_sb3.py` | A2C y PPO de referencia con el mismo diseño y presupuesto |
| `scripts/diario.py` | Tabla del diario: manzanas, intervalo y causas de fin |
| `scripts/plot_results.py` | Curvas de aprendizaje |
| `scripts/snake_env.py` | Entorno `DeustoSnake-v0` (no se edita) |
| `docs/DIARIO.md` | Diario de iteraciones |

## Requisito

```bash
# TODO 1 a 5: autocomprobaciones
python scripts/lab_3_3_reinforce.py --check

# Aprende en CartPole
python scripts/lab_3_3_reinforce.py --env CartPole-v1 --seeds 0 --steps 50000 --tag cartpole
```

## Una iteración

Antes de lanzar, escribir en `docs/DIARIO.md` la hipótesis, el cambio y la predicción.
Todas las iteraciones usan `--obs custom --reward custom`.

```bash
# 1. Explorar barato: 2 semillas, 100 000 pasos
python scripts/lab_3_3_reinforce.py --obs custom --reward custom --seeds 0,1 --steps 100000 --tag it01_nombre

# 2. Tabla del diario (pegar en docs/DIARIO.md)
python scripts/diario.py logs/lab_3_3

# 3. Ver jugar al agente (mismos --obs y --reward que el entrenamiento)
python scripts/lab_3_3_reinforce.py --obs custom --reward custom --watch logs/lab_3_3/it01_nombre/seed_0/policy.pt
```

Después, un commit por iteración.

La primera iteración, `it00_baseline`, ya está lanzada con los TODO 6 y 7 sin cambios:

```bash
python scripts/lab_3_3_reinforce.py --obs custom --reward custom --seeds 0,1 --steps 100000 --tag it00_baseline
```

### Qué cambia en cada ajuste

| Ajuste | TODO | Cómo |
|---|---|---|
| Observación | 6 | Editar `SnakeObservation` en `scripts/snake_design.py` |
| Recompensa | 7 | Editar `SnakeReward` en `scripts/snake_design.py` |
| Baseline (red de valor) | 5 | Bandera `--baseline` |
| Normalización de retornos | 4 | Bandera `--no-normalize` |
| Hiperparámetros | | `--lr`, `--lr-value`, `--gamma`, `--hidden`, `--batch-episodes` |
| Tablero | | `--grid` (12 por defecto) |

Si cambia el tamaño de la observación, `--watch` necesita el mismo diseño con el que se entrenó la política; con otro, la política no carga.
`--obs original` y `--reward distance` (premio por acercamiento del entorno) existen, pero el equipo trabaja siempre con `custom`.

## Confirmación final

Cinco semillas y 200 000 pasos (el valor por defecto), solo para las configuraciones finales.

```bash
python scripts/lab_3_3_reinforce.py --obs custom --reward custom --seeds 0-4 --tag final_sin_baseline
python scripts/lab_3_3_reinforce.py --obs custom --reward custom --baseline --seeds 0-4 --tag final_con_baseline
python scripts/lab_3_3_referencia_sb3.py --obs custom --reward custom --seeds 0-4 --tag final_ref
```

`lab_3_3_referencia_sb3.py` entrena A2C y PPO (`--algos a2c,ppo`) y añade el nombre del algoritmo al `--tag`.

## Resultados

```bash
# Tabla con intervalos de confianza y causas de fin, guardada en un archivo
python scripts/diario.py logs/lab_3_3 --out docs/tabla_final.md

# Curvas de manzanas por partida
python scripts/plot_results.py logs/lab_3_3 --metric score --out docs/curvas.png

# GIF de una política guardada
python scripts/lab_3_3_reinforce.py --obs custom --reward custom --watch logs/lab_3_3/<tag>/seed_0/policy.pt --gif docs/juego.gif
```

Cada ejecución escribe en `logs/lab_3_3/<tag>/seed_<k>/` los archivos `config.json`, `evaluations.npz` y `policy.pt`.
`logs/tb/` es de TensorBoard y no se entrega.

## Entrega

- Código y `DIARIO.md`, con la tabla y el campo de uso de IA.
- `logs/lab_3_3` completa. De los modelos `.pt`, solo el final.
- Un commit por iteración.
- Informe en PDF, de 4 páginas como máximo.
- El repositorio es privado: el profesor necesita acceso, o un zip con la carpeta `.git`.
