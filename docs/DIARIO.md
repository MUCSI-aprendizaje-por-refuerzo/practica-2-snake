# Diario de iteraciones

Snake con REINFORCE · Aprendizaje por refuerzo (520292) · Actividad 2.

## Método

- Una sola variable por iteración. La ficha (hipótesis, cambio y predicción) se escribe antes de lanzar.
- Explorar barato: 2 semillas y 100 000 pasos. Confirmar caro: 5 semillas y 200 000 pasos, solo las configuraciones finales.
- Todas las iteraciones se lanzan con `--obs custom --reward custom`. Lo que cambia entre ellas es el código de `SnakeObservation` (TODO 6) y `SnakeReward` (TODO 7), o una bandera de entrenamiento. `diario.py` detecta ambos cambios.
- Un commit por iteración, con su carpeta `logs/lab_3_3/<tag>/`.

## Tabla

Salida de `uv run python scripts/diario.py logs/lab_3_3`. Se pega completa tras cada iteración.

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia respecto a la anterior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it00_baseline | REINFORCE | custom | custom | 2 | 100.013 | 0,16 | [0,07, 0,25] | 0,16 | 100 % | 0 % | 0 % | punto de partida |
| it01_apple_distance | REINFORCE | custom | custom | 2 | 100.031 | 0,30 | [0,20, 0,40] | 0,30 | 100 % | 0 % | 0 % | código de la recompensa |

Manzanas: media de las últimas 3 evaluaciones de cada semilla. Pared, Cuerpo y Hambre: cómo acabaron esas partidas.

## Fichas

### it00_baseline · punto de partida

- **Hipótesis.** Ninguna: es la base de comparación.
- **Cambio.** Ninguno. Los TODO 6 y 7 devuelven la observación y la recompensa originales (+1 por manzana, −1 por choque). REINFORCE sin baseline, con normalización.
- **Predicción.** No aplica, porque no hay cambio que predecir. Referencia previa a lanzar: con la observación original, el profesor orienta 1–2 manzanas.
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --seeds 0,1 --steps 100000 --tag it00_baseline
  ```
- **Resultado.** 0,16 manzanas, IC 95 % [0,07, 0,25]. Todas las partidas acaban contra la pared (100 %), ninguna contra el cuerpo ni por hambre. Última evaluación: 0,05 manzanas en la semilla 0 y 0,30 en la semilla 1. Con `--watch` sobre la semilla 0, tres partidas con 0 manzanas y las tres acaban en pared. Huella del código del diseño: observación `82d0aed0`, recompensa `1203d38c`.
- **Decisión.** Queda como baseline. Está por debajo de la referencia del profesor (1–2 manzanas). El cuello de botella visible es la pared. Con 2 semillas es exploración: se confirma con 5 al final.

### it01_apple_distance · premio por batir el récord de cercanía

- **Hipótesis.** El agente ignora la manzana.
- **Cambio (una sola variable: TODO 7).** Se da recompensa cuando el agente supera su histórico de proximidad a la manzana. Al volver a acercarse a una distancia ya visitada no se da recompensa. Alejarse no se penaliza.
  - Detalles de implementación: el premio vale +0,1 (la misma magnitud que el modo `distance` del entorno). El récord se reinicia al empezar la partida y al comer, porque la manzana cambia de sitio. El +1 por comer y el −1 por chocar no cambian.
- **Predicción (escrita antes de lanzar).** Va a la manzana.
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --seeds 0,1 --steps 100000 --tag it01_apple_distance
  ```
- **Resultado.** 0,30 manzanas, IC 95 % [0,20, 0,40], contra 0,16 [0,07, 0,25] del baseline. Todas las partidas siguen acabando contra la pared (100 %). Última evaluación: 0,20 manzanas en la semilla 0 (baseline 0,05) y 0,35 en la semilla 1 (baseline 0,30). Los dos intervalos se solapan entre 0,20 y 0,25.
- **Decisión.**

### it02_ · (nombre)

- **Hipótesis.** _Qué limita al agente, apoyado en los datos de la iteración anterior._
- **Cambio (una sola variable).**
- **Predicción (escribir antes de lanzar).** _Qué pasará con las manzanas y con las causas de fin, y por qué._
- **Comando.**
- **Resultado.**
- **Decisión.**
