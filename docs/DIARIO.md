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
| it02_survival | REINFORCE | custom | custom | 2 | 100.022 | 0,20 | [0,03, 0,37] | 0,20 | 100 % | 0 % | 0 % | código de la recompensa |
| it03_wall_danger | REINFORCE | custom | custom | 2 | 100.043 | 0,27 | [0,17, 0,37] | 0,27 | 100 % | 0 % | 0 % | código de la observación |
| it04_apple_reward | REINFORCE | custom | custom | 2 | 100.160 | 0,38 | [0,22, 0,53] | 0,38 | 96 % | 4 % | 0 % | código de la recompensa |
| it05_baseline | REINFORCE + baseline | custom | custom | 2 | 100.036 | 0,19 | [0,05, 0,33] | 0,19 | 100 % | 0 % | 0 % | baseline |
| it06_no_history | REINFORCE | custom | custom | 2 | 100.041 | 0,20 | [0,20, 0,20] | 0,20 | 100 % | 0 % | 0 % | baseline, código de la observación |
| it07_apple_direction | REINFORCE | custom | custom | 2 | 100.046 | 1,21 | [0,20, 2,22] | 1,21 | 77 % | 23 % | 0 % | código de la observación |
| it08_body_danger | REINFORCE | custom | custom | 2 | 100.015 | 5,97 | [3,85, 8,10] | 5,97 | 22 % | 78 % | 0 % | código de la observación |
| it09_baseline | REINFORCE + baseline | custom | custom | 2 | 100.286 | 9,20 | [7,42, 10,98] | 9,20 | 5 % | 95 % | 0 % | baseline |
| it10_crash_penalty | REINFORCE + baseline | custom | custom | 2 | 100.047 | 9,55 | [9,43, 9,67] | 9,55 | 6 % | 94 % | 0 % | código de la recompensa |
| it11_entropy | REINFORCE + baseline | custom | custom | 2 | 100.300 | 16,43 | [15,35, 17,52] | 16,43 | 8 % | 92 % | 0 % | entropía |
| it12_no_history | REINFORCE + baseline | custom | custom | 2 | 100.200 | 22,48 | [22,45, 22,52] | 22,48 | 12 % | 85 % | 2 % | código de la observación |
| it13_lr | REINFORCE + baseline | custom | custom | 2 | 100.249 | 23,78 | [23,77, 23,80] | 23,78 | 15 % | 85 % | 0 % | lr |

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
- **Decisión.** El cambio es una clara mejora y por eso se queda el premio por batir el récord de cercanía.

### it02_survival · premio por seguir vivo

- **Hipótesis.** Se muere contra la pared porque no sabe que estar vivo le conviene más. Si le damos premio por vida, no chocará con la pared.
- **Cambio (una sola variable: TODO 7).** Se premia cada paso como el inverso del hambre. Lo máximo que se le da es 1 como suma de los premios de seguir vivo: si recorre todo el tablero manteniéndose vivo hasta el límite de hambre, suma 1. Al comer una manzana, el ciclo se reinicia.
  - Detalles de implementación: el premio de un paso es `(máx − hambre) / ((máx + 1) · máx / 2)`, con `máx` = 144 (máximo de hambre del tablero de 12 × 12) y `hambre` = pasos sin comer. Vale 0,0138 al comer y baja linealmente hasta 0 al llegar al tope, de modo que un ciclo completo sin comer suma exactamente 1. El paso mortal no lo recibe. Se suma al premio de cercanía de it01, que se conserva, y al +1 por comer y −1 por chocar.
- **Predicción (escrita antes de lanzar).** El 100 % de las muertes ya no será por pared.
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --seeds 0,1 --steps 100000 --tag it02_survival
  ```
- **Resultado.** 0,20 manzanas, IC 95 % [0,03, 0,37], contra 0,30 [0,20, 0,40] de it01. Todas las partidas siguen acabando contra la pared (100 %), así que la predicción no se cumple. Última evaluación: 0,00 manzanas en la semilla 0 y 0,55 en la semilla 1. En la semilla 1 el retorno de evaluación sube de −0,87 a 0,72 a lo largo del entrenamiento; en la semilla 0 se queda entre −0,81 y −0,56. Con `--watch` sobre la semilla 0, tres partidas con 0 manzanas y las tres acaban en pared.
- **Decisión.** Se queda el premio por seguir vivo. El objetivo del cambio era la supervivencia, no comer más manzanas, y en conjunto los pasos hasta morir aumentan, aunque las manzanas bajen (0,30 → 0,20). Con la política greedy, 50 partidas por semilla, la partida media pasa de 8,1 a 8,4 pasos en la semilla 0 y de 24,1 a 32,9 en la semilla 1 respecto a it01; la subida viene sobre todo de la semilla 1. Dos iteraciones de recompensa (it01 e it02) no mueven el 100 % de muertes contra la pared, y la predicción de it02 no se cumple. La siguiente iteración es enseñarle que la pared es peligro.

### it03_wall_danger · indicadores de pared por acción

- **Hipótesis.** La serpiente no es capaz de saber cuándo una acción la lleva a chocar contra la pared.
- **Cambio (una sola variable: TODO 6).** Se añaden 4 observaciones nuevas que indican, para cada acción, si tomarla lleva a chocar contra la pared.
  - Detalles de implementación: a la observación original (35 valores) se le añaden 4 indicadores, uno por acción absoluta (0 izquierda, 1 derecha, 2 abajo, 3 arriba). Cada uno vale 1 si esa acción saca la cabeza del tablero en el siguiente paso y 0 si no. Es un rasgo calculado: describe el estado y no recomienda acciones. Solo cubre la pared, no el cuerpo. La observación pasa de 35 a 39 valores. La recompensa de it02 no cambia.
- **Predicción (escrita antes de lanzar).** El porcentaje de muertes contra la pared bajará.
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --seeds 0,1 --steps 100000 --tag it03_wall_danger
  ```
- **Resultado.** 0,27 manzanas, IC 95 % [0,17, 0,37], contra 0,20 [0,03, 0,37] de it02. Todas las partidas siguen acabando contra la pared (100 %), así que la predicción no se cumple. Última evaluación: 0,30 manzanas en la semilla 0 y 0,40 en la semilla 1. Diagnóstico con 50 partidas por semilla y la política greedy: las partidas duran unos 26 pasos (semilla 0) y 29 (semilla 1), y en el 100 % de las muertes el indicador de pared de la acción elegida valía 1. La política elige esa acción con probabilidad media 0,89 (semilla 0) y 0,64 (semilla 1). El agente ve la pared y aun así choca: la información está en la observación, pero no ha aprendido a usarla del todo. Aun así, ahora a veces esquiva la pared, aunque la partida siga acabando contra ella: en esas 50 partidas, cuando seguir recto le haría chocar, gira y la evita el 50 % de las veces en la semilla 0 (it02: 23 %) y el 83 % en la semilla 1 (it02: 54 %). Esquiva más, pero tarde o temprano vuelve a chocar.
- **Decisión.** Se queda el cambio de observación de it03 (los 4 indicadores de pared): aunque las partidas siguen acabando contra la pared, el agente la esquiva más a menudo que en it02.

### it04_apple_reward · más premio por comer

- **Hipótesis.** El premio por comer la manzana no es lo bastante atractivo.
- **Cambio (una sola variable: TODO 7).** Se sube el premio por comer una manzana a 5.
  - Detalles de implementación: comer vale +5 en lugar de +1. El −1 por chocar, el premio por batir el récord de cercanía (it01) y el premio por seguir vivo (it02) no cambian. La observación de it03 tampoco cambia.
- **Predicción (escrita antes de lanzar).** El número de manzanas comidas subirá.
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --seeds 0,1 --steps 100000 --tag it04_apple_reward
  ```
- **Resultado.** 0,38 manzanas, IC 95 % [0,22, 0,53], contra 0,27 [0,17, 0,37] de it03, así que la predicción se cumple, aunque los intervalos se solapan. Última evaluación: 0,70 manzanas en la semilla 0 (it03: 0,30) y 0,50 en la semilla 1 (it03: 0,40); en las dos semillas la curva sigue subiendo al acabar los 100 000 pasos. Aparecen las primeras muertes contra el cuerpo (4 %); el resto sigue siendo pared (96 %). Diagnóstico con 50 partidas por semilla y la política greedy: 0,64 y 0,66 manzanas por partida (it03: 0,26 y 0,40), y partidas de 28,9 y 40,3 pasos (it03: 26,2 y 28,7). Comer pasa a ser la mayor parte del retorno (+3,2 y +3,3 por partida, frente a +0,7 de cercanía y +0,4 de seguir vivo). Sin embargo, el agente sigue sin dirigirse a la manzana: el 50 % y el 49 % de sus pasos le acercan a ella, lo mismo que elegir al azar entre las acciones seguras (50 % y 51 %), y con la manzana al lado se la come el 42 % de las veces en las dos semillas (it03: 33 % y 39 %).
- **Decisión.** Se queda el premio de +5 por comer, porque parece mejorar el número de manzanas comidas (0,27 → 0,38, y en la última evaluación de las dos semillas).

### it05_baseline · red de valor como baseline

- **Hipótesis.** En it04 el agente ya valora la manzana (comer es la mayor parte del retorno), pero no se dirige a ella: sus pasos se acercan a la manzana igual que al azar. Casi todas las partidas acaban con el −1 del choque, así que el retorno de cada paso depende sobre todo de cuánto falta para morir, no de si la acción fue buena. Ese ruido tapa la señal de las acciones que acercan a la manzana. Si se compara cada retorno con lo que se suele conseguir desde ese estado, la señal de las buenas acciones saldrá a la luz.
- **Cambio (una sola variable: TODO 5, bandera `--baseline`).** Se activa la red de valor como baseline: la política se actualiza con la ventaja Âₜ = Gₜ − v̂(Sₜ) en lugar de con Gₜ.
  - Detalles de implementación: `ValueNet` con 2 capas ocultas de 64 (tanh), entrenada por separado con error cuadrático medio contra Gₜ y su propio Adam (`--lr-value` 1e-3, el valor por defecto). La ventaja usa `v̂` sin gradiente (`detach`). Se sigue normalizando, ahora sobre la ventaja. La observación de it03 y la recompensa de it04 no cambian.
- **Predicción (escrita antes de lanzar).** Las manzanas por partida subirán respecto a it04, y el porcentaje de pasos que acercan a la manzana superará al de elegir al azar entre acciones seguras. La pared seguirá siendo la causa de fin principal.
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --baseline --seeds 0,1 --steps 100000 --tag it05_baseline
  ```
- **Resultado.** 0,19 manzanas, IC 95 % [0,05, 0,33], contra 0,38 [0,22, 0,53] de it04, así que la predicción no se cumple. Todas las partidas acaban contra la pared (100 %). Última evaluación: 0,40 manzanas en la semilla 0 (it04: 0,70) y 0,00 en la semilla 1 (it04: 0,50). Las dos semillas se comportan de forma muy distinta. La semilla 0 queda cerca de it04: con la política greedy, 50 partidas, come 0,50 manzanas por partida (it04: 0,64) en partidas de 30,1 pasos (it04: 28,9). La semilla 1 colapsa: sus partidas duran 10,9 pasos (it04: 40,3) y come 0,08 manzanas; durante el entrenamiento la partida media pasa de 8,0 pasos en el primer cuarto a solo 10,6 en el último, así que casi no aprende a sobrevivir. El agente sigue sin dirigirse a la manzana: el 47 % de los pasos le acercan en la semilla 0 (al azar entre acciones seguras: 52 %) y solo el 20 % en la semilla 1 (al azar: 46 %), que incluso tiende a alejarse; con la manzana al lado se la come el 45 % y el 15 % de las veces.
- **Decisión.** Se descarta el baseline y se sigue desde it04 sin --baseline. No consigue lo que buscaba: en ninguna semilla el agente se dirige a la manzana más que al azar, y las manzanas bajan (0,38 → 0,19). Con 2 semillas no se puede separar el efecto del baseline del colapso de la semilla 1, así que se vuelve a comparar con 5 semillas en la confirmación final (con y sin baseline). El cuello de botella sigue siendo que el agente no se dirige a la manzana.

### it06_no_history · sin historial de acciones

- **Hipótesis.** El agente no se dirige a la manzana porque la señal de la manzana (2 valores pequeños, ±0,08 con la manzana al lado) queda tapada por el historial de las últimas 30 acciones, que en conjunto pesa unas 5 veces más en la red y no aporta información útil para decidir.
- **Cambio (una sola variable: TODO 6).** Se quita de la observación el historial de las últimas 30 acciones.
  - Detalles de implementación: de la observación original solo se conservan la posición de la cabeza (x, y), la distancia a la manzana (Δx, Δy) y la longitud, y se mantienen los 4 indicadores de pared de it03. La observación pasa de 39 a 9 valores. La recompensa de it04 no cambia y se entrena sin `--baseline` (decisión de it05).
- **Predicción (escrita antes de lanzar).** El ruido bajará, lo que permitirá al agente tomar mejores decisiones con la información que recibe. Por eso las manzanas por partida subirán respecto a it04 y más pasos acercarán a la manzana que al azar.
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --seeds 0,1 --steps 100000 --tag it06_no_history
  ```
- **Resultado.** 0,20 manzanas, IC 95 % [0,20, 0,20], contra 0,38 [0,22, 0,53] de it04, así que la predicción no se cumple. Todas las partidas acaban contra la pared (100 %). La columna «Cambia» muestra también «baseline» porque compara con it05, que se descartó; respecto a it04, la configuración de la que se parte, solo cambia el código de la observación. Las dos semillas dan exactamente 0,20 manzanas y retorno 0,40 en todas las evaluaciones desde los 50 000 pasos (la semilla 1 desde los 25 000): la política deja de cambiar muy pronto. Diagnóstico con 50 partidas por semilla y la política greedy: partidas de 10,9 y 12,0 pasos (it04: 28,9 y 40,3) y 0,24 y 0,26 manzanas (it04: 0,64 y 0,66); durante el entrenamiento la partida media solo pasa de unos 9 pasos a unos 11. La política colapsa a dos acciones y a un recorrido casi fijo: la semilla 0 solo usa derecha y abajo (la partida típica es DDDDDBBBBBD, hasta la esquina inferior derecha) y la semilla 1 solo arriba y derecha (AAAAAADDDDDA, hasta la esquina superior derecha), con probabilidad media 0,92 en la acción elegida. Solo come las manzanas que caen en ese camino. Los pasos que acercan a la manzana bajan al 20 % y 23 %, por debajo de elegir al azar entre acciones seguras (46 % y 48 %); con la manzana al lado se la come el 67 % y el 72 % de las veces. La red sí reacciona mucho más a la manzana (reflejarla cambia la acción en el 56 % y el 67 % de los pasos, frente al 31 % y 26 % de it04), pero solo para ordenar sus dos acciones, no para ir hacia ella.
- **Decisión.** Se deshace el cambio: se vuelve a la observación de it03/it04 (39 valores, con el historial de las últimas 30 acciones). Sin el historial la política colapsa a dos acciones y a un recorrido fijo, sobrevive menos y come menos manzanas que en it04.

### it07_apple_direction · indicadores de dirección de la manzana

- **Hipótesis.** Desde it03 el agente no se dirige a la manzana más que al azar. La información está en la observación, pero es una señal débil: la distancia a la manzana se divide por el tamaño del tablero, así que con la manzana al lado vale solo ±0,08. Los indicadores de pared (0 o 1) sí funcionaron en it03; dar la posición de la manzana con la misma fuerza debería ayudar al agente a ir hacia ella. it06 mostró que quitar el historial empeora, así que esta vez solo se añade.
- **Cambio (una sola variable: TODO 6).** Se añaden a la observación de it04 4 indicadores de dirección de la manzana.
  - Detalles de implementación: un indicador por acción absoluta, en el mismo orden que los de pared (izquierda, derecha, abajo, arriba). Cada uno vale 1 si la manzana está a ese lado de la cabeza y 0 si no; en diagonal se encienden dos (por ejemplo, izquierda y arriba) y en la misma fila o columna solo uno. Es un rasgo calculado: describe dónde está la manzana, no qué acción tomar. La distancia a la manzana (Δx, Δy) y el historial se mantienen. La observación pasa de 39 a 43 valores. La recompensa de it04 no cambia y se entrena sin `--baseline`.
- **Predicción (escrita antes de lanzar).** El número de manzanas comidas subirá.
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --seeds 0,1 --steps 100000 --tag it07_apple_direction
  ```
- **Resultado.** 1,21 manzanas, IC 95 % [0,20, 2,22], contra 0,38 [0,22, 0,53] de it04, así que la predicción se cumple en la media, pero el intervalo es muy ancho porque las dos semillas se comportan de forma opuesta. La columna «Cambia» compara con it06; respecto a it04 solo cambia el código de la observación. Aparecen muchas más muertes contra el cuerpo (23 %, frente al 4 % de it04).
  - **Semilla 1: el agente por fin va a por la manzana.** Última evaluación: 3,15 manzanas (it04: 0,50), y la curva sigue subiendo al acabar (0,40 → 1,10 → 2,40 → 3,15). Con la política greedy, 50 partidas: 2,90 manzanas por partida en partidas de 40,6 pasos. El 77 % de sus pasos le acercan a la manzana, muy por encima de elegir al azar entre acciones seguras (49 %), y con la manzana al lado se la come el 79 % de las veces. Ahora la mayoría de partidas acaban contra su propio cuerpo (42 de 50; 8 contra la pared).
  - **Semilla 0: colapsa como en it06.** Ya en la evaluación inicial (paso 0) la política greedy da 0,20 manzanas y no cambia en todo el entrenamiento. Solo usa derecha y abajo (25 de 50 partidas siguen exactamente el recorrido BBBBBDDDDDD hasta la esquina), con probabilidad media 0,96 en la acción elegida. Partidas de 10,9 pasos y 0,24 manzanas; solo el 20 % de sus pasos le acercan a la manzana (al azar: 46 %).
- **Decisión.** Se queda el cambio: los indicadores de dirección de la manzana.

### it08_body_danger · indicadores de cuerpo por acción

- **Hipótesis.** En it07 la semilla que aprende ya va a por la manzana, pero 42 de sus 50 partidas acaban contra su propio cuerpo. El agente no tiene forma directa de saber si una acción le lleva contra el cuerpo, igual que antes de it03 no lo sabía de la pared.
- **Cambio (una sola variable: TODO 6).** Se añaden 4 observaciones nuevas que valen 1 si tomar esa acción lleva a chocar contra el cuerpo y 0 si no.
  - Detalles de implementación: un indicador por acción absoluta, en el mismo orden que los de pared y manzana (izquierda, derecha, abajo, arriba). Cuenta como cuerpo el cuello (ir hacia atrás, que el entorno también cuenta como «cuerpo»), pero no la cola, porque se mueve en el mismo paso. Comprobado con 1219 pasos aleatorios: el indicador coincide siempre con las muertes por cuerpo del entorno. Es un rasgo calculado: describe el estado, no recomienda. La observación pasa de 43 a 47 valores. La recompensa de it04 no cambia y se entrena sin `--baseline`.
- **Predicción (escrita antes de lanzar).** El porcentaje de muertes contra el cuerpo seguirá siendo parecido, pero la muerte tardará más pasos en llegar, lo que permitirá comer más manzanas.
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --seeds 0,1 --steps 100000 --tag it08_body_danger
  ```
- **Resultado.** 5,97 manzanas, IC 95 % [3,85, 8,10], contra 1,21 [0,20, 2,22] de it07: los intervalos ya no se solapan. Esta vez aprenden las dos semillas. Última evaluación: 5,75 manzanas en la semilla 0 (it07: 0,20) y 8,15 en la semilla 1 (it07: 3,15); la semilla 0 seguía subiendo al acabar y la semilla 1 se estabiliza en torno a 8 desde los 50 000 pasos. La predicción se cumple en parte:
  - **Muertes contra el cuerpo:** en la semilla que ya aprendía en it07 siguen siendo parecidas (semilla 1: 42 de 50 partidas en it07, 49 de 50 ahora). En la tabla suben del 23 % al 78 % porque la semilla 0, que en it07 colapsaba contra la pared, ahora aprende y también muere sobre todo contra el cuerpo (34 de 50; 16 contra la pared).
  - **Más pasos hasta morir:** sí. Con la política greedy, 50 partidas, las partidas duran 66,1 pasos en la semilla 0 (it07: 10,9) y 74,6 en la semilla 1 (it07: 40,6).
  - **Más manzanas:** sí. 5,36 y 8,24 manzanas por partida (it07: 0,24 y 2,90). El 81 % y el 93 % de los pasos acercan a la manzana (al azar entre acciones seguras: 51 % y 52 %), y con la manzana al lado se la come el 85 % y el 92 % de las veces.
  - **Cómo muere:** casi todas las muertes son evitables. En 98 de las 100 partidas, al morir quedaba al menos una acción segura y el indicador de la acción elegida valía 1 (el agente ve el peligro y aun así va); solo 2 partidas acaban atrapadas, con las 4 acciones mortales. La serpiente mide de media entre 8 y 11 casillas al morir.
- **Decisión.** La hipótesis se cumple, por lo que se mantiene el cambio: los indicadores de cuerpo.

### it09_baseline · red de valor como baseline, con el diseño de it08

- **Hipótesis.** En it05 el baseline empeoró, pero entonces el agente no veía ni la dirección de la manzana ni su cuerpo: su retorno dependía de cosas que no estaban en la observación, así que la red de valor no podía predecirlo y la ventaja era casi ruido. Con los indicadores de it07 e it08, el retorno depende de lo que el agente ve, la red de valor puede predecirlo y restarlo debería reducir la varianza del gradiente.
- **Cambio (una sola variable: TODO 5, bandera `--baseline`).** Se activa la red de valor como baseline sobre el diseño de it08 (observación de 47 valores y recompensa de it04 sin cambios).
- **Predicción.** Las manzanas por partida subirán respecto a it08. Nota: antes de esta iteración se hizo una prueba exploratoria con esta misma configuración, fuera del diario y de `logs/lab_3_3`, que dio 9,20 manzanas [7,42, 10,98]; esta predicción está informada por esa prueba.
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --baseline --seeds 0,1 --steps 100000 --tag it09_baseline
  ```
- **Resultado.** 9,20 manzanas, IC 95 % [7,42, 10,98], contra 5,97 [3,85, 8,10] de it08, así que la predicción se cumple; los intervalos apenas se solapan (entre 7,42 y 8,10). Los números coinciden exactamente con los de la prueba exploratoria: mismo código, mismas semillas. Mejoran las dos semillas. Última evaluación: 8,95 manzanas en la semilla 0 (it08: 5,75) y 12,00 en la semilla 1 (it08: 8,15). Además aprende más rápido: a los 25 000 pasos la semilla 1 ya come 9,90 manzanas (it08: 4,45). Casi todas las muertes son contra el cuerpo (95 %; pared 5 %). Diagnóstico con 50 partidas por semilla y la política greedy: 8,44 y 13,28 manzanas por partida (it08: 5,36 y 8,24), en partidas de 70,1 y 109,6 pasos (it08: 66,1 y 74,6). El 96 % y el 98 % de los pasos acercan a la manzana (al azar entre acciones seguras: 54 % y 52 %), y con la manzana al lado se la come el 97 % y el 99 % de las veces. Las muertes siguen siendo casi todas evitables (91 de 100: quedaba una acción segura y el indicador de la elegida valía 1), aunque las partidas en que queda atrapada, con las 4 acciones mortales, suben de 2 a 9. La serpiente mide de media 11,4 y 16,3 casillas al morir (it08: 8,4 y 11,2).
- **Decisión.** El cambio supone una mejora objetiva, así que se mantiene: se entrena con `--baseline`.

### it10_crash_penalty · más castigo por chocar

- **Hipótesis.** En it09 el agente muere al ir a por la manzana en lugar de priorizar sobrevivir. En 91 de 100 muertes sabía que la acción era mortal (el indicador valía 1) y tenía una alternativa segura: no le falta información, le falta motivo. Chocar cuesta −1, la quinta parte de lo que vale una manzana (+5), así que arriesgarse por la manzana sale a cuenta.
- **Cambio (una sola variable: TODO 7).** Se sube el castigo por chocar de −1 a −5.
  - Detalles de implementación: el −5 se aplica al chocar contra la pared o contra el cuerpo. La truncación por hambre no tiene castigo, como antes. Comer (+5), el premio por batir el récord de cercanía (it01) y el premio por seguir vivo (it02) no cambian. La observación de it08 tampoco cambia, y se entrena con `--baseline` como en it09.
- **Predicción (escrita antes de lanzar).** Tardará más en morir y, por tanto, comerá más manzanas.
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --baseline --seeds 0,1 --steps 100000 --tag it10_crash_penalty
  ```
- **Resultado.** 9,55 manzanas, IC 95 % [9,43, 9,67], contra 9,20 [7,42, 10,98] de it09: la media apenas sube y el intervalo de it10 queda dentro del de it09, pero las dos semillas quedan mucho más igualadas. La predicción se cumple solo en la semilla 0. Con la política greedy, 50 partidas por semilla:
  - **Semilla 0:** tarda más en morir (103,8 pasos por partida; it09: 70,1) y come más (12,60 manzanas; it09: 8,44). En la última evaluación come 13,35 (it09: 8,95) y la curva seguía subiendo al acabar.
  - **Semilla 1:** casi igual que en it09: 108,0 pasos (it09: 109,6) y 12,52 manzanas (it09: 13,28). En la última evaluación come 10,65 (it09: 12,00).
  - **Cómo muere:** el castigo mayor no cambia el tipo de muerte. Sigue muriendo sobre todo contra el cuerpo (94 %; pared 6 %), y 92 de las 100 muertes siguen siendo evitables (quedaba una acción segura y el indicador de la elegida valía 1); 8 partidas acaban atrapadas (it09: 9). No aparecen muertes por hambre (0 %), así que el castigo no ha provocado que dé vueltas sin comer. La serpiente mide de media 15,6 y 15,5 casillas al morir (it09: 11,4 y 16,3).
  - Sigue yendo directa a la manzana: el 99 % y el 95 % de los pasos le acercan (al azar entre acciones seguras: 53 % y 52 %).
- **Decisión.** La mejora es más pequeña de lo esperado, seguramente limitada por los 100 000 pasos de entrenamiento. Se mantiene el cambio: el castigo por chocar de −5.

### it11_entropy · bonus de entropía

- **Hipótesis.** REINFORCE se vuelve determinista demasiado pronto y deja de explorar. Ya pasó varias veces: en it06 y en la semilla 0 de it07 la política colapsó a un recorrido fijo hasta una esquina (probabilidad media 0,92–0,96 en la acción elegida) y no se recuperó, y en it10 la serpiente sigue eligiendo acciones marcadas como mortales en 92 de 100 muertes. Si se premia que la política mantenga incertidumbre mientras aprende, seguirá probando acciones y aprenderá más deprisa a usar los indicadores.
- **Cambio (una sola variable: TODO 4, bandera nueva `--entropy`).** Se añade un bonus de entropía a la pérdida del actor con coeficiente 0,15.
  - Detalles de implementación: la pérdida del actor pasa a ser `loss_pi − 0,15 · H(π)`, con H(π) la entropía media de la política en los estados del lote. `policy_loss` recibe la política y el coeficiente, y `--entropy` vale 0 por defecto, así que las iteraciones anteriores no cambian (comprobado: sin la bandera se reproduce it10 exactamente). Para que `diario.py` detecte el cambio, se añade «entropía» a su lista de campos. El valor 0,15 se eligió tras pruebas exploratorias fuera del diario y de `logs/lab_3_3`. La observación de it08, la recompensa de it10 y `--baseline` no cambian.
- **Predicción (escrita antes de lanzar).** El agente evitará colapsar en unas pocas acciones y no se quedará pronto con acciones que al principio parecen dar recompensa pero no son las mejores en ese estado, porque seguirá probando las alternativas. Hará falta una señal más clara y repetida para que una acción se vuelva casi segura; como la evaluación elige la acción más probable, eso no le impide jugar bien. Por eso las manzanas subirán respecto a it10 (9,55), las dos semillas aprenderán sin quedarse atascadas en un recorrido fijo, y la mayoría de muertes seguirán siendo contra el cuerpo, porque la entropía no da información nueva. Nota: predicción informada por una prueba exploratoria fuera del diario, que dio 16,43 manzanas.
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --baseline --entropy 0.15 --seeds 0,1 --steps 100000 --tag it11_entropy
  ```
- **Resultado.** 16,43 manzanas, IC 95 % [15,35, 17,52], contra 9,55 [9,43, 9,67] de it10: los intervalos no se solapan. Coincide exactamente con la prueba exploratoria. La predicción se cumple en todas sus partes:
  - **Más manzanas y aprende más deprisa:** a los 25 000 pasos ya come 10,05 y 11,00 manzanas (it10: 1,25 y 0,75). Última evaluación: 17,30 y 19,25 (it10: 13,35 y 10,65). Con la política greedy, 50 partidas por semilla: 17,68 y 19,50 manzanas por partida (it10: 12,60 y 12,52), en partidas de 155,6 y 198,3 pasos (it10: 103,8 y 108,0).
  - **No colapsa:** las dos semillas aprenden, y la política está menos decidida que en it10: entropía media 0,73 y 0,75 en los estados de las partidas greedy (it10: 0,35 y 0,46), y probabilidad media de la acción elegida 0,68 y 0,67 (it10: 0,86 y 0,81). Ninguna repite un recorrido fijo: 50 recorridos distintos en 50 partidas.
  - **Muertes:** siguen siendo casi todas contra el cuerpo (92 %; pared 8 %), pero cambia cómo muere. En it10, 92 de 100 muertes eran evitables (quedaba una acción segura y el indicador de la elegida valía 1); ahora solo 36 de 100. Las otras 64 son partidas en que la serpiente queda atrapada, con las 4 acciones mortales (it10: 8). Ahora respeta los indicadores y muere sobre todo porque se encierra, algo que los indicadores de un solo paso no pueden ver. La serpiente mide de media 20,7 y 22,5 casillas al morir (it10: 15,6 y 15,5).
- **Decisión.** Se queda el bonus de entropía (`--entropy 0.15`) por la clara mejora: 16,43 manzanas frente a 9,55, con intervalos que no se solapan.

### it12_no_history · sin historial de acciones, ahora con entropía

- **Hipótesis.** El historial de las últimas 30 acciones es ruido que frena el aprendizaje: son 30 de las 47 entradas, pesan en la red mucho más que la información de la manzana (unas 5 veces más que la distancia a la manzana, ver it06), y lo que importa para decidir ya lo describen los indicadores de pared, manzana y cuerpo. En it06 quitarlo salió mal porque la política colapsó a un recorrido fijo, pero ese problema era de exploración y en it11 la entropía lo ha resuelto: la política ya no colapsa (50 recorridos distintos en 50 partidas).
- **Cambio (una sola variable: TODO 6).** Se quita de la observación el historial de las últimas 30 acciones.
  - Detalles de implementación: de la observación original solo se conservan la posición de la cabeza (x, y), la distancia a la manzana (Δx, Δy) y la longitud, más los 12 indicadores de it03, it07 e it08 (pared, dirección de la manzana y cuerpo). La observación pasa de 47 a 17 valores. Es el mismo cambio que se descartó en it06, pero ahora con los indicadores y con el bonus de entropía. La recompensa de it10, `--baseline` y `--entropy 0.15` no cambian.
- **Predicción (escrita antes de lanzar).** El ruido bajará, lo que permitirá al agente tomar mejores decisiones con la información que recibe. Por eso las manzanas por partida subirán respecto a it11 y más pasos acercarán a la manzana que al azar. Nota: predicción informada por una prueba exploratoria fuera del diario, que dio 22,48 manzanas.
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --baseline --entropy 0.15 --seeds 0,1 --steps 100000 --tag it12_no_history
  ```
- **Resultado.** 22,48 manzanas, IC 95 % [22,45, 22,52], contra 16,43 [15,35, 17,52] de it11: los intervalos no se solapan. La predicción se cumple:
  - **Más manzanas y aprende aún más deprisa:** a los 25 000 pasos ya come 17,00 y 15,75 manzanas (it11: 10,05 y 11,00). Las evaluaciones oscilan en lo alto: la semilla 0 llega a 24,90 a los 50 000 pasos y acaba en 19,60; la semilla 1 acaba en 25,00. Con la política greedy, 50 partidas por semilla: 21,50 y 22,54 manzanas por partida (it11: 17,68 y 19,50), en partidas de 202,6 y 222,4 pasos (it11: 155,6 y 198,3).
  - **Más pasos hacia la manzana que al azar:** sí, el 93 % y el 91 % de los pasos le acercan a la manzana, frente al 51 % y 53 % de elegir al azar entre acciones seguras. Ya pasaba en it11 (96 % y 90 %), así que la mejora no viene de ir más directo a la manzana.
  - **Mejores decisiones con la información que recibe:** la mejora viene de cómo muere. Ya no hay muertes evitables: en las 98 partidas que acaban en choque, la serpiente estaba atrapada, con las 4 acciones mortales (it11: 64 atrapadas y 36 evitables). Muere más larga: 24,5 y 25,5 casillas de media (it11: 20,7 y 22,5). La política sigue sin colapsar (entropía media 0,81 y 0,79; 50 recorridos distintos en 50 partidas).
  - **Primeras muertes por hambre:** 2 partidas de la semilla 1 acaban truncadas por hambre (2 % en la tabla). Es poco, pero es la primera vez que aparece.
- **Decisión.** Se mantiene el cambio (sin historial de acciones) dada la clara mejoría: 22,48 manzanas frente a 16,43, con intervalos que no se solapan.

### it13_lr · learning rate más alto

- **Hipótesis.** Con la entropía la política ya no colapsa (it11 e it12: entropía media en torno a 0,8 y 50 recorridos distintos en 50 partidas), así que dar pasos de aprendizaje más grandes es menos arriesgado que antes. En it12 el agente aún tarda en llegar a su nivel: a los 25 000 pasos come 17,00 y 15,75 manzanas, frente a las 21–25 de las evaluaciones siguientes, y la tabla promedia las evaluaciones de los 50 000, 75 000 y 100 000 pasos. Con un learning rate mayor llegará antes a ese nivel dentro de los 100 000 pasos.
- **Cambio (una sola variable: `--lr`).** Se sube el learning rate de la política de 1e-3 (el valor por defecto) a 2e-3.
  - Detalles de implementación: solo cambia el Adam de la red de política; la red de valor sigue con `--lr-value` 1e-3. La observación de it12, la recompensa de it10, `--baseline` y `--entropy 0.15` no cambian.
- **Predicción (escrita antes de lanzar).** Las manzanas por partida subirán respecto a it12, porque con un learning rate mayor aprenderá antes. Hemos hecho una pequeña prueba exploratoria con varios valores de lr y 2e-3 es el que mejor ha salido (23,78 manzanas).
- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --baseline --entropy 0.15 --lr 2e-3 --seeds 0,1 --steps 100000 --tag it13_lr
  ```
- **Resultado.** 23,78 manzanas, IC 95 % [23,77, 23,80], contra 22,48 [22,45, 22,52] de it12, así que la predicción se cumple, aunque la mejora es pequeña (+1,3) y con 2 semillas el intervalo es poco fiable.
  - **¿Aprende antes?** No claramente: a los 25 000 pasos come 18,65 y 15,20 manzanas (it12: 17,00 y 15,75). Lo que cambia es que la curva ya no oscila: las dos semillas suben en todas las evaluaciones y acaban en 25,85 y 25,75 (it12: la semilla 0 bajaba de 24,90 a 19,60).
  - Con la política greedy, 50 partidas por semilla: 24,04 y 22,58 manzanas por partida (it12: 21,50 y 22,54), en partidas de 233,2 y 228,8 pasos (it12: 202,6 y 222,4).
  - **Muertes:** como en it12, todas las partidas acaban con la serpiente atrapada (las 4 acciones mortales); no hay muertes evitables ni por hambre. Mide de media 27,0 y 25,6 casillas al morir (it12: 24,5 y 25,5). La política sigue sin colapsar (entropía media 0,80 y 0,77).
- **Decisión.** Se mantiene el learning rate de 2e-3, ya que es el mejor que hemos encontrado.

## Confirmación final

Configuración final: la de it13, es decir, la observación de it12 (17 valores), la recompensa de it10, `--entropy 0.15` y `--lr 2e-3`. Se entrena con 5 semillas y 200 000 pasos, con y sin baseline, y se compara con A2C y PPO de Stable-Baselines3 sobre el mismo diseño de observación y recompensa.

- **Comando.**
  ```bash
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --entropy 0.15 --lr 2e-3 --seeds 0-4 --tag final_sin_baseline
  uv run python scripts/lab_3_3_reinforce.py --obs custom --reward custom --baseline --entropy 0.15 --lr 2e-3 --seeds 0-4 --tag final_con_baseline
  uv run python scripts/lab_3_3_referencia_sb3.py --obs custom --reward custom --seeds 0-4 --tag final_ref
  ```
- **Resultado.** Salida de `uv run python scripts/diario.py logs/lab_3_3 --configs final_sin_baseline,final_con_baseline,final_ref_a2c,final_ref_ppo` (también en `docs/tabla_final.md`). `diario.py` ordena las filas por nombre, así que la columna "Cambia" compara cada fila con la de encima, no con it13.

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia respecto a la anterior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| final_con_baseline | REINFORCE + baseline | custom | custom | 5 | 200.278 | 21,36 | [20,66, 22,07] | 21,38 | 16 % | 80 % | 5 % | punto de partida |
| final_ref_a2c | A2C | custom | custom | 5 | 200.000 | 19,53 | [18,43, 20,97] | 19,06 | 7 % | 93 % | 0 % | algoritmo |
| final_ref_ppo | PPO | custom | custom | 5 | 200.704 | 22,66 | [21,98, 23,17] | 22,81 | 11 % | 89 % | 0 % | algoritmo |
| final_sin_baseline | REINFORCE | custom | custom | 5 | 200.106 | 21,51 | [20,45, 22,58] | 21,39 | 20 % | 80 % | 0 % | algoritmo |

  Manzanas por semilla (media de las 3 últimas evaluaciones):

  | Run | s0 | s1 | s2 | s3 | s4 |
  |---|---|---|---|---|---|
  | final_sin_baseline | 22,30 | 23,35 | 20,27 | 20,05 | 21,60 |
  | final_con_baseline | 22,50 | 21,35 | 20,17 | 22,00 | 20,80 |
  | final_ref_a2c | 19,02 | 18,37 | 18,20 | 19,80 | 22,28 |
  | final_ref_ppo | 22,58 | 22,98 | 21,38 | 23,47 | 22,87 |

  - **Reproducibilidad.** En `final_con_baseline`, las semillas 0 y 1 a los 100 000 pasos dan 23,77 y 23,80 manzanas (media de las evaluaciones de 50k, 75k y 100k), exactamente lo mismo que it13. La configuración de la iteración se reproduce.
  - **A los 100 000 pasos** (misma medida que en las iteraciones, ahora con 5 semillas): REINFORCE + baseline come 23,16 manzanas, REINFORCE sin baseline 21,25, PPO 22,82 y A2C 14,48.
  - **De 100 000 a 200 000 pasos, REINFORCE + baseline empeora.** 4 de las 5 semillas alcanzan su mejor evaluación entre los 75 000 y los 100 000 pasos (entre 22,65 y 25,85 manzanas) y después bajan: la última evaluación de las semillas 0 y 1 es 19,65 y 18,00. Sin baseline, la curva es más irregular y no hay un patrón claro. A2C, en cambio, sigue subiendo: 3 de sus 5 semillas tienen su mejor evaluación en la última.
  - **Muertes.** Como en it12 e it13, la mayoría son por el cuerpo (80 %) y el resto por la pared. Con baseline aparece un 5 % de partidas por hambre, que en las iteraciones casi había desaparecido.
- **Conclusiones.**
  - **Baseline.** A 200 000 pasos, REINFORCE con y sin baseline acaban igual (21,36 y 21,51, con intervalos que se solapan casi por completo). La baseline sí acelera el aprendizaje (+1,9 manzanas a los 100 000 pasos), pero esa ventaja se pierde porque la política se degrada después. El learning rate de 2e-3 se eligió en condiciones de iteración (100 000 pasos) y probablemente es demasiado alto para entrenamientos más largos.
  - **Comparación con las referencias.** PPO queda por encima de nuestro REINFORCE a 200 000 pasos (22,66 frente a 21,5, con intervalos que apenas se solapan) y es el más estable entre semillas. A los 100 000 pasos, REINFORCE + baseline estaba a la par de PPO (23,16 frente a 22,82). A2C queda por debajo (19,53), aunque es el único que no ha terminado de aprender.
  - **Límite del diseño.** Los tres algoritmos se quedan entre 19 y 23 manzanas y mueren sobre todo contra el cuerpo. Las muertes de it13 eran todas por quedar atrapada: la observación solo avisa del peligro a un paso, así que el agente no puede anticipar las trampas que forma su propio cuerpo. Es el siguiente límite a atacar con más tiempo (por ejemplo, con casillas libres en cada dirección).
