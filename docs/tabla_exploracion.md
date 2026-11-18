| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia respecto a la anterior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it01_original | REINFORCE | original | sparse | 2 | 100.115 | 0,11 | [0,10, 0,12] | 0,11 | — | — | — | punto de partida |
| it02_baseline | REINFORCE + baseline | original | sparse | 2 | 100.015 | 0,05 | [0,02, 0,08] | 0,05 | — | — | — | baseline |
| it03_obs_custom | REINFORCE + baseline | custom | sparse | 2 | 100.240 | 12,26 | [10,68, 13,83] | 12,26 | — | — | — | obs |
| it04_rew_distance | REINFORCE + baseline | custom | distance | 2 | 100.288 | 10,71 | [10,17, 11,25] | 10,71 | — | — | — | recompensa |
| it05_rew_custom | REINFORCE + baseline | custom | custom | 2 | 100.261 | 1,23 | [1,07, 1,38] | 1,23 | — | — | — | recompensa |
| it06_batch16 | REINFORCE + baseline | custom | sparse | 2 | 100.109 | 11,15 | [9,92, 12,38] | 11,15 | — | — | — | recompensa, partidas por lote |
