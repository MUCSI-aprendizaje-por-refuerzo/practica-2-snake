# Implementación Evaluable (15%)
**Mejorar un agente de REINFORCE en el Snake**

*Documento de referencia: "Reinforcement Learning · Unidad 1 · MDP.pdf"*

Individual. Se trabaja en el Lab 3.3. Se evalúa el proceso, no la puntuación.

## Qué hay que hacer
* **Requisito:** REINFORCE (TODO 1-5) que pase las autocomprobaciones y aprenda en CartPole. IA permitida, declarándola.
* **Diario de 6 o más iteraciones:** hipótesis, un cambio, predicción, resultado y decisión.
* **Explorar barato** (2 semillas) y **confirmar caro** (5 semillas) solo lo final.
* **Diagnosticar** con cómo acaban las partidas y viendo jugar al agente.

## Qué se entrega
* Repositorio git con un commit por iteración.
* `DIARIO.md` con la tabla de `diario.py`.
* Carpeta `logs/lab_3_3` completa: `config.json` y `evaluations.npz`.
* Informe PDF (máx. 4 páginas) y defensa de 5 minutos sobre el diario.

*Universidad de Deusto - Facultad de Ingeniería | 55/113*

---

# El Diario de Iteraciones
**Cada iteración, una ficha escrita antes de lanzar**

`DIARIO.md` y una carpeta de logs por iteración con `--tag itNN_nombre`

1. **Hipótesis:** ¿Qué limita al agente? Apoyada en datos: cómo acaban las partidas, watch.
2. **Cambio:** Una sola variable: un rasgo, la recompensa, un hiperparámetro...
3. **Predicción:** Qué esperáis que pase con las manzanas, y por qué. Antes de lanzar.
4. **Resultado:** La fila de `diario.py`: manzanas, intervalo y causas de fin.
5. **Decisión:** Se queda, se descarta o qué se prueba después.

> **Nota:** Explorar barato (2 semillas, 100k pasos) y confirmar caro (5 semillas, 200k) solo las 2-3 configuraciones finales.

*Universidad de Deusto - Facultad de Ingeniería | 56/113*

---

# El Entorno
**El Snake de otros años, actualizado a Gymnasium**

`experiments_3/snake_env.py` | `DeustoSnake-v0`
Tablero 12 x 12 por defecto (`--grid`)

## Qué ofrece y qué cambia
* **Acciones:** 4 direcciones absolutas. Ir hacia atrás es chocar con el propio cuello.
* **Observación original:** cabeza, distancia a la manzana, longitud y últimas 30 acciones.
* **Recompensa:** sparse ($+1$ manzana, $-1$ choque) o con acercamiento ($+0.1$ / $-0.1$).
* **`truncated`** si pasa demasiado tiempo sin comer: evita bucles infinitos.
* **`info["fin"]`** dice cómo acaba cada partida: pared, cuerpo o hambre.

*Universidad de Deusto - Facultad de Ingeniería | 57/113*

---

# Diseño del Problema
**Decidir qué ve el agente y qué se le premia**

`snake_design.py` TODO 6 y TODO 7

## Observación (TODO 6)
* ¿Coordenadas absolutas o información relativa a la cabeza?
* ¿Cómo sabe el agente si el siguiente paso en cada dirección es mortal?
* ¿Qué tamaño de entrada tiene sentido para una red pequeña?

## Recompensa (TODO 7)
* ¿Basta con $+1 / -1$ o hace falta guiar?
* ¿Qué hacer con el hambre: castigar o solo truncar?
* ¿Qué comportamiento perverso podría aparecer? (efecto cobra, U2)

> **Regla:** la observación describe el estado; no recomienda acciones ni incluye búsquedas (BFS, heurísticas).

*Universidad de Deusto - Facultad de Ingeniería | 58/113*

---

# Esqueleto
**Siete huecos, cada uno con su comprobación**

```bash
python experiments_3/lab_3_3_reinforce.py --check
```

| Fichero | TODO | Qué hay que hacer | Comprobación automática |
| :--- | :--- | :--- | :--- |
| `lab_3_3_reinforce.py` | 1 | Red de política (logits) | Formas de entrada y salida |
| | 2 | `reward_to_go` | Valores conocidos (incluido el ejercicio de la U1) |
| | 3 | Jugar una partida y guardar log $\pi$ | Coherencia de tensores y gradiente |
| | 4 | Pérdida sustituta | Un paso con retornos positivos sube $\pi(A_t|S_t)$ |
| | 5 | Red de valor y baseline | La pérdida del actor no entrena al crítico |
| `snake_design.py` | 6 | Observación propia | Forma, tipo y límites del espacio |
| | 7 | Recompensa propia | Valores finitos en una partida completa |

> **Nota:** Pasar `--check` es requisito, no nota: verifica la implementación, no que el agente aprenda.

*Universidad de Deusto - Facultad de Ingeniería | 59/113*

---

# Rúbrica
**Se evalúa el proceso, no la puntuación**

*Tres niveles por criterio también en el README*

| Criterio | Peso | 1. Insuficiente | 2. Adecuado | 3. Excelente |
| :--- | :--- | :--- | :--- | :--- |
| **Implementación** | 10% | No pasa `--check`: no se corrige | Pasa `--check` y aprende en CartPole | Decisiones justificadas (normalización, lote) |
| **Proceso** | 35% | Sin hipótesis, varias variables o predicción a posteriori | $6+$ iteraciones, una variable cada vez | Cadena coherente; las fallidas alimentan la siguiente |
| **Diagnóstico** | 20% | Cambios a ciegas | Usa causas de fin y mira jugar al agente | Encuentra el cuello de botella y lo ataca |
| **Conclusiones** | 15% | Sin datos o con una semilla | Baseline y A2C/PPO con 5 semillas e IC | Explica diferencias y límites del diseño |
| **Defensa** | 20% | No sabe explicar su diario | Explica sus decisiones | Predice bien el cambio en directo |

> **Nota:** Si no se puede defender el diario, proceso y diagnóstico quedan en el nivel 1.

*Universidad de Deusto - Facultad de Ingeniería | 60/113*

---

# Defensa en Clase
**Cinco minutos sobre vuestro propio diario**

*Comprueba que el proceso es vuestro*

1. **Elegimos:** El profesor elige una iteración de vuestro diario.
2. **Justificáis:** ¿Por qué esa hipótesis y esa decisión? ¿Qué habríais probado después?
3. **Predecís:** Antes de tocar el código: ¿qué pasará con el cambio que se os pide?
4. **Cambiáis:** Quitar el baseline, cambiar $\gamma$, el lote o un rasgo, y comentar el resultado.

> **Nota:** La predicción cuenta más que el resultado: es lo que distingue entender de ejecutar.

*Universidad de Deusto - Facultad de Ingeniería | 61/113*

---

# Lunes Semana 2 - Laboratorio 3.3
**REINFORCE en el Snake: arranque de la entrega**

* 2 h individual `experiments_3/lab_3_3_reinforce.py`
* `DeustoSnake-v0`
* Tablero 12 × 12, 4 acciones.
* Métrica: manzanas por partida
* Herramientas: PyTorch, `DIARIO.md`, `--check`, `--tag`

## Tareas
* Completar los TODO 1-4 y pasar `--check` hasta el TODO 4.
* Abrir `DIARIO.md` y escribir la iteración 1 (observación original) con su predicción.
* Lanzarla: `--obs original --seeds 0,1 --steps 100000 --tag it01_original`.
* `diario.py` y `--watch`: ¿cómo acaban las partidas? Primera hipótesis de mejora.
* Si no aprende y no sabéis por qué: mismo código en CartPole (`--env CartPole-v1`).
* Para casa: TODO 5 y 6, y las iteraciones siguientes, cada una con su ficha.

*Universidad de Deusto - Facultad de Ingeniería | 62/113*

---

# Laboratorio 3.3 - Cómo se Ejecuta
**REINFORCE en el Snake: comandos y referencias**

*Desde la carpeta de desarrollo, en local. En Colab: cuaderno `colab_unidad3.ipynb`, sección «Lab 3.3»*

### Terminal
```bash
# Tras cada TODO
python experiments_3/lab_3_3_reinforce.py --check

# Exploración: una iteración = una carpeta (--tag)
python experiments_3/lab_3_3_reinforce.py --obs original \
--seeds 0,1 --steps 100000 --tag it01_original

# Confirmación: solo lo final, 5 semillas
python experiments_3/lab_3_3_reinforce.py --obs custom \
--baseline --seeds 0-4 --tag it08_final

# Referencias
python experiments_3/lab_3_3_referencia_sb3.py \
--obs custom --seeds 0-4 --tag it09_ref

# Tabla del diario
python experiments_3/diario.py logs/lab_3_3

# Ver al agente jugar
python experiments_3/lab_3_3_reinforce.py --obs original \
--watch logs/lab_3_3/it01_original/seed_0/policy.pt
```

## Qué deberíais observar
* **Política aleatoria:** 0,04 manzanas por partida.
* **Observación original:** REINFORCE se queda en 1-2.
* **Con una observación bien diseñada:** más de 10 en 200k pasos.
* **PPO y A2C con ese diseño:** en torno a 20. *(Orientación: no se puntúa).*

*Universidad de Deusto - Facultad de Ingeniería | 63/113*

---

# Errores Frecuentes
**Qué revisar antes de culpar al algoritmo**

* **Signo:** $loss = +\sum \log \pi \cdot G$ minimiza el retorno. El agente aprende a morir.
* **Gradiente en G:** si $G$ sale de la red de valor sin `detach()`, el actor «entrena» al crítico.
* **Acumular `log_probs`** entre partidas sin vaciar la lista: el gradiente mezcla políticas antiguas.
* **`terminated` vs `truncated`:** morir de hambre no es chocar; pensad qué valor tiene el estado final.
* **Comparar retornos** entre recompensas distintas: no son comparables; usad manzanas por partida.
* **Evaluar con `sample()`:** para medir la política final, usar también la acción más probable.

> **Nota:** Valida la implementación en CartPole, explora con dos semillas y confirma con cinco.

*Universidad de Deusto - Facultad de Ingeniería | 64/113*