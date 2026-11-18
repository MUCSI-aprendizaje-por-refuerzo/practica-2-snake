# PROYECTO SNAKE REINFORCE

## Objetivo

Implementar desde cero el algoritmo de gradiente de política REINFORCE en PyTorch y aplicarlo para mejorar iterativamente un agente en el juego del Snake.

### Objetivos específicos

* Demostrar criterio experimental mediante un diario de iteraciones donde se justifiquen cada hipótesis, cambio, predicción, resultado y decisión.


* Explicar por qué fallan los métodos tabulares en espacios de estados grandes y qué cambia al aproximar funciones o políticas con redes neuronales.


* Superar las autocomprobaciones del esqueleto y validar el aprendizaje base en CartPole-v1 antes de modificar el diseño del entorno Snake.



## Contexto

Hasta ahora se había trabajado con métodos tabulares (como Monte Carlo, SARSA o Q-Learning) o con algoritmos basados en valor (como DQN, que estima cuánto vale cada acción en cada estado). En un entorno como el Snake, el número de configuraciones posibles del cuerpo y del tablero hace inviable mantener una tabla, por lo que pasamos a aproximar funciones con redes neuronales.

### REINFORCE

REINFORCE aprende directamente una política parametrizada $\pi_\theta(a \mid s)$, es decir, las probabilidades de elegir cada acción en un estado, en lugar de estimar cuánto vale cada acción.

#### Características principales

* **Aprendizaje por episodios**: necesita completar cada partida hasta el estado terminal o truncamiento antes de actualizar la política.


* **Método on-policy**: aprende únicamente de las trayectorias generadas por la política actual y descarta los datos tras cada actualización.


* **Método Monte Carlo**: espera al final de la partida para calcular el retorno real descontado $G_t$ obtenido desde cada paso.


* **Selección estocástica de acciones**: muestrea acciones según la distribución de probabilidad de la red mediante $A_t \sim \pi_\theta(\cdot \mid S_t)$.



#### Funcionamiento intuitivo

REINFORCE sigue un ciclo iterativo de ensayo y error dividido en cuatro pasos:

1. **Jugar**: el agente interactúa con el entorno siguiendo su política actual hasta terminar el episodio.


2. **Puntuar**: al finalizar la partida, se calcula hacia atrás el retorno descontado $G_t$ de cada paso.


3. **Reforzar**: se ajustan los pesos $\theta$ para subir la probabilidad de acciones con buen retorno y bajar las que llevaron a perder.


4. **Repetir**: se recolecta un nuevo lote de episodios con la política actualizada.



En este proceso, la política es una red neuronal $\pi_\theta(a \mid s)$ cuyos pesos $\theta$ determinan la distribución de probabilidad de las acciones a partir de la observación $s_t$. El agente juega partidas completas siguiendo esa distribución y, al finalizar, calcula el retorno descontado $G_t$ asociado a cada acción. Si una acción contribuyó a un resultado positivo, se ajustan los pesos para aumentar su probabilidad en estados similares; si el resultado fue negativo, como al chocar, se reduce.

## Problema a resolver

* **Inestabilidad matemática del algoritmo**: REINFORCE puro sufre una alta varianza porque los retornos cambian drásticamente entre partidas.


* Se mitiga promediando lotes de episodios, normalizando los retornos e introduciendo una segunda red neuronal (baseline) que estima el retorno esperado.




* **Diseño del problema (observación y recompensa)**: la observación original (cabeza, distancia a manzana, longitud y últimas 30 acciones) es deficiente para una red pequeña.


* Se resuelve rediseñando en snake_design.py qué percibe el agente y cómo se le premia sin provocar comportamientos perversos (efecto cobra).





## Desarrollo paso a paso (TODO 1 a TODO 5)

### TODO 1: Red de política (PolicyNet)

* **Cómo se identificó qué hacer**: revisando los comentarios de la clase en lab_3_3_reinforce.py, la tabla de la Sección 19 del cuaderno y las aserciones de forma en la función de autocomprobación.


* **Qué se tenía que hacer**: construir un perceptrón multicapa (MLP) con dos capas ocultas de 64 unidades por defecto, activación tangente hiperbólica y salida lineal de tamaño igual al número de acciones.


* **De dónde se apoyó**: Secciones 2 a 4 del cuaderno Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE y tabla del esqueleto en las diapositivas de la Unidad 3.


* **Cómo se pensó la solución**: se conectó la dimensión de entrada con las capas ocultas y de salida mediante tres transformaciones lineales intercaladas con dos activaciones tangente hiperbólica en un bloque secuencial.


* **Justificación de los logits**: la capa final no incluye Softmax porque el método de distribución de la plantilla pasa los logits a `Categorical`, que aplica la transformación logarítmica con estabilidad numérica.



```python
class PolicyNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions)
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

```

### TODO 2: Retorno descontado (reward_to_go)

* **Cómo se identificó qué hacer**: analizando la documentación de la función en lab_3_3_reinforce.py (que exige un tensor float32 y da el ejemplo con factor 0.5) y el test unitario del ejercicio de la Unidad 1 ($G_0 = 8,1$).


* **Qué se tenía que hacer**: programar el cálculo del retorno descontado $G_t = \sum_{k=0}^{T-1-t} \gamma^k R_{t+1+k}$ para cada paso $t$ del episodio en una sola pasada hacia atrás.


* **De dónde se apoyó**: Sección 6 del cuaderno Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE y algoritmo de Monte Carlo de las diapositivas.


* **Cómo se pensó la solución**: dado que una acción en el paso $t$ solo afecta a recompensas futuras, se recorrió la lista de recompensas invertida aplicando la recurrencia $G_t = R_{t+1} + \gamma G_{t+1}$.



```python
def reward_to_go(rewards: list[float], gamma: float) -> torch.Tensor:
    T = len(rewards)
    G_t = torch.zeros(T, dtype=torch.float32)

    for t, r in enumerate(reversed(rewards)):
        G_t[T - t - 1] = r if t == 0 else r + gamma * G_t[T - t]
    return G_t

```

### TODO 3: Recolección de un episodio (collect_episode)

* **Cómo se identificó qué hacer**: inspeccionando la especificación del diccionario de salida en lab_3_3_reinforce.py (7 claves con sus tipos y formas) y las validaciones de gradiente activo en la función de autocomprobación.


* **Qué se tenía que hacer**: jugar una partida completa muestreando acciones de la política actual y empaquetar observaciones, acciones, log-probabilidades con gradiente, recompensas y métricas.


* **De dónde se apoyó**: Secciones 4, 5, 7 y 8 del cuaderno Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE y diapositiva «De la fórmula al código» de la Unidad 3.


* **Cómo se pensó la solución**: en cada paso se guarda la observación actual antes de avanzar en el entorno, se muestrea la acción con la distribución de la red y se apilan los logaritmos de probabilidad con `torch.stack` para no romper el grafo de autograd.


* **Diferencia entre choque y truncamiento**: acabar por choque es una transición terminal propia del MDP, mientras que truncar por hambre corta bucles infinitos; ambos paran el bucle en REINFORCE y fijan las recompensas posteriores en cero.



```python
def collect_episode(env: gym.Env, policy: PolicyNet, seed: int | None = None) -> dict:
    obs, info = env.reset(seed=seed)
    obs_list, actions_list, log_probs_list, rewards_list = [], [], [], []
    done = False

    while not done:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
        action_dist = policy.distribution(obs_tensor)
        action = action_dist.sample()
        log_prob = action_dist.log_prob(action)

        obs_list.append(obs_tensor)
        actions_list.append(action)
        log_probs_list.append(log_prob)

        obs, reward, terminated, truncated, info = env.step(action.item())
        rewards_list.append(reward)
        done = terminated or truncated

    return {
        "obs": torch.stack(obs_list),
        "actions": torch.tensor(actions_list, dtype=torch.long),
        "log_probs": torch.stack(log_probs_list),
        "rewards": rewards_list,
        "return": sum(rewards_list),
        "length": len(rewards_list),
        "score": info.get("score", 0)
    }

```

### TODO 4: Pérdida sustituta de REINFORCE vanilla (policy_loss sin baseline)

* **Cómo se identificó qué hacer**: revisando cómo el bucle de entrenamiento y la autocomprobación invocan la función pasándole la lista de episodios ya recolectados, y verificando el test de signo que exige que las probabilidades suban tras un paso con retornos positivos.


* **Qué se tenía que hacer**: concatenar los logaritmos de probabilidad y los retornos de todo el lote de partidas, estandarizar los retornos si está activa la normalización y devolver la media negativa del producto escalar.


* **De dónde se apoyó**: Secciones 9 y 10 del cuaderno Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE y diapositiva del bucle de entrenamiento de la Unidad 3.


* **Cómo se pensó la solución**: se procesó directamente la lista de episodios recibida por parámetro uniendo los tensores con `torch.cat`, estandarizando con media y desviación estándar y aplicando el signo negativo para que el optimizador realice ascenso de gradiente.



### TODO 5: Red de valor (ValueNet) e integración del baseline

* **Cómo se identificó qué hacer**: leyendo el contrato de dimensiones de la clase `ValueNet` y la prueba de fugas de gradiente en la función de autocomprobación, que verifica que los parámetros del crítico tengan gradiente nulo tras propagar la pérdida del actor.


* **Qué se tenía que hacer**: crear la red crítica con salida unidimensional por estado, entrenarla mediante error cuadrático medio respecto al retorno y restar su predicción desconectada del grafo para formar la ventaja.


* **De dónde se apoyó**: Sección 11 del cuaderno Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE y sección 13.4 del libro de Sutton y Barto.


* **Cómo se pensó la solución**: en la red de valor se aplicó `.squeeze(-1)` a la capa final de 1 unidad para devolver un vector plano; en la función de pérdida se calculó el error cuadrático contra los retornos sin normalizar, se obtuvo la ventaja restando `values.detach()` y se normalizó la ventaja resultante.



```python
class ValueNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1)
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


def policy_loss(episodes: list[dict], gamma: float, value_net: ValueNet | None = None,
                normalize: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
    all_log_probs = torch.cat([ep["log_probs"] for ep in episodes])
    all_returns = torch.cat([reward_to_go(ep["rewards"], gamma) for ep in episodes])

    if value_net is not None:
        all_obs = torch.cat([ep["obs"] for ep in episodes])
        values = value_net(all_obs)
        advantages = all_returns - values.detach()
        loss_v = nn.functional.mse_loss(values, all_returns)
    else:
        advantages = all_returns
        loss_v = None

    if normalize:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    loss_pi = -(all_log_probs * advantages).mean()
    return loss_pi, loss_v

```

## Preguntas de la Autoevaluación Final del Cuaderno

### Pregunta 1: ¿Cuál es la diferencia entre `[obs_dim]` y `[B, obs_dim]`?

* **Dónde encontrarla**: Sección 21 (pregunta 1) y Secciones 2–4 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb`, y en `PolicyNet` dentro de `lab_3_3_reinforce.py`.
* `[obs_dim]` es la forma de un tensor unidimensional que contiene el vector numérico de una única observación en un instante dado $s_t$. Por su parte, `[B, obs_dim]` es un tensor bidimensional que agrupa un lote (*batch*) de $B$ observaciones distintas para procesarlas en paralelo a través de las capas lineales de PyTorch.

### Pregunta 2: ¿Por qué la política devuelve logits en vez de probabilidades?

* **Dónde encontrarla**: Sección 21 (pregunta 2) y Secciones 2–4 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb`, y en el TODO 1 de `lab_3_3_reinforce.py`.
* Los *logits* son puntuaciones reales sin normalizar (pueden tomar cualquier valor de $-\infty$ a $+\infty$). Se entregan directamente a `torch.distributions.Categorical(logits=...)` porque esta clase aplica internamente la operación `log_softmax` de forma numéricamente estable, evitando que probabilidades muy cercanas a cero generen desbordamientos o valores `-inf` al calcular el logaritmo.

### Pregunta 3: ¿Qué hace `Categorical(...).sample()` y qué tipo tiene la acción?

* **Dónde encontrarla**: Sección 21 (pregunta 3) y Secciones 4, 5, 7 y 8 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb`.
* El método `.sample()` realiza un sorteo estocástico eligiendo un índice de acción al azar pero ponderado según las probabilidades que asigna la política $\pi_\theta(a \mid s)$ en ese estado. Devuelve un tensor escalar de PyTorch de tipo entero (`torch.int64` o `long`), del cual extraemos el entero de Python con `.item()` para pasarlo a `env.step()`.

### Pregunta 4: ¿Por qué el campo `log_probs` de un episodio debe conservar `requires_grad=True`?

* **Dónde encontrarla**: Sección 21 (pregunta 4) y Secciones 7–8 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb`, y en el test `self_check` del TODO 3 en `lab_3_3_reinforce.py`.
* En REINFORCE, las recompensas del entorno no son derivables respecto a los pesos $\theta$ de la red neuronal. El término $\ln \pi_\theta(A_t \mid S_t)$ almacenado en `log_probs` es el único puente en el grafo computacional de PyTorch que conecta la pérdida `loss_pi` con los parámetros de `PolicyNet`; si se rompe el gradiente (por ejemplo, usando `torch.tensor()` en vez de `torch.stack()`), `loss_pi.backward()` no puede calcular derivadas ni entrenar la red.

### Pregunta 5: ¿Por qué el cálculo de $G_t$ se puede hacer desde el final de la lista?

* **Dónde encontrarla**: Sección 21 (pregunta 5) y Sección 6 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb`, y en el TODO 2 (`reward_to_go`) de `lab_3_3_reinforce.py`.
* Porque el retorno descontado cumple la relación de recurrencia lineal $G_t = R_{t+1} + \gamma G_{t+1}$. Al recorrer la lista de recompensas desde el último paso $T-1$ hacia el paso $0$, basta con multiplicar el retorno acumulado del paso siguiente por $\gamma$ y sumarle la recompensa inmediata, resolviendo todo el episodio en una sola pasada de complejidad $\mathcal{O}(T)$.

### Pregunta 6: ¿Cuál es la diferencia entre `terminated` y `truncated`?

* **Dónde encontrarla**: Sección 21 (pregunta 6) de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb` y en el archivo `snake_env.py`.
* En la API de Gymnasium, `terminated` indica que el episodio ha concluido por una condición terminal natural de las reglas de la tarea (en Snake: chocar contra el muro, morderse el cuerpo o llenar el tablero). En cambio, `truncated` indica un corte artificial externo por límite de tiempo o pasos sin comer (`steps_since_apple >= max_hunger`) impuesto para evitar que el agente se quede en un bucle infinito.

### Pregunta 7: ¿Por qué el objetivo de la política lleva un signo menos?

* **Dónde encontrarla**: Sección 21 (pregunta 7) y Secciones 9–10 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb`, y en el TODO 4 de `lab_3_3_reinforce.py`.
* El teorema del gradiente de política define una dirección de **ascenso** de gradiente ($\nabla_\theta J(\theta)$) para maximizar la recompensa esperada. Como los optimizadores de PyTorch (`SGD`, `Adam`) ejecutan por defecto **descenso** de gradiente para minimizar funciones de pérdida, anteponemos el signo negativo en `loss_pi = -(log_probs * advantages).mean()` para que minimizar la pérdida equivalga a maximizar el retorno.

### Pregunta 8: ¿Qué significa que el baseline no debe recibir gradiente de `loss_pi`?

* **Dónde encontrarla**: Sección 21 (pregunta 8) y Sección 11 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb`, y en el TODO 5 de `lab_3_3_reinforce.py`.
* La red de valor `ValueNet` ($\hat{v}_w(s)$) actúa únicamente como referencia para centrar el retorno en la ventaja $\hat{A}_t = G_t - \hat{v}_w(S_t)$ y debe entrenarse exclusivamente mediante su propio error cuadrático medio `loss_v`. Si no aplicamos `.detach()` a las predicciones de `ValueNet` al calcular $\hat{A}_t$, la llamada a `loss_pi.backward()` enviaría gradientes espurios a los pesos $w$ del crítico, distorsionando sus estimaciones de valor.

### Pregunta 9: ¿Por qué conviene comparar varias semillas y evaluar el `score`, no solo la pérdida?

* **Dónde encontrarla**: Sección 21 (pregunta 9) y Sección 15 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb`, y en `snake_design.py`.
* A diferencia del aprendizaje supervisado, `loss_pi` no mide el progreso del agente porque la distribución de estados y retornos cambia en cada época (no estacionariedad). Además, el retorno acumulado cambia si modificas la función de recompensa; por ello, evaluar el `score` (manzanas comidas por partida) promediado sobre varias semillas aleatorias es la única métrica objetiva para comparar configuraciones.

### Pregunta 10: ¿Por qué completar `--check` no demuestra que Snake haya aprendido?

* **Dónde encontrarla**: Sección 21 (pregunta 10) y Sección 17 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb`, y en `self_check` dentro de `lab_3_3_reinforce.py`.
* Porque `--check` únicamente verifica contratos de programación en un paso aislado (dimensiones de tensores, tipos de datos, conservación del gradiente, ausencia de fugas al crítico y dirección de un paso con retorno positivo). Que el algoritmo esté libre de errores de código no garantiza que la representación del estado o los hiperparámetros permitan converger a una política exitosa en el entorno.

## Preguntas para el Informe en `lab_3_3_reinforce.py` (TODO 3 y TODO 5)

### Pregunta 11: En el Snake, ¿qué diferencia hay entre acabar por `terminated` (choque) y por `truncated` (demasiados pasos sin comer)? ¿Afecta a REINFORCE? ¿Y al baseline?

* **Dónde encontrarla**: Comentario guía del TODO 3 (`collect_episode`) en `lab_3_3_reinforce.py`.
* En `snake_env.py`, terminar por `terminated` (muro o cuerpo) penaliza con `reward = -1.0`, mientras que cortar por `truncated` al alcanzar `max_hunger` pasos sin comer entrega `reward = 0.0` (en recompensa *sparse*). Esto afecta a REINFORCE porque un agente que da vueltas hasta morir de hambre recibe un retorno $G_t = 0$, superior al $-1$ de chocar, lo que puede incentivarle a dilatar la partida sin arriesgarse a buscar manzanas. También afecta al *baseline* (`ValueNet`): al cortar la partida por tiempo sin hacer *bootstrapping* del valor futuro ($\gamma \hat{v}(S_T)$), se asume que el estado truncado vale $0$, introduciendo sesgo en la estimación del crítico.

### Pregunta 12: En el TODO 5 con baseline, ¿conviene normalizar $G_t$, la ventaja $\hat{A}_t$ o ninguno?

* **Dónde encontrarla**: Comentario guía del TODO 5 (`policy_loss`) en `lab_3_3_reinforce.py` y Sección 20 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb`.
* La decisión correcta es entrenar la red de valor (`loss_v`) contra los retornos $G_t$ **sin normalizar** y normalizar únicamente la ventaja $\hat{A}_t = G_t - \hat{v}_w(S_t)$ que multiplica a `log_probs` en `loss_pi`. Si normalizáramos $G_t$ antes de entrenar el crítico, `ValueNet` intentaría predecir objetivos cuya media y escala cambian en cada lote de episodios; en cambio, dejar que `ValueNet` aprenda la escala real de $G_t$ y estandarizar $\hat{A}_t$ al final mantiene estable el tamaño de paso del actor.

## Preguntas de Diseño de Observación y Recompensa (Sección 15 y `snake_design.py`)

### Pregunta 13: ¿Necesita el agente coordenadas absolutas o le basta información relativa a la cabeza?

* **Dónde encontrarla**: Sección 15 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb`, diapositiva «Diseño del problema» de la Unidad 3 y TODO 6 en `snake_design.py`.
* Le basta y le resulta mucho más útil la información relativa a la cabeza. Saber si la manzana está arriba o a la derecha respecto a `(hx, hy)` y si las casillas adyacentes a la cabeza están ocupadas permite que la política sea invariante a la traslación: la misma regla aprendida en una esquina del tablero sirve en el centro, acelerando drásticamente la generalización.

### Pregunta 14: ¿Cómo sabe el agente si el siguiente paso en cada dirección es mortal y si cambia la longitud del vector?

* **Dónde encontrarla**: Sección 15 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb` y TODO 6 en `snake_design.py`.
* Con la observación original no lo sabe directamente (tendría que deducir la geometría de su cuerpo a partir de las últimas 30 acciones). En nuestra observación personalizada (`SnakeObservation`), comprobamos para cada una de las 4 acciones en `MOVES` si la casilla vecina `(hx + dx, hy + dy)` se sale de `[0, grid_size)` o pertenece a `snake`, codificando 4 indicadores binarios de peligro inmediato. Así mantenemos un vector de dimensión fija (obligatorio para la capa `nn.Linear` de entrada) e independiente de cuánto mida la serpiente.

### Pregunta 15: ¿Qué tamaño de observación es razonable para una red pequeña y qué restricciones de escala tiene?

* **Dónde encontrarla**: Sección 15 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb`, diapositiva de diseño y `check_design` en `snake_design.py`.
* Para un perceptrón con dos capas ocultas de 64 neuronas y un presupuesto de 100 000 a 200 000 pasos, un vector compacto de entre 8 y 16 componentes con valores finitos escalados en `[-1.0, 1.0]` (`dtype=np.float32`) permite converger rápido sin sobreajustar. Además, por regla de la práctica, la observación solo debe describir el estado actual sin incluir algoritmos de búsqueda como BFS que le den la acción resuelta.

### Pregunta 16: ¿Basta con +1 / −1 o hace falta guiar la recompensa? ¿Qué comportamiento perverso (efecto cobra) puede aparecer?

* **Dónde encontrarla**: Sección 15 de `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE.ipynb`, clase grabada del profesor y TODO 7 en `snake_design.py`.
* Con una buena observación que indique peligros inmediatos y dirección de la manzana, la recompensa *sparse* (`+1` comer, `-1` chocar) suele ser suficiente y evita trampas. Si se diseña una recompensa densa mal calibrada (por ejemplo, premiar más acercarse que alejarse, o premiar por cada paso sobrevivido), aparece el «efecto cobra»: la serpiente aprende a bailar acercándose y alejándose de la manzana sin comerla para cosechar puntos infinitos, o a girar en círculos hasta agotar el temporizador de hambre.


## Comandos de validación tras cada fase

```bash
# 1. Validar contratos de TODO 1 a TODO 5 (formas, valores, gradientes, signo y detach)
python scripts/lab_3_3_reinforce.py --check

# 2. Comprobar que el entorno base del Snake funciona y ver la referencia aleatoria (~0,04 manzanas)
python scripts/snake_env.py

# 3. Validar que el algoritmo aprende en CartPole-v1 sin baseline (requisito obligatorio)
python scripts/lab_3_3_reinforce.py --env CartPole-v1 --seeds 0 --steps 50000

# 4. Validar CartPole-v1 activando el baseline del TODO 5
python scripts/lab_3_3_reinforce.py --env CartPole-v1 --baseline --seeds 0 --steps 50000

```