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


### TODO 6: Diseño de la observación personalizada (SnakeObservation)

* **Cómo se identificó qué hacer**: analizando la clase `SnakeObservation(gym.ObservationWrapper)` y la función `check_design` en `snake_design.py`, que verifica que `self.observation_space` sea un `spaces.Box` en `np.float32` y que todos los vectores generados durante una partida respeten su forma y límites `[-1.0, 1.0]`.
* **Qué se tenía que hacer**: sustituir la observación original de 35 variables (que incluía coordenadas absolutas y el historial de las últimas 30 acciones) por un vector numérico compacto de dimensión fija que describa el estado a partir de `self.env.unwrapped` sin usar búsquedas como BFS.
* **De dónde se apoyó**: Sección 15 del cuaderno `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE`, diapositiva «Diseño del problema» de la Unidad 3 y métodos `_obs()` y `step()` de `snake_env.py`.
* **Cómo se pensó la solución**: se diseñó un vector de 12 características normalizadas en `[-1.0, 1.0]` compuesto por tres bloques: posición relativa de la manzana respecto a la cabeza (2 distancias normalizadas y 2 signos direccionales), detección binaria de peligro mortal inmediato en las 4 direcciones de `MOVES` (comprobando límites del tablero y colisión con `u.snake[:-1]`) y dirección actual del movimiento codificada en *one-hot* (4 valores).

```python
class SnakeObservation(gym.ObservationWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(12,), dtype=np.float32
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        u = self.env.unwrapped
        n = float(u.grid_size)
        hx, hy = u.snake[0]
        ax, ay = u.apple

        dx_norm = (ax - hx) / n
        dy_norm = (ay - hy) / n
        dx_sign = float(np.sign(ax - hx))
        dy_sign = float(np.sign(ay - hy))

        body = set(u.snake[:-1])
        dangers = []
        for a in range(4):
            mx, my = MOVES[a]
            nx, ny = hx + mx, hy + my
            out_of_bounds = not (0 <= nx < u.grid_size and 0 <= ny < u.grid_size)
            hit_body = (nx, ny) in body
            dangers.append(1.0 if (out_of_bounds or hit_body) else 0.0)

        current_dir = [1.0 if u.direction == a else 0.0 for a in range(4)]

        features = [dx_norm, dy_norm, dx_sign, dy_sign] + dangers + current_dir
        return np.array(features, dtype=np.float32)

```


### TODO 7: Diseño de la recompensa personalizada (SnakeReward)

* **Cómo se identificó qué hacer**: revisando la clase `SnakeReward(gym.Wrapper)` en `snake_design.py` (que envuelve al entorno en modo `"sparse"`) y la comprobación de valores finitos (`np.isfinite(r)`) dentro de `check_design`.
* **Qué se tenía que hacer**: modificar la señal `reward` devuelta por `self.env.step(action)` para guiar el aprendizaje de la serpiente sin inducir comportamientos perversos (efecto cobra) ni alterar la métrica de evaluación (`info["score"]`).
* **De dónde se apoyó**: Sección 15 del cuaderno `Preparacion_Lab_3_3_PyTorch_Gymnasium_REINFORCE`, explicación del profesor sobre el truncamiento por hambre y lógica de distancias Manhattan (`_apple_distance()`) en `snake_env.py`.
* **Cómo se pensó la solución**: en el modo `"sparse"` original, morir de hambre (`truncated`) da `0.0` frente al `-1.0` de chocar (`terminated`), lo que puede incentivar a girar en círculos para no morir; y en el modo `"distance"`, el premio simétrico `±0.1` permite cosechar recompensa neta positiva oscilando cerca de la manzana con $\gamma = 0.99$. Se resolvió penalizando el truncamiento por hambre con `-0.5`, manteniendo `+1.0` al comer y `-1.0` al chocar, y aplicando un *shaping* suave y asimétrico (`+0.01` al acercarse, `-0.015` al alejarse) que penaliza cualquier oscilación en bucle.

```python
class SnakeReward(gym.Wrapper):
    def step(self, action):
        u = self.env.unwrapped
        old_dist = u._apple_distance()

        obs, reward, terminated, truncated, info = self.env.step(action)

        if terminated:
            if len(u.snake) == u.grid_size * u.grid_size:
                reward = 2.0
            else:
                reward = -1.0
        elif truncated:
            reward = -0.5
        elif reward > 0.0:
            reward = 1.0
        else:
            new_dist = u._apple_distance()
            if new_dist < old_dist:
                reward = 0.01
            else:
                reward = -0.015

        return obs, float(reward), terminated, truncated, info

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


## Diario de Iteraciones Experimentales

### Protocolo experimental seguido
1. **Regla de una sola variable**: cada iteración modifica un único elemento respecto a la iteración de referencia anterior para aislar su efecto causal.
2. **Exploración barata**: las iteraciones de búsqueda (`it01` a `it06`) se ejecutan con 2 semillas (`--seeds 0,1`) y 100.000 pasos (`--steps 100000`).
3. **Confirmación cara**: las configuraciones finales seleccionadas y las referencias de Stable-Baselines3 (`A2C` y `PPO`) se evalúan con 5 semillas (`--seeds 0-4`) y 200.000 pasos (`--steps 200000`).

### Validación previa del algoritmo
* **Autocomprobación (`--check`)**: Superados todos los contratos de formas, retornos descontados, conservación de gradiente, signo de la pérdida, aislamiento del crítico (`detach`) y envoltorios de diseño.
* **Validación en `CartPole-v1` (50.000 pasos, semilla 0)**: El retorno medio sube de `9,40` (paso 0) al máximo del entorno de `500,00` (paso 25.368) y cierra en `376,60` (paso 50.250) en 23 s, confirmando que el algoritmo REINFORCE base aprende correctamente.

### Tabla resumen de resultados (`diario.py`)
*(Sustituir por la tabla generada con `python scripts/diario.py logs/lab_3_3 --out docs/tabla_diario.md`)*

| Iteración | Algoritmo | Obs | Recompensa | Semillas | Pasos | Manzanas | IC 95 % | IQM | Pared | Cuerpo | Hambre | Cambia respecto a la anterior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| it01_original | REINFORCE | original | sparse | 2 | 100.115 | 0,11 | [0,10, 0,12] | 0,11 | — | — | — | punto de partida |
| it02_baseline | REINFORCE + baseline | original | sparse | 2 | 100.015 | 0,05 | [0,02, 0,08] | 0,05 | — | — | — | baseline |
| it03_obs_custom | REINFORCE + baseline | custom | sparse | 2 | 100.240 | 12,26 | [10,68, 13,83] | 12,26 | — | — | — | obs |
| it04_rew_distance | REINFORCE + baseline | custom | distance | 2 | 100.288 | 10,71 | [10,17, 11,25] | 10,71 | — | — | — | recompensa |
| it05_rew_custom | REINFORCE + baseline | custom | custom | 2 | 100.261 | 1,23 | [1,07, 1,38] | 1,23 | — | — | — | recompensa |
| it06_batch16 | REINFORCE + baseline | custom | sparse | 2 | 100.109 | 11,15 | [9,92, 12,38] | 11,15 | — | — | — | recompensa, partidas por lote |

---

### Fichas de las iteraciones de exploración (2 semillas, 100.000 pasos)

### Iteración 1 (`it01_original`) — Punto de partida con observación original
* **Hipótesis**: Con el vector original de 35 variables (coordenadas absolutas de la cabeza, distancia a la manzana, longitud y las últimas 30 acciones) y REINFORCE sin *baseline*, una red MLP de 64 neuronas no podrá deducir la ubicación de las paredes ni la geometría de su propio cuerpo, estancándose cerca de cero manzanas.
* **Cambio**: Configuración inicial base (`--obs original --reward sparse --seeds 0,1 --steps 100000 --tag it01_original`).
* **Predicción**: Superará ligeramente la política aleatoria (0,04 manzanas), pero quedará por debajo de 0,5–1,0 manzanas por partida con muertes prematuras por choque.
* **Resultado**: Media de **0,11 manzanas** (`IC 95 %: [0,10, 0,12]`, `IQM: 0,11`), cerrando la semilla 0 en `0,20` manzanas (retorno `-0,80`) y la semilla 1 en `0,15` manzanas (retorno `-0,85`). Al inspeccionar la política con `--watch`, consigue `[0, 0, 0]` manzanas porque avanza en línea recta sin percibir los bordes ni evitar girar en sentido contrario contra su propio cuello.
* **Decisión**: Se establece `0,11` manzanas como línea base y se pasa a la Iteración 2 introduciendo únicamente la red de valor (`--baseline`) para comprobar si reducir la varianza del gradiente mejora el aprendizaje o si el cuello de botella real es la observación `original`.

#### Iteración 2 (`it02_baseline`) — Incorporación de la red crítica (`--baseline`)
* **Hipótesis**: Restar el valor estimado $\hat{v}_w(S_t)$ para calcular la ventaja $\hat{A}_t = G_t - \hat{v}_w(S_t)$ centrará las actualizaciones del actor y reducirá la varianza entre episodios, aunque el techo de rendimiento seguirá bloqueado por la observación `original`[cite: 2, 9].
* **Cambio**: Activar `--baseline` manteniendo `--obs original --reward sparse`[cite: 2, 4].
* **Predicción**: Sin cambios significativos en el número de manzanas comidas (seguirá por debajo de 0,5 manzanas), ya que la red crítica tampoco dispone de características que indiquen colisiones inmediatas.
* **Resultado**: Media de **0,05 manzanas** (`IC 95 %: [0,02, 0,08]`, `IQM: 0,05`), obteniendo `0,10` manzanas al final de la semilla 0 y `0,00` en la semilla 1 (`[0, 0, 0]` al visualizar con `--watch`). Queda demostrado empíricamente que el cuello de botella no es la varianza del gradiente de política, sino la representación del estado (`original`).
* **Decisión**: Se mantiene `--baseline` activo para conservar la arquitectura actor-crítico y en la Iteración 3 se modifica únicamente la observación (`--obs custom`) para evaluar el impacto de nuestro vector de 12 características.

#### Iteración 3 (`it03_obs_custom`) — Observación relativa con detección de peligros (`--obs custom`)
* **Hipótesis**: Reemplazar las 35 variables originales por las 12 características de `SnakeObservation` (distancia y signo relativo a la manzana, peligro mortal inmediato en las 4 direcciones y orientación actual en *one-hot*) permitirá al agente esquivar paredes y su propio cuerpo de inmediato y generalizar su política en cualquier zona del tablero.
* **Cambio**: Cambiar `--obs original` a `--obs custom` manteniendo `--baseline` y `--reward sparse`.
* **Predicción**: Salto pronunciado en el número de manzanas por partida, pasando de ~0,05–0,11 a superar las 6–10 manzanas en 100.000 pasos.
* **Resultado**: Media de **12,26 manzanas** (`IC 95 %: [10,68, 13,83]`, `IQM: 12,26`). La semilla 0 alcanza un pico de `11,25` manzanas a los 50.085 pasos (cerrando en `10,15`) y la semilla 1 alcanza `14,10` a los 50.294 pasos (cerrando en `13,75`). En la prueba visual con `--watch` logra `[10, 11, 15]` manzanas, desplazándose directamente hacia la manzana y esquivando bordes, muriendo únicamente cuando su longitud (~14–18 casillas) genera autoencierros de más de un paso de profundidad.
* **Decisión**: Se confirma la hipótesis y se fija `--obs custom` junto con `--baseline` como nueva base. En la Iteración 4 se pasa a estudiar el efecto de la función de recompensa probando `--reward distance`.

#### Iteración 4 (`it04_rew_distance`) — Recompensa densa por distancia (`--reward distance`)
* **Hipótesis**: Añadir el *shaping* por defecto (`+0,1` al acercarse y `-0,1` al alejarse) acelerará el aprendizaje en los primeros episodios, pero al tener una magnitud elevada (`0,1` es el 10 % del valor de una manzana) penalizará en exceso los rodeos necesarios cuando la serpiente es larga, reduciendo su puntuación final respecto a `sparse`.
* **Cambio**: Cambiar `--reward sparse` a `--reward distance` manteniendo `--obs custom` y `--baseline`.
* **Predicción**: Subida muy rápida en la evaluación de los 25.000 pasos, seguida de un estancamiento prematuro por debajo de las 12,26 manzanas de `it03_obs_custom`.
* **Resultado**: Media de **10,71 manzanas** (`IC 95 %: [10,17, 11,25]`, `IQM: 10,71`). En el paso 25.000 duplica la velocidad de aprendizaje de `sparse` (llegando a `8,90` y `12,80` manzanas en las semillas 0 y 1), pero a partir de ahí se estanca e incluso retrocede en la semilla 1 (`11,80` al final), obteniendo `[7, 3, 10]` en `--watch` por precipitarse en línea recta hacia la manzana sin rodear su cuerpo.
* **Decisión**: Se descarta `--reward distance` por degradar la media final en 1,55 manzanas y se pasa a la Iteración 5 para evaluar nuestra recompensa personalizada (`--reward custom`), que reduce la escala del *shaping* diez veces (`+0,01` / `-0,015`) para conservar la guía inicial sin impedir rodeos.

#### Iteración 5 (`it05_rew_custom`) — Recompensa propia asimétrica y penalización por hambre (`--reward custom`)
* **Hipótesis**: Penalizar el truncamiento por hambre con `-0,5` y aplicar un *shaping* suave pero asimétrico (`+0,01` al acercarse, `-0,015` al alejarse) evitará que el agente oscile en bucle o dilate las partidas sin comer.
* **Cambio**: Cambiar `--reward distance` a `--reward custom` manteniendo `--obs custom` y `--baseline`.
* **Predicción**: Eliminación de partidas agotadas por hambre y mejora sobre las `10,71` manzanas de `distance`.
* **Resultado**: Caída drástica a una media de **1,23 manzanas** (`IC 95 %: [1,07, 1,38]`, `IQM: 1,23`, y `[2, 1, 4]` en `--watch`). Los registros revelan la causa matemática: en la semilla 0, al pasar de `0,00` manzanas (paso 0) a `0,50` manzanas (paso 25.053), el retorno medio cae de `-1,02` a **`-2,03`**. Al acumular `-0,015` en cada paso de rodeo más `-0,5` por hambre, sobrevivir muchos pasos explorando el tablero reporta un retorno acumulado más negativo (`-2,03`) que chocar inmediatamente al inicio (`-1,02`), penalizando la supervivencia.
* **Decisión**: Se refuta la hipótesis de penalizar la supervivencia/hambre. Dado que la recompensa `sparse` (`it03_obs_custom`, `12,26` manzanas) demostró ser superior tanto a `distance` (`10,71`) como a `custom` (`1,23`), se establece `sparse` como la mejor función de recompensa del estudio.

#### Iteración 6 (`it06_batch16`) — Aumento del tamaño de lote (`--batch-episodes 16`)
* **Hipótesis**: Tomando como referencia la mejor configuración hasta el momento (`it03_obs_custom`: `--obs custom --reward sparse --baseline`), aumentar `--batch-episodes` de 8 a 16 promediará el gradiente sobre el doble de partidas por actualización, reduciendo la varianza entre semillas, aunque realizará la mitad de pasos de optimización en 100.000 pasos.
* **Cambio**: Cambiar `--batch-episodes 8` a `--batch-episodes 16` respecto a `it03_obs_custom` (en la tabla secuencial de `diario.py` figura además `recompensa` al haberse revertido la recompensa `custom` descartada en `it05_rew_custom`).
* **Predicción**: Menor dispersión entre semillas (intervalo de confianza más estrecho), pero ascenso más lento hacia la meseta por el menor número de actualizaciones de gradiente.
* **Resultado**: Media de **11,15 manzanas** (`IC 95 %: [9,92, 12,38]`, `IQM: 11,15`, y `[13, 7, 15]` en `--watch`). Aunque a los 100.000 pasos alcanza prácticamente el mismo nivel final que el lote de 8 (`10,40` en semilla 0 y `13,50` en semilla 1) y reduce la anchura del IC 95 % de `3,15` a `2,46` manzanas, a los 50.000 pasos todavía va por detrás (`9,65` y `12,00` frente a `11,25` y `14,10` en `it03_obs_custom`) por haber ejecutado la mitad de pasos de Adam.
* **Decisión**: Se mantiene `--batch-episodes 8` (configuración de `it03_obs_custom`, con **12,26 manzanas**) como configuración ganadora de la fase de exploración por ofrecer mejor velocidad de convergencia en pasos de entorno.

---

### Confirmación final (5 semillas, 200.000 pasos) y comparación con SB3
* **REINFORCE final sin baseline (`confirm_reinforce_custom`)**: `<completar>` manzanas (IC 95 %: `<completar>`, IQM: `<completar>`).
* **REINFORCE final con baseline (`confirm_baseline_custom`)**: `<completar>` manzanas (IC 95 %: `<completar>`, IQM: `<completar>`).
* **Referencia SB3 A2C (`a2c_custom_sparse`)**: `<completar>` manzanas (IC 95 %: `<completar>`, IQM: `<completar>`).
* **Referencia SB3 PPO (`ppo_custom_sparse`)**: `<completar>` manzanas (IC 95 %: `<completar>`, IQM: `<completar>`).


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

# --- FASE 1: EXPLORACIÓN BARATA (2 semillas, 100.000 pasos) ---
python scripts/lab_3_3_reinforce.py --obs original --reward sparse --seeds 0,1 --steps 100000 --tag it01_original
python scripts/lab_3_3_reinforce.py --obs original --reward sparse --baseline --seeds 0,1 --steps 100000 --tag it02_baseline
python scripts/lab_3_3_reinforce.py --obs custom --reward sparse --baseline --seeds 0,1 --steps 100000 --tag it03_obs_custom
python scripts/lab_3_3_reinforce.py --obs custom --reward distance --baseline --seeds 0,1 --steps 100000 --tag it04_rew_distance
python scripts/lab_3_3_reinforce.py --obs custom --reward custom --baseline --seeds 0,1 --steps 100000 --tag it05_rew_custom
python scripts/lab_3_3_reinforce.py --obs custom --reward custom --baseline --batch-episodes 16 --seeds 0,1 --steps 100000 --tag it06_batch16

# Generar la tabla de las 6 iteraciones para pegar en DIARIO.md
python scripts/diario.py logs/lab_3_3 --configs it01_original,it02_baseline,it03_obs_custom,it04_rew_distance,it05_rew_custom,it06_batch16 --out docs/tabla_exploracion.md

# --- FASE 2: CONFIRMACIÓN CARA (5 semillas, 200.000 pasos) ---
python scripts/lab_3_3_reinforce.py --obs custom --reward sparse --seeds 0-4 --steps 200000 --tag confirm_reinforce
python scripts/lab_3_3_reinforce.py --obs custom --reward sparse --baseline --seeds 0-4 --steps 200000 --tag confirm_baseline
python scripts/lab_3_3_referencia_sb3.py --obs custom --reward sparse --seeds 0-4 --steps 200000

# Generar gráfica comparativa final y tabla de confirmación
python scripts/plot_results.py logs/lab_3_3 --configs confirm_reinforce,confirm_baseline,a2c_custom_sparse,ppo_custom_sparse --metric score --out docs/comparativa_final.png

```