"""Diseño del problema del Snake: observación y recompensa  (parte de la entrega).

Aquí decidís QUÉ ve el agente y QUÉ se le premia. El mismo diseño lo usan vuestro
REINFORCE (lab_3_3_reinforce.py) y las referencias de SB3 (lab_3_3_referencia_sb3.py),
así que la comparación entre algoritmos es justa.

    TODO 6  SnakeObservation   una observación mejor que la "original"
    TODO 7  SnakeReward        una recompensa propia (opcional pero valorada)

Uso desde los scripts:   --obs original|custom   --reward sparse|distance|custom

Para medir el rendimiento NO se usa el retorno (depende de la recompensa que elijáis),
sino el número de manzanas por partida (info["score"]): así se pueden comparar diseños.
"""
from __future__ import annotations
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import snake_env  # noqa: F401  (registra DeustoSnake-v0)
from snake_env import ENV_ID, MOVES


# =========================================================================== TODO 6
class SnakeObservation(gym.ObservationWrapper):
    """Observación diseñada por vosotros.

    Tenéis acceso al estado completo en self.env.unwrapped:
        snake (lista de (x, y), cabeza primero) · apple (x, y) · direction (0–3)
        grid_size · steps_since_apple
    y a la tabla MOVES (acción -> desplazamiento).

    Preguntas para guiar el diseño (justificadlas en el informe):
      - ¿Necesita el agente coordenadas absolutas o le basta información relativa a la cabeza?
      - ¿Cómo sabe si el siguiente paso en cada dirección es mortal?
      - ¿Qué tamaño de observación es razonable para una red pequeña?
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        # TODO 6: definid self.observation_space (spaces.Box con low, high, shape y dtype=np.float32).
        # raise NotImplementedError("TODO 6: define el espacio de observación")
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(20,), dtype=np.float32
        )

    def _flood_fill(self, start: tuple[int, int], body: set[tuple[int, int]],tail: tuple[int, int], grid_size: int) -> tuple[int, bool]:
        if not (0 <= start[0] < grid_size and 0 <= start[1] < grid_size) or start in body:
            return 0, False

        visited = {start}
        queue = deque([start])

        while queue:
            cx, cy = queue.popleft()              
            for dx, dy in MOVES.values():
                nx, ny = cx + dx, cy + dy

                
                if 0 <= nx < grid_size and 0 <= ny < grid_size:
                    pos = (nx, ny)
                    
                    if pos not in body and pos not in visited:
                        visited.add(pos)
                        queue.append(pos)

        return len(visited), (tail in visited)

    def observation(self, obs: np.ndarray) -> np.ndarray:
        # TODO 6: construid la observación a partir de self.env.unwrapped (ignorad `obs` si queréis).
        # raise NotImplementedError("TODO 6: construye la observación")
        u = self.env.unwrapped
        n = float(u.grid_size)
        hx, hy = u.snake[0]
        ax, ay = u.apple
        tail = u.snake[-1]
        
        # 1. Posición relativa de la manzana (distancia normalizada y signo)
        dx_norm = (ax - hx) / n
        dy_norm = (ay - hy) / n
        dx_sign = float(np.sign(ax - hx))
        dy_sign = float(np.sign(ay - hy))

        # 2. Peligro inmediato en las 4 acciones posibles (pared o cuerpo)
        # Se excluye el último segmento (u.snake[:-1]) porque la cola avanza al moverse
        body = set(u.snake[:-1])
        free_cells = max(1, u.grid_size * u.grid_size - len(body))

        dangers = []
        area_ratios = []
        can_reach_tail = []
        for a in range(4):
            mx, my = MOVES[a]
            nx, ny = hx + mx, hy + my
            out_of_bounds = not (0 <= nx < u.grid_size and 0 <= ny < u.grid_size)
            hit_body = (nx, ny) in body
            dangers.append(1.0 if (out_of_bounds or hit_body) else 0.0)

            area, reaches_tail = self._flood_fill((nx, ny), body, tail, u.grid_size)
            area_ratios.append(min(1.0, area / free_cells))
            can_reach_tail.append(1.0 if reaches_tail else 0.0)

        # 3. Dirección actual de la serpiente (one-hot de 4 posiciones)
        current_dir = [1.0 if u.direction == a else 0.0 for a in range(4)]

        features = [dx_norm, dy_norm, dx_sign, dy_sign] + dangers + current_dir + area_ratios + can_reach_tail
        return np.array(features, dtype=np.float32)


# =========================================================================== TODO 7
class SnakeReward(gym.Wrapper):
    """Recompensa diseñada por vosotros (se aplica sobre la recompensa "sparse").

    Recordad la U2 (diseño de recompensas, efecto cobra): el agente maximizará
    exactamente lo que premiéis, aunque no sea lo que queríais.
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        # TODO 7: modificad `reward` usando el estado de self.env.unwrapped e `info`.
        u = self.env.unwrapped
        old_dist = u._apple_distance()

        obs, reward, terminated, truncated, info = self.env.step(action)
        dx, dy = MOVES[action]
        hx, hy = u.snake[0]
        head = (hx + dx, hy + dy)

        ate = head == u._apple_distance()
        
        if terminated:
            if len(u.snake) == u.grid_size * u.grid_size:
                reward = 2.0
            else:
                reward = -1.0
        elif truncated:
            reward = -0.5
        else:
            new_dist = u._apple_distance()
            if new_dist < old_dist:
                reward = 0.1
            else:
                reward = -0.015

        if ate:
            reward += 100.0

        return obs, float(reward), terminated, truncated, info

# =========================================================================== (hecho)
def make_snake_env(obs: str = "original", reward: str = "sparse", grid_size: int = 12,
                   render_mode: str | None = None) -> gym.Env:
    """Crea el Snake con el diseño elegido."""
    base_reward = reward if reward in ("sparse", "distance") else "sparse"
    env = gym.make(ENV_ID, grid_size=grid_size, reward_mode=base_reward, render_mode=render_mode)
    if obs == "custom":
        env = SnakeObservation(env)
    elif obs != "original":
        raise ValueError("obs debe ser 'original' o 'custom'")
    if reward == "custom":
        env = SnakeReward(env)
    elif reward not in ("sparse", "distance"):
        raise ValueError("reward debe ser 'sparse', 'distance' o 'custom'")
    return env


def evaluate_snake(act, env: gym.Env, n_episodes: int, seed: int) -> tuple[list[float], list[int]]:
    """Juega n partidas con act(obs) -> acción. Devuelve (retornos, manzanas por partida)."""
    returns, scores = [], []
    for i in range(n_episodes):
        obs, info = env.reset(seed=seed + i)
        done, ret = False, 0.0
        while not done:
            obs, r, term, trunc, info = env.step(act(obs))
            ret += float(r)
            done = term or trunc
        returns.append(ret)
        scores.append(int(info["score"]))
    return returns, scores


def snake_eval_callback(eval_env: gym.Env, out_dir, eval_every: int, n_episodes: int, seed: int):
    """Callback de SB3 que evalúa en manzanas por partida y guarda evaluations.npz
    con el mismo formato que lab_3_3_reinforce.py (results = retornos, scores = manzanas)."""
    from stable_baselines3.common.callbacks import BaseCallback

    from common3 import save_evaluations

    class SnakeEval(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_eval = 0
            self.t, self.r, self.s = [], [], []

        def _evaluate(self):
            act = lambda o: int(self.model.predict(o, deterministic=True)[0])
            rets, scores = evaluate_snake(act, eval_env, n_episodes, seed)
            self.t.append(self.num_timesteps); self.r.append(rets); self.s.append(scores)
            save_evaluations(out_dir, self.t, self.r, scores=self.s)
            self.logger.record("eval/mean_score", float(np.mean(scores)))
            self.logger.record("eval/mean_reward", float(np.mean(rets)))

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_eval:
                self._evaluate()
                self.next_eval += eval_every
            return True

        def _on_training_end(self) -> None:
            self._evaluate()

    return SnakeEval()


def check_design(obs: str, reward: str, grid_size: int = 12) -> None:
    """Comprobación rápida de un diseño: formas, límites y una partida aleatoria."""
    env = make_snake_env(obs, reward, grid_size)
    o, _ = env.reset(seed=0)
    assert isinstance(env.observation_space, spaces.Box), "la observación debe ser un spaces.Box"
    assert o.dtype == np.float32, f"la observación debe ser float32, no {o.dtype}"
    assert o.shape == env.observation_space.shape, f"forma {o.shape} ≠ observation_space {env.observation_space.shape}"
    done, steps = False, 0
    while not done:
        o, r, term, trunc, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(o), f"observación fuera de observation_space: {o}"
        assert np.isfinite(r), "recompensa no finita"
        done, steps = term or trunc, steps + 1
    print(f"  [OK] diseño obs={obs}, reward={reward}: observación de tamaño {o.shape[0]}, partida de {steps} pasos")
