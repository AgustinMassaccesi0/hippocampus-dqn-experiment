# Hippocampus-RL

Experimento científico controlado de NeuroAI en Python/PyTorch que evalúa el impacto del **Experience Replay** —un mecanismo inspirado en la consolidación de memoria episódica del hipocampo— en un agente Deep Q-Network (DQN) sobre `CartPole-v1` (Gymnasium).

## 1. Hipótesis y Diseño Experimental

En aprendizaje por refuerzo en línea, las transiciones consecutivas `(s, a, r, s', done)` están fuertemente correlacionadas en el tiempo y la distribución de datos cambia junto con la política. Al entrenar una red neuronal paso a paso solo con la muestra más reciente, estas correlaciones provocan oscilaciones y olvido catastrófico.

- **Hipótesis:** incorporar un buffer circular de repetición de experiencias (`ReplayBuffer`) y muestrear mini-lotes aleatorios rompe la correlación temporal, aproxima el supuesto i.i.d. del descenso por gradiente y mejora la estabilidad y recompensa final del agente DQN.

| Variable | Agente A (`train_baseline.py`) | Agente B (`train_replay.py`) |
| --- | --- | --- |
| Entorno | `CartPole-v1` | `CartPole-v1` |
| Arquitectura | MLP `(128, 128)` con ReLU | MLP `(128, 128)` con ReLU |
| Función de pérdida | Smooth L1 (Huber) | Smooth L1 (Huber) |
| Red objetivo (`target_net`) | Actualización cada `target_update_freq` pasos | Actualización cada `target_update_freq` pasos |
| Memoria episódica | Ninguna (solo transición actual) | `ReplayBuffer` circular FIFO |
| Tamaño de lote efectivo | `1` (online puro) | `batch_size` (default `64`, sin reemplazo) |
| Política de exploración | Epsilon-greedy con decaimiento exponencial | Epsilon-greedy con decaimiento exponencial |

> **Nota metodológica sobre Gymnasium:** en `CartPole-v1`, el episodio finaliza cuando `terminated or truncated`, pero el indicador `done` enviado a la ecuación de Bellman usa únicamente `terminated` para no truncar artificialmente el valor futuro al alcanzar el límite de 500 pasos.

## 2. Estructura del Repositorio

```text
hippocampus-dqn-experiment/
├── README.md
├── requirements.txt
├── .gitignore
├── pyproject.toml
├── src/
│   ├── __init__.py
│   ├── model.py                # Red neuronal DQN en PyTorch (MLP configurable)
│   ├── replay_buffer.py        # Cola circular / Experience Replay Buffer
│   ├── agent.py                # Selección epsilon-greedy y actualización DQN
│   └── plotting.py             # Curvas de recompensa, media móvil y bandas de desvío
├── experiments/
│   ├── train_baseline.py       # Entrenamiento Agente A (sin Experience Replay)
│   ├── train_replay.py         # Entrenamiento Agente B (con Experience Replay)
│   └── render_demo.py          # Demo visual lado a lado (GIF) o en vivo (--live)
├── notebooks/
│   └── analysis.ipynb          # Comparativa visual A vs. B, estadísticas y conclusiones
├── tests/
│   └── test_replay_buffer.py   # Tests unitarios (capacidad, sampleo, tipos)
└── results/                    # Métricas CSV/JSON y gráficos PNG (pesos .pt ignorados)
```

## 3. Instalación (Python 3.10+, CPU-first)

### Crear y activar el entorno virtual

```bash
python -m venv .venv
```

- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Windows (CMD):**
  ```cmd
  .venv\Scripts\activate.bat
  ```

### Instalar dependencias

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> En Linux, si deseas instalar exclusivamente la variante CPU de PyTorch para reducir el tamaño de descarga, puedes anteponer `--index-url https://download.pytorch.org/whl/cpu` al instalar `torch`.

### Verificación rápida de `CartPole-v1` con acciones aleatorias

```bash
python -c "import gymnasium as gym; env = gym.make('CartPole-v1'); obs, _ = env.reset(seed=42); total = 0.0; done = False;
while not done:
    obs, r, term, trunc, _ = env.step(env.action_space.sample())
    total += r
    done = term or trunc
env.close()
print(f'Episodio aleatorio OK | recompensa total = {total:.1f}')"
```

## 4. Uso y Reproducibilidad

### Ejecutar tests unitarios

```bash
pytest -v
```

### Entrenamiento rápido (smoke test)

```bash
python experiments/train_baseline.py --episodes 15 --seed 42
python experiments/train_replay.py --episodes 15 --seed 42 --batch-size 64 --buffer-size 1000
```

### Experimento completo (una semilla o múltiples semillas)

Una semilla:

```bash
python experiments/train_baseline.py --episodes 300 --seed 42 --lr 1e-3 --gamma 0.99
python experiments/train_replay.py --episodes 300 --seed 42 --lr 1e-3 --gamma 0.99 --batch-size 64 --buffer-size 10000
```

Múltiples semillas (genera banda sombreada ±1 desvío estándar automáticamente):

```bash
python experiments/train_baseline.py --episodes 300 --seeds 42 43 44 --lr 1e-3 --gamma 0.99
python experiments/train_replay.py --episodes 300 --seeds 42 43 44 --lr 1e-3 --gamma 0.99 --batch-size 64 --buffer-size 10000
```

### Regenerar gráfico comparativo desde CLI

```bash
python -m src.plotting --baseline results/baseline_metrics.csv --replay results/replay_metrics.csv --output results/comparison_curves.png --window 20
```

### Generar demo visual (GIF lado a lado) o ver en vivo

```bash
# Genera results/agent_comparison.gif comparando ambos checkpoints con la misma semilla
python experiments/render_demo.py --seed 42

# Ejecuta primero Agente A y luego Agente B en una ventana gráfica en vivo
python experiments/render_demo.py --seed 42 --live
```

### Abrir el notebook de análisis

```bash
jupyter notebook notebooks/analysis.ipynb
```

### Argumentos principales (`argparse`)

Ambos scripts comparten `--seed`, `--seeds`, `--episodes`, `--lr`, `--gamma`, `--batch-size`, `--epsilon-start`, `--epsilon-end`, `--epsilon-decay`, `--target-update-freq`, `--hidden-dims`, `--output-dir`, `--window` y `--no-plot`.

- En `train_baseline.py`, `--batch-size` tiene valor por defecto `1`; si se pasa un valor distinto, se emite una advertencia y el agente entrena de forma online pura con la transición más reciente.
- En `train_replay.py`, se agregan `--buffer-size` (default `10000`) y `--min-replay-size` (default igual a `--batch-size`).

## 5. Resultados y Artefactos Generados

Cada corrida genera y actualiza en `results/`:

- `results/baseline_metrics.csv` y `results/baseline_metrics.json`: métricas por episodio (`episode`, `seed`, `reward`, `avg_loss`, `epsilon`, `steps`), configuración y resumen estadístico del Agente A.
- `results/replay_metrics.csv` y `results/replay_metrics.json`: métricas por episodio, configuración y resumen estadístico del Agente B.
- `results/comparison_curves.png`: comparación de recompensa (cruda + media móvil o media ± desvío estándar multi-semilla), pérdida TD promedio y curva de `epsilon`.
- `results/agent_comparison.gif`: animación lado a lado de ambos agentes entrenados jugando `CartPole-v1` con la misma semilla.
- `results/baseline_dqn.pt` y `results/replay_dqn.pt`: checkpoints de pesos en PyTorch (excluidos de Git por `.gitignore`).

### Corrida controlada registrada (`300 episodios × 3 semillas: 42, 43, 44`)

Comandos ejecutados:

```bash
python experiments/train_baseline.py --episodes 300 --seeds 42 43 44
python experiments/train_replay.py --episodes 300 --seeds 42 43 44 --batch-size 64 --buffer-size 10000
```

| Agente | Episodios totales | Recompensa media ± std | Mediana | Máximo | Últimos 50 ep. (media ± std) | Loss TD medio | Pasos totales |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agente A (Baseline sin Replay) | 900 | `18.68 ± 15.92` | `12.00` | `165.0` | `10.11 ± 2.39` | `1.6512` | `16815` |
| Agente B (Hippocampus con Replay) | 900 | `65.43 ± 46.17` | `57.00` | `260.0` | `76.36 ± 45.06` | `0.3651` | `58886` |

Desglose por semilla:

| Agente | Semilla | Recompensa media ± std | Mediana | Máximo | Últimos 50 ep. (media ± std) | Loss TD medio | Pasos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agente A | 42 | `19.20 ± 17.55` | `12.00` | `146.0` | `9.90 ± 1.06` | `1.9229` | `5759` |
| Agente A | 43 | `18.09 ± 16.06` | `12.00` | `165.0` | `10.52 ± 3.81` | `1.4443` | `5428` |
| Agente A | 44 | `18.76 ± 13.94` | `12.00` | `78.0` | `9.90 ± 1.10` | `1.5865` | `5628` |
| Agente B | 42 | `70.08 ± 49.74` | `53.50` | `245.0` | `110.40 ± 39.94` | `0.2803` | `21023` |
| Agente B | 43 | `63.99 ± 37.20` | `68.00` | `179.0` | `77.04 ± 35.07` | `0.4530` | `19198` |
| Agente B | 44 | `62.22 ± 50.05` | `48.50` | `260.0` | `41.64 ± 30.02` | `0.3620` | `18665` |

![Comparativa Hippocampus-RL](results/comparison_curves.png)

#### Demo visual en `CartPole-v1` (misma semilla de evaluación, `seed=42`)

![Demo visual Agente A vs Agente B](results/agent_comparison.gif)

**Interpretación:** en las tres semillas evaluadas, el Agente A (sin replay) colapsa progresivamente hacia recompensas de `~10` en los últimos 50 episodios mientras su pérdida TD media crece por encima de `3.0` (`1.6512` global), consistente con inestabilidad por actualizaciones correlacionadas. El Agente B (con `ReplayBuffer`) mantiene una pérdida TD aproximadamente `4.5×` menor y más estable (`0.3651`), logrando `3.5×` más recompensa media global (`65.43` vs. `18.68`) y `7.5×` más en el tramo final (`76.36` vs. `10.11`). Con esta configuración de hiperparámetros por defecto y 300 episodios, el Agente B aún no alcanza el umbral de referencia de `475` en `CartPole-v1` y exhibe variabilidad entre semillas en el tramo final (`41.64` a `110.40`).

## 6. Limitaciones y Trabajo Futuro

- **Muestreo uniforme:** el `ReplayBuffer` implementado muestrea uniformemente; no incorpora *Prioritized Experience Replay* (PER) basado en error TD.
- **Un único entorno:** `CartPole-v1` es un entorno de baja dimensión con recompensas densas; los beneficios relativos del replay pueden variar en tareas con recompensas dispersas o alta dimensionalidad visual.
- **Variante DQN clásica:** ambos agentes usan DQN estándar con red objetivo periódica, sin *Double DQN*, *Dueling DQN* ni *n-step returns*.
- **Comparación de costo por paso:** el Agente B procesa un mini-lote de tamaño `batch_size` por actualización frente a 1 transición en el Agente A, lo cual incrementa el cómputo por paso a cambio de menor varianza estadística.
