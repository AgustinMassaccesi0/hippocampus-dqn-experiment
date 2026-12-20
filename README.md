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

### Corrida controlada registrada (`350 episodios × 3 semillas: 42, 43, 44`)

Comandos ejecutados (ambos scripts guardan el mejor checkpoint por media móvil `MM-20`):

```bash
python experiments/train_baseline.py --episodes 350 --seeds 42 43 44 --lr 5e-4 --epsilon-decay 0.985 --target-update-freq 200
python experiments/train_replay.py --episodes 350 --seeds 42 43 44 --lr 5e-4 --epsilon-decay 0.985 --target-update-freq 200 --batch-size 64 --buffer-size 20000
```

| Agente | Episodios totales | Recompensa media ± std | Mediana | Máximo | Últimos 50 ep. (media ± std) | Loss TD medio | Pasos totales |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agente A (Baseline sin Replay) | 1050 | `15.62 ± 12.21` | `11.00` | `107.0` | `11.11 ± 7.90` | `1.2663` | `16405` |
| Agente B (Hippocampus con Replay) | 1050 | `194.56 ± 165.38` | `144.00` | `500.0` | `309.02 ± 189.56` | `0.2485` | `204286` |

Desglose por semilla:

| Agente | Semilla | Recompensa media ± std | Mediana | Máximo | Últimos 50 ep. (media ± std) | Loss TD medio | Pasos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agente A | 42 | `15.55 ± 12.26` | `11.00` | `107.0` | `9.88 ± 2.35` | `1.1557` | `5444` |
| Agente A | 43 | `15.16 ± 10.94` | `10.00` | `79.0` | `10.14 ± 4.66` | `1.2670` | `5307` |
| Agente A | 44 | `16.15 ± 13.29` | `11.00` | `104.0` | `13.32 ± 12.36` | `1.3764` | `5654` |
| Agente B | 42 | `130.72 ± 71.56` | `141.00` | `500.0` | `140.90 ± 108.10` | `0.1989` | `45752` |
| Agente B | 43 | `329.03 ± 184.52` | `400.00` | `500.0` | `462.72 ± 115.14` | `0.1100` | `115160` |
| Agente B | 44 | `123.93 ± 125.43` | `106.00` | `500.0` | `323.44 ± 175.38` | `0.4367` | `43374` |

Checkpoints guardados (mejor media móvil `MM-20` entre las 3 semillas):
- `results/baseline_dqn.pt`: mejor `MM-20 = 47.25` (semilla `44`).
- `results/replay_dqn.pt`: mejor `MM-20 = 500.00` (semilla `43`).

![Comparativa Hippocampus-RL](results/comparison_curves.png)

#### Demo visual en `CartPole-v1` (telemetría en vivo, `seed=42`, velocidad real `1×`)

Mientras el Agente B equilibra el péndulo durante los `500/500` pasos en un solo intento (`¡RESUELTO!`), el Agente A encadena `8` intentos consecutivos (`media 15.6 pasos`, `máx 19`) dejando ver la **caída física completa por gravedad hasta ~90°** (con el conteo oficial de pasos congelado al superar `±12°`), el motivo de cada caída y la telemetría de ángulo, posición y acción en cada cuadro.

![Demo visual Agente A vs Agente B](results/agent_comparison.gif)

**Interpretación:** en las tres semillas evaluadas, el Agente A (sin replay) colapsa progresivamente hacia recompensas de `~11` en los últimos 50 episodios mientras su pérdida TD media escala por encima de `2.4` (`1.2663` global), consistente con inestabilidad por actualizaciones correlacionadas. El Agente B (con `ReplayBuffer`) mantiene una pérdida TD aproximadamente `5.1×` menor y estable (`0.2485`), logrando `12.5×` más recompensa media global (`194.56` vs. `15.62`) y `27.8×` más en el tramo final (`309.02` vs. `11.11`). Las tres semillas del Agente B alcanzan el máximo de `500` pasos en algún episodio (con variabilidad entre semillas en los últimos 50 episodios: `140.90` a `462.72`), y su mejor checkpoint alcanza una media móvil `MM-20 = 500.00`, superando el umbral de referencia de `475` en `CartPole-v1`.

## 6. Limitaciones y Trabajo Futuro

- **Muestreo uniforme:** el `ReplayBuffer` implementado muestrea uniformemente; no incorpora *Prioritized Experience Replay* (PER) basado en error TD.
- **Un único entorno:** `CartPole-v1` es un entorno de baja dimensión con recompensas densas; los beneficios relativos del replay pueden variar en tareas con recompensas dispersas o alta dimensionalidad visual.
- **Variante DQN clásica:** ambos agentes usan DQN estándar con red objetivo periódica, sin *Double DQN*, *Dueling DQN* ni *n-step returns*.
- **Comparación de costo por paso:** el Agente B procesa un mini-lote de tamaño `batch_size` por actualización frente a 1 transición en el Agente A, lo cual incrementa el cómputo por paso a cambio de menor varianza estadística.
