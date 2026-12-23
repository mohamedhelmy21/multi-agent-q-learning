# Multi-Agent Q-Learning Simulation

Q-learning written from scratch in Python. Agents learn to cross a 10x10 grid with obstacles, and the project tests whether **four agents learn faster by sharing one Q-table**.

## Results

They do, mostly early on. Average steps until all four agents reach the goal, over 1,000 episodes:

| Setup | First 20 episodes | Last 100 episodes |
|---|---|---|
| **Shared Q-table** | **108.5** | 17.6 |
| Independent Q-tables | 260.4 | 18.0 |

Sharing experience more than halves the early cost, but both setups end up at almost the same performance.

![Shared vs independent learning](images/shared_vs_independent.png)

## How it works

- **Environment:** 10x10 grid, goal at (9, 9), four obstacles, random starting positions.
- **Actions:** up, down, left, right. Agents can occupy the same cell.
- **Rewards:** +20 for reaching the goal, -1 for every other step.
- **Policy:** epsilon-greedy.

Parameters, each tested with three values over 200, 800 and 1,000 episodes:

| Parameter | Tested | Used |
|---|---|---|
| Learning rate (alpha) | 0.05, 0.1, 0.3 | 0.3 |
| Discount factor (gamma) | 0.5, 0.7, 0.9 | 0.9 |
| Exploration rate (epsilon) | 0.1, 0.2, 0.5 | 0.2 |

Epsilon 0.1 and 0.2 performed very similarly; 0.2 was kept for its extra exploration.

## Run it

```bash
pip install -r requirements.txt
cd src
python single_agent_simulation.py
python multi_agent_simulation.py
```

Charts open one at a time, so close each one to continue. New CSV files are saved in `src/`. The multi-agent script writes about 200 MB, because it logs every Q-table after every episode.

## Files

- `src/q_learning.py`: the agent and the environment
- `src/single_agent_simulation.py`: one agent, with the parameter tests kept as commented code
- `src/multi_agent_simulation.py`: four agents, shared and independent
- `results/`: saved results. The multi-agent logs are reduced to steps, positions and rewards per episode.

## Limitations

Each setup was run once per episode count, so small differences may be chance.

## Context

Final-year coursework for my BSc in Computer Science (Artificial Intelligence) at the University of Hertfordshire. The full write-up is in [docs/report.pdf](docs/report.pdf).

**Author:** Mohamed Hossam Mohamed Helmy
