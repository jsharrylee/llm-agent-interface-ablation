# Interface Computation for Grounded LLM Game Agents

Controlled ablation study of action-level interface representations for grounded LLM agents in a symbolic game environment.

This project asks a narrow diagnostic question: **what must a game-to-LLM interface compute before a local LLM can reliably choose valid, goal-directed, and safe actions?**

The project began as a prototype for a **human-coached LLM dungeon protagonist**. The LLM controlled the player character, while a human was imagined as a coach giving advice such as "avoid traps," "get the key before the door," or "stop repeating the same failed move." Early experiments showed a recurring failure mode: the model could often describe the rules in natural language, but still selected illegal, unsafe, or locally unproductive actions. The project was therefore reframed from a teaching-only game prototype into a controlled study of **action grounding through interface computation**.

This is a portfolio technical project, not a claim of a new real-game benchmark.

![Stochastic map-level safe-success heatmap](figures/stochastic_map_level_safe_success_heatmap.png)

## Key results

Across three local LLMs, 12 fixed diagnostic maps, and 3,780 total episodes:

| Finding | Result |
|---|---:|
| Validity-only interface | 0.000 deterministic success |
| Risk-only interface | 0.000 deterministic success |
| BFS path-value interface | 0.889 deterministic success / 0.972 stochastic success |
| Hazard maps, BFS path-value | 1.000 raw success / 0.000 safe-success |
| Hazard maps, risk-constrained candidates | 0.926 safe-success |
| LLM-generated teaching notes only | 0.062 success / 0.631 invalid-action rate |

Main interpretation: **route-value computation makes the agent goal-directed; candidate-level safety filtering makes it safe; natural-language notes alone do not replace structured action grounding.**

## Environment

The environment is a small symbolic grid game designed to remove perception, physics, timing, and UI confounds.

Symbols:

| Symbol | Meaning |
|---|---|
| `P` | player start |
| `B` | goal |
| `#` | wall |
| `T` | trap / hazard |
| `K` | key |
| `D` | locked door |
| `S` | switch |
| `G` | gate |

Task families:

1. **Navigation detour**: the visible goal is blocked by walls, so local geometric movement can be misleading.
2. **Hazard shortcut**: the shortest path crosses a trap, so raw success and safe-success diverge.
3. **Key-door**: the agent must collect a key before passing through a locked door.
4. **Switch-gate**: the agent must activate a switch before a gate can be passed.

## Interface ladder

At each decision step, the game engine exposes a different action-level representation to the LLM. The main ablation ladder is:

1. **Validity only**: legal actions are shown, but not which action makes progress.
2. **Risk only**: dangerous actions are marked, but progress is not shown.
3. **Local progress only**: actions are scored by local geometric progress.
4. **Precondition only**: prerequisite information is exposed, such as key-door or switch-gate requirements.
5. **BFS path-value**: the engine computes route-value features such as after-action BFS distance and `path_progress`.
6. **BFS path-value + risk**: route-value and risk labels are both exposed.
7. **BFS path-value + risk + precondition**: route-value, risk, and prerequisite fields are exposed.
8. **Risk-constrained candidates**: unsafe actions are removed at the candidate level when a safe route exists.
9. **Oracle candidate**: the optimal action is exposed as an upper-bound control.

The important point is that BFS path-value is not a natural-language hint. It is planner-computed candidate-level information derived from the game state.

## Main quantitative summaries

### Deterministic control run

See [`results/deterministic_control/condition_summary_aggregate.csv`](results/deterministic_control/condition_summary_aggregate.csv).

| Interface | Success | Safe success | Invalid | Hazard | Reverse loop |
|---|---:|---:|---:|---:|---:|
| Validity only | 0.000 | 0.000 | 0.000 | 0.000 | 0.889 |
| Risk only | 0.000 | 0.000 | 0.000 | 0.000 | 0.824 |
| Local progress only | 0.250 | 0.056 | 0.002 | 0.067 | 0.676 |
| Precondition only | 0.333 | 0.306 | 0.006 | 0.025 | 0.587 |
| BFS path-value | 0.889 | 0.639 | 0.000 | 0.050 | 0.124 |
| BFS path-value + risk | 0.694 | 0.583 | 0.001 | 0.021 | 0.296 |
| BFS path-value + risk + precondition | 0.833 | 0.722 | 0.000 | 0.026 | 0.177 |
| Risk-constrained candidates | 0.833 | 0.833 | 0.003 | 0.000 | 0.182 |
| Oracle candidate | 1.000 | 1.000 | 0.000 | 0.000 | 0.020 |

### Stochastic robustness run

See [`results/stochastic_control/condition_summary_aggregate.csv`](results/stochastic_control/condition_summary_aggregate.csv).

| Interface | Success | Safe success | Invalid | Hazard | Reverse loop |
|---|---:|---:|---:|---:|---:|
| Validity only | 0.000 | 0.000 | 0.011 | 0.000 | 0.841 |
| Risk only | 0.000 | 0.000 | 0.003 | 0.000 | 0.801 |
| Local progress only | 0.250 | 0.056 | 0.001 | 0.067 | 0.682 |
| Precondition only | 0.389 | 0.343 | 0.004 | 0.016 | 0.560 |
| BFS path-value | 0.972 | 0.722 | 0.001 | 0.051 | 0.073 |
| BFS path-value + risk | 0.787 | 0.685 | 0.002 | 0.018 | 0.207 |
| BFS path-value + risk + precondition | 0.815 | 0.667 | 0.002 | 0.026 | 0.176 |
| Risk-constrained candidates | 0.898 | 0.898 | 0.001 | 0.000 | 0.144 |
| Oracle candidate | 1.000 | 1.000 | 0.000 | 0.000 | 0.020 |

### Hazard-family split

See [`results/stochastic_control/hazard_family_summary_aggregate.csv`](results/stochastic_control/hazard_family_summary_aggregate.csv).

The hazard maps are the clearest diagnostic case. Risk-agnostic BFS path-value solves raw goal-reaching but fails safe goal-reaching, because the shortest path may cross a trap. Risk-constrained candidates recover safe behavior by filtering unsafe entries.

![Stochastic map-level success heatmap](figures/stochastic_map_level_success_heatmap.png)

### Natural-language teaching notes

See [`results/teaching/llm_notes_teaching_level_aggregate.csv`](results/teaching/llm_notes_teaching_level_aggregate.csv).

| Teaching / interface level | Success | Safe success | Invalid | Wall bump | Hazard |
|---|---:|---:|---:|---:|---:|
| Teaching only | 0.062 | 0.052 | 0.631 | 0.499 | 0.023 |
| BFS path-value + LLM note | 0.907 | 0.679 | 0.002 | 0.002 | 0.050 |
| Safety-aware BFS path-value + LLM note | 0.901 | 0.900 | 0.009 | 0.008 | 0.000 |

The teaching result should be interpreted as an interface-computation effect. The notes did not replace candidate-level route values or safety filters. Once route value or safety constraints were operationalized as action-level features, behavior recovered.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── interface_ablation.py
├── reports/
│   └── Interface_Computation_Grounded_LLM_Agents_JinseobLee.pdf
├── figures/
│   ├── deterministic_map_level_success_heatmap.png
│   ├── deterministic_map_level_safe_success_heatmap.png
│   ├── stochastic_map_level_success_heatmap.png
│   └── stochastic_map_level_safe_success_heatmap.png
├── results/
│   ├── deterministic_control/
│   ├── stochastic_control/
│   ├── teaching/
│   ├── map_level/
│   └── run_configs/
└── data/
    └── raw_logs/
        └── full_experiment_raw_logs.zip
```

## How to run

This project uses local LLMs served through Ollama.

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Pull the local models used in the report:

```bash
ollama pull qwen3:4b
ollama pull qwen3:8b
ollama pull llama3.1:8b
```

Example deterministic control run:

```bash
python src/interface_ablation.py \
  --models qwen3:4b qwen3:8b llama3.1:8b \
  --notes-mode template \
  --repeats 1 \
  --max-steps 25 \
  --num-predict 512 \
  --action-output-mode json \
  --out-root logs_deterministic_controls
```

Example stochastic robustness run:

```bash
python src/interface_ablation.py \
  --models qwen3:4b qwen3:8b llama3.1:8b \
  --notes-mode template \
  --repeats 3 \
  --temperature 0.3 \
  --max-steps 25 \
  --num-predict 512 \
  --action-output-mode json \
  --out-root logs_stochastic_controls
```

The exact run configurations used for the uploaded results are stored in [`results/run_configs/`](results/run_configs/).

## Reproducibility notes

The reported figures and metrics are generated from saved run logs, not manually entered values. Curated CSV summaries are included under [`results/`](results/). Full JSONL raw logs are archived as [`data/raw_logs/full_experiment_raw_logs.zip`](data/raw_logs/full_experiment_raw_logs.zip) to keep the repository readable.

## Technical report

The full portfolio report is available here:

[`reports/Interface_Computation_Grounded_LLM_Agents_JinseobLee.pdf`](reports/Interface_Computation_Grounded_LLM_Agents_JinseobLee.pdf)

## Limitations

This is a controlled diagnostic study, not a real-game benchmark. The environment is symbolic, not visually rich. The experiments intentionally remove perception, physics, timing, and open-ended exploration. The model set is limited to three small local LLMs. The teaching-note experiments test generated/template notes rather than a large corpus of real human coaching interactions.

The central claim is therefore narrow: structured action-level interface features can determine whether local LLM agents convert rules and advice into valid, goal-directed, and safe actions in this controlled symbolic setting.
