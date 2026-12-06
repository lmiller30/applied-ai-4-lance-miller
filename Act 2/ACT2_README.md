# Act 2 — Iterated Market Entry Tournament

## Custom agent

**Adaptive Forgiving** is a rules-based heuristic agent for the repeated market-entry game.

- Starts by choosing **INVEST** for the first three rounds.
- Reviews the opponent's most recent eight actions.
- Forgives an isolated **UNDERCUT** when the recent pattern is still mostly cooperative.
- Chooses **UNDERCUT** after two consecutive opponent defections or when the recent cooperation rate falls below 50%.
- Uses the environment's built-in noise mechanism when a nonzero noise rate is supplied.

The notebook contains the full strategy implementation and the required reflection answers. The standalone implementation is in `student_agents/adaptive_forgiving_agent.py`.

## Reproducing the tournaments

From the repository root:

```bash
cd "Act 2"
pip install -r requirements.txt
jupyter notebook unit_4_student_notebook.ipynb
```

Run the notebook cells in order. The introductory and noisy tournament cells each set `random.seed(20261206)` so the rankings are repeatable in the supplied Python environment.

## Recorded seeded results

| Tournament | Agent | Total points | Rank |
|---|---|---:|---:|
| Introductory | Adaptive Forgiving | 24,113 | 3 |
| Noisy (10% action noise) | Adaptive Forgiving | 41,073 | 3 |

The introductory leader was Grim Trigger (24,984 points). The noisy tournament leader was Generous Tit-for-Tat (41,348 points).

These results are tied to the supplied game engine, tournament configuration, agent order, and random seed. Re-run the notebook to verify the results in your own environment.

## Repository status

This project is on the `act-2-market-entry-agent` branch. The repository is already a fork of the course repository, and the separate Walmart project branch remains unchanged.
