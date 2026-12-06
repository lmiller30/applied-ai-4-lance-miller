# Unit 5 — Genetic Algorithm Agent

## Files

- `unit_5_student_notebook.ipynb` — completed genetic algorithm, baseline and improved agent, benchmark code, tournament comparison, export cell, and reflections
- `student_agents/lancemiller_tournament_agent.py` — standalone Python model export for Unit 6
- `unit_6_tournament.ipynb` — supplied Unit 6 tournament notebook

## Evolved model

**Agent:** Evolutionary Hybrid  
**Model:** eight-gene hybrid heuristic  
**Training:** 150 generations, population 40, mutation rate 0.14, elitism 3  
**Training opponents:** 10 built-in opponents, selected reproducibly using seed 20261206

The agent starts cooperatively. It then uses a rolling window of opponent actions: it continues cooperating when the recent cooperation rate reaches its learned threshold, forgives some isolated defections, and responds more firmly to repeated defections.

## Recorded Unit 5 results

The improved model placed **2nd out of 19** in the supplied built-in round-robin tournament with **4,795 points**. The baseline model placed 8th with 4,590 points. These are reproducible simulation results for the supplied 18-opponent pool and the fixed tournament seed; they are not a prediction of the Unit 6 class-wide ranking.

## Run the notebook

From the repository root:

```bash
cd "Act 2"
pip install -r requirements.txt
jupyter notebook unit_5_student_notebook.ipynb
```

Run cells in order. The notebook resets random seeds before opponent sampling, improved-agent evolution, and benchmark tournaments to make the recorded comparisons repeatable.

## Unit 6 model export

The exported Python file is already in `student_agents/`, the folder used by `battle_royale.load_student_agents()`. From the `Act 2` directory, test it with:

```bash
python student_agents/lancemiller_tournament_agent.py
```

The tournament loader imports the module's `get_agent()` function. In the Unit 6 notebook, the quick-test cell should report that the exported agent loaded successfully.
