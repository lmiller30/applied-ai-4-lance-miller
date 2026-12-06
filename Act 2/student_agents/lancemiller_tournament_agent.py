"""
Unit 6 tournament agent: Evolutionary Hybrid
Student: Lance Miller
Training: 150 generations, population 40, mutation rate 0.14, elitism 3.
Training set: 10 built-in opponents sampled with seed 20261206.
Model type: eight-gene evolved heuristic / hybrid agent.
"""

import random
from agents import Agent, INVEST, UNDERCUT


class LanceMillerAgent(Agent):
    """Evolutionary Hybrid: evolved eight-gene strategy."""

    def __init__(self):
        self.genes = [0.9681793765762479,1,0.9996170563854165,0.5872575902508299,0.8168780634657007,0.564164477643218,0.004031789536891469,0]
        self.student_name = "Lance Miller"
        super().__init__(
            name="Evolutionary Hybrid",
            description=(
                "Starts cooperatively, uses a rolling cooperation threshold, "
                "forgives some isolated defections, and retaliates against "
                "repeated defections."
            ),
        )

    def choose_action(self) -> bool:
        g = self.genes

        if self.round_num < 3:
            cooperation_probability = g[0]
        else:
            memory_length = max(1, min(12, 1 + int(g[4] * 11)))
            recent_history = self.history[-memory_length:]
            cooperation_rate = sum(recent_history) / len(recent_history)

            if cooperation_rate >= g[5]:
                cooperation_probability = g[1]
            elif self.history[-1] == UNDERCUT:
                if len(self.history) >= 2 and self.history[-2] == UNDERCUT:
                    cooperation_probability = 1 - g[2]
                else:
                    cooperation_probability = g[3]
            else:
                cooperation_probability = g[6]

            if random.random() < g[7] * 0.05:
                cooperation_probability = 1 - cooperation_probability

        intended_action = random.random() < cooperation_probability
        return self._apply_noise(intended_action)


def get_agent():
    """Factory used by the Unit 6 tournament loader."""
    return LanceMillerAgent()

if __name__ == "__main__":
    exported_agent = get_agent()
    print(f"Loaded: {exported_agent.name}")
    print(f"Student: {exported_agent.student_name}")
    print(f"Gene count: {len(exported_agent.genes)}")
