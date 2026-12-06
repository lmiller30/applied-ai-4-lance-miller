"""
Adaptive Forgiving Tit-for-Tat agent for the Act 2 Market Entry Game.

The agent begins by investing, evaluates the opponent's recent behavior,
forgives isolated defections, and undercuts when defections become persistent.
"""
from agents import Agent, INVEST, UNDERCUT


class AdaptiveForgivingAgent(Agent):
    """Cooperate by default, but respond to a sustained pattern of undercutting."""

    def __init__(self, noise: float = 0.0):
        super().__init__(
            name="Adaptive Forgiving",
            description=(
                "Starts cooperative, forgives isolated defections, and adapts "
                "to repeated undercutting using a rolling eight-round window."
            ),
            noise=noise,
        )

    def choose_action(self) -> bool:
        # Begin cooperatively to give the opponent a chance to reciprocate.
        if self.round_num < 3:
            intended_action = INVEST
        else:
            recent_history = self.history[-8:]
            cooperation_rate = sum(recent_history) / len(recent_history)
            repeated_defection = (
                len(self.history) >= 2
                and self.history[-1] == UNDERCUT
                and self.history[-2] == UNDERCUT
            )

            if repeated_defection or cooperation_rate < 0.50:
                intended_action = UNDERCUT
            else:
                intended_action = INVEST

        return self._apply_noise(intended_action)


def get_agent():
    """Factory function for tournament loaders."""
    return AdaptiveForgivingAgent()
