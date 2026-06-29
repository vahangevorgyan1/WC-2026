from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class MatchResult:
    goals_a: int
    goals_b: int


class MatchEngine:
    """Генератор вероятностных исходов футбольных матчей."""

    def __init__(
        self,
        base_xg: float = 1.3,
        rating_xg_scale: float = 650.0,
        min_xg: float = 0.2,
        max_xg: float = 4.0,
        penalty_base_conversion: float = 0.76,
        penalty_rating_scale: float = 900.0,
        rng: random.Random | None = None,
    ) -> None:
        self.base_xg = base_xg
        self.rating_xg_scale = rating_xg_scale
        self.min_xg = min_xg
        self.max_xg = max_xg
        self.penalty_base_conversion = penalty_base_conversion
        self.penalty_rating_scale = penalty_rating_scale
        self.rng = rng or random.Random()

    def calculate_xg(self, rating_a: float, rating_b: float) -> tuple[float, float]:
        rating_diff = rating_a - rating_b

        xg_a = self.base_xg * math.exp(rating_diff / self.rating_xg_scale)
        xg_b = self.base_xg * math.exp(-rating_diff / self.rating_xg_scale)

        return self._clamp_xg(xg_a), self._clamp_xg(xg_b)

    def _poisson_draw(self, lam: float) -> int:
        if lam <= 0:
            return 0

        limit = math.exp(-lam)
        product = 1.0
        k = 0

        while product > limit:
            k += 1
            product *= self.rng.random()

        return k - 1

    def simulate_match(self, rating_a: float, rating_b: float) -> tuple[int, int]:
        xg_a, xg_b = self.calculate_xg(rating_a, rating_b)
        goals_a = self._poisson_draw(xg_a)
        goals_b = self._poisson_draw(xg_b)
        return goals_a, goals_b

    def simulate_penalty_shootout(self, rating_a: float, rating_b: float) -> int:
        rating_diff = rating_a - rating_b

        adjustment = 0.08 * math.tanh(rating_diff / self.penalty_rating_scale)
        conversion_a = self._clamp_probability(
            self.penalty_base_conversion + adjustment
        )
        conversion_b = self._clamp_probability(
            self.penalty_base_conversion - adjustment
        )

        goals_a = 0
        goals_b = 0

        for kick in range(5):
            goals_a += self._penalty_goal(conversion_a)
            if self._shootout_decided(goals_a, goals_b, kick + 1, kick):
                return 0

            goals_b += self._penalty_goal(conversion_b)
            if self._shootout_decided(goals_a, goals_b, kick + 1, kick + 1):
                return 1

        while True:
            goal_a = self._penalty_goal(conversion_a)
            goal_b = self._penalty_goal(conversion_b)
            if goal_a != goal_b:
                return 0 if goal_a > goal_b else 1

    def _penalty_goal(self, conversion_probability: float) -> int:
        return 1 if self.rng.random() < conversion_probability else 0

    @staticmethod
    def _shootout_decided(
        goals_a: int,
        goals_b: int,
        kicks_a_taken: int,
        kicks_b_taken: int,
    ) -> bool:
        remaining_a = 5 - kicks_a_taken
        remaining_b = 5 - kicks_b_taken
        return goals_a > goals_b + remaining_b or goals_b > goals_a + remaining_a

    def _clamp_xg(self, xg: float) -> float:
        return min(max(xg, self.min_xg), self.max_xg)

    @staticmethod
    def _clamp_probability(probability: float) -> float:
        return min(max(probability, 0.55), 0.95)


if __name__ == "__main__":
    engine = MatchEngine(rng=random.Random(42))

    argentina_rating = 1857.8468
    spain_rating = 1832.2821
    simulations = 1000

    wins_a = 0
    draws = 0
    wins_b = 0
    total_goals_a = 0
    total_goals_b = 0
    shootout_wins_a = 0
    shootout_wins_b = 0

    for _ in range(simulations):
        goals_a, goals_b = engine.simulate_match(argentina_rating, spain_rating)
        total_goals_a += goals_a
        total_goals_b += goals_b

        if goals_a > goals_b:
            wins_a += 1
        elif goals_a < goals_b:
            wins_b += 1
        else:
            draws += 1
            shootout_winner = engine.simulate_penalty_shootout(
                argentina_rating,
                spain_rating,
            )
            if shootout_winner == 0:
                shootout_wins_a += 1
            else:
                shootout_wins_b += 1

    xg_a, xg_b = engine.calculate_xg(argentina_rating, spain_rating)

    print("Argentina vs Spain")
    print(f"xG: {xg_a:.2f} - {xg_b:.2f}")
    print(f"Simulations: {simulations}")
    print(f"P1: {wins_a / simulations:.3f}")
    print(f"Draw: {draws / simulations:.3f}")
    print(f"P2: {wins_b / simulations:.3f}")
    print(
        "Average score: "
        f"{total_goals_a / simulations:.2f} - {total_goals_b / simulations:.2f}"
    )

    if draws:
        print(
            "Penalty shootout after draws: "
            f"Argentina {shootout_wins_a / draws:.3f}, "
            f"Spain {shootout_wins_b / draws:.3f}"
        )
