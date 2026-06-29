from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Dict, Iterable

import pandas as pd


@dataclass
class TeamRating:
    mu: float = 0.0
    phi: float = 2.0148
    sigma: float = 0.06


class FootballGlicko2:
    """Modified Glicko-2 model for historical international football results."""

    GL2_SCALE = 173.7178
    INITIAL_MU = 0.0
    INITIAL_PHI = 2.0148
    INITIAL_SIGMA = 0.06
    DEFAULT_CURRENT_DATE = "2026-06-29"

    FIFA_MEMBER_TEAMS = {
        "Afghanistan",
        "Albania",
        "Algeria",
        "American Samoa",
        "Andorra",
        "Angola",
        "Anguilla",
        "Antigua and Barbuda",
        "Argentina",
        "Armenia",
        "Aruba",
        "Australia",
        "Austria",
        "Azerbaijan",
        "Bahamas",
        "Bahrain",
        "Bangladesh",
        "Barbados",
        "Belarus",
        "Belgium",
        "Belize",
        "Benin",
        "Bermuda",
        "Bhutan",
        "Bolivia",
        "Bosnia and Herzegovina",
        "Botswana",
        "Brazil",
        "British Virgin Islands",
        "Brunei",
        "Bulgaria",
        "Burkina Faso",
        "Burundi",
        "Cambodia",
        "Cameroon",
        "Canada",
        "Cape Verde",
        "Cayman Islands",
        "Central African Republic",
        "Chad",
        "Chile",
        "China",
        "Colombia",
        "Comoros",
        "Congo",
        "Cook Islands",
        "Costa Rica",
        "Croatia",
        "Cuba",
        "Cura\u00e7ao",
        "Cyprus",
        "Czech Republic",
        "DR Congo",
        "Denmark",
        "Djibouti",
        "Dominica",
        "Dominican Republic",
        "Ecuador",
        "Egypt",
        "El Salvador",
        "England",
        "Equatorial Guinea",
        "Eritrea",
        "Estonia",
        "Eswatini",
        "Ethiopia",
        "Faroe Islands",
        "Fiji",
        "Finland",
        "France",
        "Gabon",
        "Gambia",
        "Georgia",
        "Germany",
        "Ghana",
        "Gibraltar",
        "Greece",
        "Grenada",
        "Guam",
        "Guatemala",
        "Guinea",
        "Guinea-Bissau",
        "Guyana",
        "Haiti",
        "Honduras",
        "Hong Kong",
        "Hungary",
        "Iceland",
        "India",
        "Indonesia",
        "Iran",
        "Iraq",
        "Israel",
        "Italy",
        "Ivory Coast",
        "Jamaica",
        "Japan",
        "Jordan",
        "Kazakhstan",
        "Kenya",
        "Kosovo",
        "Kuwait",
        "Kyrgyzstan",
        "Laos",
        "Latvia",
        "Lebanon",
        "Lesotho",
        "Liberia",
        "Libya",
        "Liechtenstein",
        "Lithuania",
        "Luxembourg",
        "Macau",
        "Madagascar",
        "Malawi",
        "Malaysia",
        "Maldives",
        "Mali",
        "Malta",
        "Mauritania",
        "Mauritius",
        "Mexico",
        "Moldova",
        "Mongolia",
        "Montenegro",
        "Montserrat",
        "Morocco",
        "Mozambique",
        "Myanmar",
        "Namibia",
        "Nepal",
        "Netherlands",
        "New Caledonia",
        "New Zealand",
        "Nicaragua",
        "Niger",
        "Nigeria",
        "North Korea",
        "North Macedonia",
        "Northern Ireland",
        "Norway",
        "Oman",
        "Pakistan",
        "Palestine",
        "Panama",
        "Papua New Guinea",
        "Paraguay",
        "Peru",
        "Philippines",
        "Poland",
        "Portugal",
        "Puerto Rico",
        "Qatar",
        "Republic of Ireland",
        "Romania",
        "Russia",
        "Rwanda",
        "Saint Kitts and Nevis",
        "Saint Lucia",
        "Saint Vincent and the Grenadines",
        "Samoa",
        "San Marino",
        "Saudi Arabia",
        "Scotland",
        "Senegal",
        "Serbia",
        "Seychelles",
        "Sierra Leone",
        "Singapore",
        "Slovakia",
        "Slovenia",
        "Solomon Islands",
        "Somalia",
        "South Africa",
        "South Korea",
        "South Sudan",
        "Spain",
        "Sri Lanka",
        "Sudan",
        "Suriname",
        "Sweden",
        "Switzerland",
        "Syria",
        "S\u00e3o Tom\u00e9 and Pr\u00edncipe",
        "Tahiti",
        "Taiwan",
        "Tajikistan",
        "Tanzania",
        "Thailand",
        "Timor-Leste",
        "Togo",
        "Tonga",
        "Trinidad and Tobago",
        "Tunisia",
        "Turkey",
        "Turkmenistan",
        "Turks and Caicos Islands",
        "Uganda",
        "Ukraine",
        "United Arab Emirates",
        "United States",
        "United States Virgin Islands",
        "Uruguay",
        "Uzbekistan",
        "Vanuatu",
        "Venezuela",
        "Vietnam",
        "Wales",
        "Yemen",
        "Zambia",
        "Zimbabwe",
    }

    FINAL_TOURNAMENTS = {
        "FIFA World Cup",
        "AFC Asian Cup",
        "African Cup of Nations",
        "Copa America",
        "Copa Am\u00e9rica",
        "Gold Cup",
        "Oceania Nations Cup",
        "UEFA Euro",
        "Confederations Cup",
    }

    def __init__(
        self,
        tau: float = 0.4,
        home_advantage: float | None = None,
        fallback_home_advantage: float = 0.4,
        auto_home_advantage: bool = True,
        time_decay_lambda: float = 0.05,
        current_date: str | pd.Timestamp = DEFAULT_CURRENT_DATE,
        filter_official_teams: bool = True,
        official_teams: Iterable[str] | None = None,
        min_recent_official_matches: int = 5,
        activity_window_years: int = 3,
        ignore_matches_after_current_date: bool = True,
        convergence_tolerance: float = 1e-6,
    ) -> None:
        self.tau = tau
        self.home_advantage = (
            fallback_home_advantage if home_advantage is None else home_advantage
        )
        self.fallback_home_advantage = fallback_home_advantage
        self.auto_home_advantage = auto_home_advantage and home_advantage is None
        self.time_decay_lambda = time_decay_lambda
        self.current_date = pd.Timestamp(current_date).normalize()
        self.filter_official_teams = filter_official_teams
        self.official_teams = set(official_teams or self.FIFA_MEMBER_TEAMS)
        self.min_recent_official_matches = min_recent_official_matches
        self.activity_window_years = activity_window_years
        self.ignore_matches_after_current_date = ignore_matches_after_current_date
        self.convergence_tolerance = convergence_tolerance
        self.ratings: Dict[str, TeamRating] = {}
        self.recent_official_match_counts: Dict[str, int] = {}
        self.filtered_match_count = 0
        self.future_match_count = 0

    def fit_csv(self, csv_path: str | Path) -> "FootballGlicko2":
        results = self.load_results(csv_path)
        return self.fit(results)

    def fit(self, results: pd.DataFrame) -> "FootballGlicko2":
        results = self.prepare_results(results)
        if results.empty:
            return self

        empty_period = results.iloc[0:0]
        next_period = results["period"].min()

        for group_key, period_matches in results.groupby(["period"], sort=True):
            period = group_key[0] if isinstance(group_key, tuple) else group_key
            while next_period < period:
                self._process_rating_period(empty_period)
                next_period += 1

            self._process_rating_period(period_matches)
            next_period = period + 1

        return self

    def prepare_results(self, results: pd.DataFrame) -> pd.DataFrame:
        results = results.copy()
        results["date"] = pd.to_datetime(results["date"])

        if self.filter_official_teams:
            official_mask = results["home_team"].isin(self.official_teams) & results[
                "away_team"
            ].isin(self.official_teams)
            self.filtered_match_count = int((~official_mask).sum())
            results = results.loc[official_mask].copy()

        if self.ignore_matches_after_current_date:
            current_or_past_mask = results["date"] <= self.current_date
            self.future_match_count = int((~current_or_past_mask).sum())
            results = results.loc[current_or_past_mask].copy()

        if results.empty:
            self.recent_official_match_counts = {}
            return results

        if self.auto_home_advantage:
            self.home_advantage = self.estimate_home_advantage(results)

        results["period"] = results["date"].dt.to_period("M")
        results["base_weight"] = results["tournament"].map(self.tournament_weight)
        results["time_weight"] = self._time_decay_weights(results["date"])
        results["weight"] = results["base_weight"] * results["time_weight"]
        results = results.sort_values(["date", "home_team", "away_team"])

        self.recent_official_match_counts = self._count_recent_official_matches(results)
        return results

    @staticmethod
    def load_results(csv_path: str | Path) -> pd.DataFrame:
        df = pd.read_csv(csv_path, parse_dates=["date"])
        required_columns = {
            "date",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "tournament",
            "neutral",
        }
        missing = required_columns - set(df.columns)
        if missing:
            missing_list = ", ".join(sorted(missing))
            raise ValueError(f"CSV file is missing required columns: {missing_list}")

        df = df.dropna(subset=list(required_columns)).copy()
        df["home_score"] = df["home_score"].astype(int)
        df["away_score"] = df["away_score"].astype(int)
        df["neutral"] = (
            df["neutral"]
            .astype(str)
            .str.strip()
            .str.upper()
            .map({"TRUE": True, "FALSE": False})
            .fillna(False)
        )
        return df

    def _time_decay_weights(self, dates: pd.Series) -> pd.Series:
        delta_years = (self.current_date - dates).dt.days.clip(lower=0) / 365.25
        return delta_years.map(
            lambda years: math.exp(-self.time_decay_lambda * float(years))
        )

    def estimate_home_advantage(self, results: pd.DataFrame) -> float:
        non_neutral = results.loc[~results["neutral"]].copy()
        if len(non_neutral) < 500:
            return self.fallback_home_advantage

        goal_diff = non_neutral["home_score"] - non_neutral["away_score"]
        empirical_home_score = goal_diff.map(self.score_from_goal_diff).mean()

        if not 0.5 < empirical_home_score < 0.75:
            return self.fallback_home_advantage

        initial_g = self.g(self.INITIAL_PHI)
        logit = math.log(empirical_home_score / (1.0 - empirical_home_score))
        estimated_h = logit / initial_g

        return min(max(estimated_h, 0.0), 0.8)

    def _count_recent_official_matches(self, results: pd.DataFrame) -> Dict[str, int]:
        cutoff = self.current_date - pd.DateOffset(years=self.activity_window_years)
        recent_official = results.loc[
            (results["date"] >= cutoff)
            & (results["date"] <= self.current_date)
            & results["tournament"].map(self.is_official_match)
        ]

        appearances = pd.concat(
            [recent_official["home_team"], recent_official["away_team"]],
            ignore_index=True,
        )
        return appearances.value_counts().astype(int).to_dict()

    @staticmethod
    def is_official_match(tournament: str) -> bool:
        return "friendly" not in str(tournament).strip().lower()

    def _process_rating_period(self, matches: pd.DataFrame) -> None:
        active_teams = self._teams_in_matches(matches)
        for team in active_teams:
            self._ensure_team(team)

        old_ratings = {
            team: TeamRating(rating.mu, rating.phi, rating.sigma)
            for team, rating in self.ratings.items()
        }

        events = self._build_period_events(matches, old_ratings)
        event_groups = events.groupby("team", sort=False) if not events.empty else None

        new_ratings: Dict[str, TeamRating] = {}
        for team, old_rating in old_ratings.items():
            if event_groups is not None and team in event_groups.groups:
                team_events = event_groups.get_group(team)
                new_ratings[team] = self._update_active_rating(old_rating, team_events)
            else:
                new_ratings[team] = self._update_inactive_rating(old_rating)

        self.ratings = new_ratings

    def _build_period_events(
        self,
        matches: pd.DataFrame,
        old_ratings: Dict[str, TeamRating],
    ) -> pd.DataFrame:
        if matches.empty:
            return pd.DataFrame(
                columns=[
                    "team",
                    "opponent_mu",
                    "opponent_phi",
                    "score",
                    "weight",
                    "home_adjustment",
                ]
            )

        goal_diff = matches["home_score"] - matches["away_score"]
        home_scores = goal_diff.map(self.score_from_goal_diff)
        away_scores = 1.0 - home_scores
        home_adjustments = matches["neutral"].map(
            lambda neutral: 0.0 if bool(neutral) else self.home_advantage
        )

        home_events = pd.DataFrame(
            {
                "team": matches["home_team"].to_numpy(),
                "opponent": matches["away_team"].to_numpy(),
                "score": home_scores.to_numpy(),
                "weight": matches["weight"].to_numpy(),
                "home_adjustment": home_adjustments.to_numpy(),
            }
        )
        away_events = pd.DataFrame(
            {
                "team": matches["away_team"].to_numpy(),
                "opponent": matches["home_team"].to_numpy(),
                "score": away_scores.to_numpy(),
                "weight": matches["weight"].to_numpy(),
                "home_adjustment": (-home_adjustments).to_numpy(),
            }
        )
        events = pd.concat([home_events, away_events], ignore_index=True)
        events["opponent_mu"] = events["opponent"].map(
            lambda team: old_ratings[team].mu
        )
        events["opponent_phi"] = events["opponent"].map(
            lambda team: old_ratings[team].phi
        )
        return events[
            [
                "team",
                "opponent_mu",
                "opponent_phi",
                "score",
                "weight",
                "home_adjustment",
            ]
        ]

    @staticmethod
    def _teams_in_matches(matches: pd.DataFrame) -> set[str]:
        if matches.empty:
            return set()
        return set(matches["home_team"]).union(matches["away_team"])

    def _ensure_team(self, team: str) -> None:
        if team not in self.ratings:
            self.ratings[team] = TeamRating(
                mu=self.INITIAL_MU,
                phi=self.INITIAL_PHI,
                sigma=self.INITIAL_SIGMA,
            )

    @classmethod
    def tournament_weight(cls, tournament: str) -> float:
        name = str(tournament).strip()
        lower_name = name.lower()

        if "friendly" in lower_name:
            return 0.5
        if "qualification" in lower_name or "nations league" in lower_name:
            return 1.0
        if name in cls.FINAL_TOURNAMENTS:
            return 2.0
        return 1.0

    @classmethod
    def continuous_scores(cls, home_goals: int, away_goals: int) -> tuple[float, float]:
        goal_diff = home_goals - away_goals
        home_score = cls.score_from_goal_diff(goal_diff)
        return home_score, 1.0 - home_score

    @staticmethod
    def score_from_goal_diff(goal_diff: int) -> float:
        if goal_diff == 0:
            return 0.5

    
        capped_abs_diff = min(abs(int(goal_diff)), 5)
        if capped_abs_diff == 1:
            winner_score, loser_score = 0.75, 0.25
        elif capped_abs_diff == 2:
            winner_score, loser_score = 0.85, 0.15
        else:
            winner_score, loser_score = 1.0, 0.0

        if goal_diff > 0:
            return winner_score
        return loser_score

    @staticmethod
    def g(phi: float) -> float:
        return 1.0 / math.sqrt(1.0 + (3.0 * phi * phi) / (math.pi * math.pi))

    def expected_score(
        self,
        mu: float,
        opponent_mu: float,
        opponent_phi: float,
        home_adjustment: float,
    ) -> float:
        exponent = self.g(opponent_phi) * (mu + home_adjustment - opponent_mu)
        return self._logistic(exponent)

    @staticmethod
    def _logistic(x: float) -> float:
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-x))
        exp_x = math.exp(x)
        return exp_x / (1.0 + exp_x)

    def _update_active_rating(
        self,
        rating: TeamRating,
        events: pd.DataFrame,
    ) -> TeamRating:
        outcome_sum = 0.0
        information_sum = 0.0

        for event in events.itertuples(index=False):
            g_phi = self.g(event.opponent_phi)
            expected = self.expected_score(
                rating.mu,
                event.opponent_mu,
                event.opponent_phi,
                event.home_adjustment,
            )
            information_sum += event.weight * g_phi * g_phi * expected * (1.0 - expected)
            outcome_sum += event.weight * g_phi * (event.score - expected)

        if information_sum <= 0.0:
            return self._update_inactive_rating(rating)

        v = 1.0 / information_sum
        delta = v * outcome_sum

        sigma_prime = self._update_volatility(
            phi=rating.phi,
            sigma=rating.sigma,
            v=v,
            delta=delta,
        )

        phi_star = math.sqrt(rating.phi * rating.phi + sigma_prime * sigma_prime)
        phi_prime = 1.0 / math.sqrt((1.0 / (phi_star * phi_star)) + (1.0 / v))
        mu_prime = rating.mu + phi_prime * phi_prime * outcome_sum

        return TeamRating(mu=mu_prime, phi=phi_prime, sigma=sigma_prime)

    def _update_volatility(
        self,
        phi: float,
        sigma: float,
        v: float,
        delta: float,
    ) -> float:
        a = math.log(sigma * sigma)
        phi_squared = phi * phi
        delta_squared = delta * delta

        def f(x: float) -> float:
            exp_x = math.exp(x)
            numerator = exp_x * (delta_squared - phi_squared - v - exp_x)
            denominator = 2.0 * (phi_squared + v + exp_x) ** 2
            regularization = (x - a) / (self.tau * self.tau)
            return (numerator / denominator) - regularization

        A = a
        if delta_squared > phi_squared + v:
            B = math.log(delta_squared - phi_squared - v)
        else:
            k = 1
            B = a - k * self.tau
            while f(B) < 0.0:
                k += 1
                B = a - k * self.tau

        f_A = f(A)
        f_B = f(B)

        while abs(B - A) > self.convergence_tolerance:
            C = A + (A - B) * f_A / (f_B - f_A)
            f_C = f(C)
            if f_C * f_B <= 0.0:
                A = B
                f_A = f_B
            else:
                f_A /= 2.0
            B = C
            f_B = f_C

        return math.exp(A / 2.0)

    @staticmethod
    def _update_inactive_rating(rating: TeamRating) -> TeamRating:
        return TeamRating(
            mu=rating.mu,
            phi=math.sqrt(rating.phi * rating.phi + rating.sigma * rating.sigma),
            sigma=rating.sigma,
        )

    def ratings_table(self, eligible_only: bool = False) -> pd.DataFrame:
        rows = []
        for team, rating in self.ratings.items():
            recent_official_matches = self.recent_official_match_counts.get(team, 0)
            rows.append(
                {
                    "team": team,
                    "r": rating.mu * self.GL2_SCALE + 1500.0,
                    "RD": rating.phi * self.GL2_SCALE,
                    "sigma": rating.sigma,
                    "recent_official_matches": recent_official_matches,
                    "mu": rating.mu,
                    "phi": rating.phi,
                }
            )

        table = pd.DataFrame(rows)
        if table.empty:
            return table

        if eligible_only:
            table = table.loc[
                table["recent_official_matches"] >= self.min_recent_official_matches
            ]

        return table.sort_values(["r", "RD"], ascending=[False, True])

    def top_n(self, n: int = 50, eligible_only: bool = True) -> pd.DataFrame:
        table = self.ratings_table(eligible_only=eligible_only).head(n).copy()
        table.insert(0, "rank", range(1, len(table) + 1))
        table = table[["rank", "team", "r", "RD", "sigma", "recent_official_matches"]]
        return table.rename(
            columns={
                "rank": "Rank",
                "team": "Team",
                "r": "Rating r",
                "RD": "Rating Deviation RD",
                "sigma": "Volatility sigma",
                "recent_official_matches": "Matches Played (Last 3 Years)",
            }
        )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    model = FootballGlicko2(tau=0.4)
    model.fit_csv("results.csv")
    top_50 = model.top_n(50)

    print(f"Home advantage h: {model.home_advantage:.4f}")
    print(f"Filtered non-FIFA matches: {model.filtered_match_count}")
    print(
        f"Ignored matches after {model.current_date.date()}: "
        f"{model.future_match_count}"
    )
    print(
        "Minimum official matches in last "
        f"{model.activity_window_years} years: {model.min_recent_official_matches}"
    )
    print()

    with pd.option_context(
        "display.max_rows",
        50,
        "display.max_columns",
        None,
        "display.width",
        140,
        "display.float_format",
        "{:.4f}".format,
    ):
        print(top_50.to_string(index=False))


if __name__ == "__main__":
    main()
