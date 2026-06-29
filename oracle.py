import argparse
import random
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

from glicko2_football import FootballGlicko2
from match_engine import MatchEngine

GROUPS = {
    "A": ["Mexico", "South Africa", "South Korea", "Czech Republic"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"]
}

class TournamentSimulator:
    def __init__(self, ratings: Dict[str, float], engine: MatchEngine):
        self.ratings = ratings
        self.engine = engine
        self.stats = defaultdict(lambda: {
            "R32": 0, "R16": 0, "QF": 0, "SF": 0, "F": 0, "W": 0
        })

    def run_simulation(self, iterations: int):
        for _ in range(iterations):
            self._simulate_single_tournament()

    def _simulate_single_tournament(self):
        group_winners = {}
        group_runners_up = {}
        all_thirds = []

        for group_name, teams in GROUPS.items():
            standings = {team: {"pts": 0, "gd": 0, "gf": 0} for team in teams}
            
            for i in range(len(teams)):
                for j in range(i + 1, len(teams)):
                    t1, t2 = teams[i], teams[j]
                    r1, r2 = self.ratings.get(t1, 1500), self.ratings.get(t2, 1500)
                    g1, g2 = self.engine.simulate_match(r1, r2)
                    
                    standings[t1]["gf"] += g1
                    standings[t2]["gf"] += g2
                    standings[t1]["gd"] += (g1 - g2)
                    standings[t2]["gd"] += (g2 - g1)
                    
                    if g1 > g2:
                        standings[t1]["pts"] += 3
                    elif g2 > g1:
                        standings[t2]["pts"] += 3
                    else:
                        standings[t1]["pts"] += 1
                        standings[t2]["pts"] += 1

            ranked_teams = sorted(
                teams, 
                key=lambda x: (standings[x]["pts"], standings[x]["gd"], standings[x]["gf"]), 
                reverse=True
            )
            
            group_winners[group_name] = ranked_teams[0]
            group_runners_up[group_name] = ranked_teams[1]
            all_thirds.append((ranked_teams[2], standings[ranked_teams[2]]))

        all_thirds.sort(key=lambda x: (x[1]["pts"], x[1]["gd"], x[1]["gf"]), reverse=True)
        best_thirds = [team for team, _ in all_thirds[:8]]

        r32_matches = [
            (group_winners["A"], best_thirds[0]),
            (group_runners_up["B"], group_runners_up["I"]),
            (group_winners["C"], best_thirds[1]),
            (group_winners["F"], group_runners_up["K"]),
            (group_winners["E"], best_thirds[2]),
            (group_runners_up["D"], group_runners_up["J"]),
            (group_winners["G"], best_thirds[3]),
            (group_winners["H"], group_runners_up["L"]),
            
            (group_winners["B"], best_thirds[4]),
            (group_runners_up["A"], group_runners_up["G"]),
            (group_winners["D"], best_thirds[5]),
            (group_winners["K"], group_runners_up["E"]),
            (group_winners["I"], best_thirds[6]),
            (group_winners["L"], group_runners_up["C"]),
            (group_winners["J"], best_thirds[7]),
            (group_runners_up["F"], group_runners_up["H"]),
        ]

        for m in r32_matches:
            self.stats[m[0]]["R32"] += 1
            self.stats[m[1]]["R32"] += 1

        r16_teams = self._play_round(r32_matches, "R16")
        qf_teams = self._play_round([(r16_teams[i], r16_teams[i+1]) for i in range(0, 16, 2)], "QF")
        sf_teams = self._play_round([(qf_teams[i], qf_teams[i+1]) for i in range(0, 8, 2)], "SF")
        finalists = self._play_round([(sf_teams[i], sf_teams[i+1]) for i in range(0, 4, 2)], "F")
        
        winner = self._play_round([(finalists[0], finalists[1])], "W")[0]

    def _play_round(self, matches: List[Tuple[str, str]], next_stage_key: str) -> List[str]:
        winners = []
        for t1, t2 in matches:
            r1, r2 = self.ratings.get(t1, 1500), self.ratings.get(t2, 1500)
            g1, g2 = self.engine.simulate_match(r1, r2)
            
            if g1 > g2:
                winner = t1
            elif g2 > g1:
                winner = t2
            else:
                if self.engine.simulate_penalty_shootout(r1, r2) == 0:
                    winner = t1
                else:
                    winner = t2
            
            self.stats[winner][next_stage_key] += 1
            winners.append(winner)
        return winners


class OracleCLI:
    def __init__(self, stats: dict, ratings: dict, engine: MatchEngine, sims: int):
        self.stats = stats
        self.ratings = ratings
        self.engine = engine
        self.sims = sims
        self.all_teams = {team.lower(): team for group in GROUPS.values() for team in group}

    def print_table(self):
        print(f"\n--- WORLD CUP 2026 TITLE ODDS ({self.sims} Simulations) ---")
        print(f"{'Team':<22} | {'Win':<6} | {'Final':<6} | {'Semi':<6} | {'R32':<6} | {'Rating'}")
        print("-" * 65)
        
        sorted_teams = sorted(self.stats.items(), key=lambda x: x[1]["W"], reverse=True)
        for team, st in sorted_teams:
            win_pct = (st["W"] / self.sims) * 100
            final_pct = (st["F"] / self.sims) * 100
            semi_pct = (st["SF"] / self.sims) * 100
            r32_pct = (st["R32"] / self.sims) * 100
            rating = self.ratings.get(team, 1500)
            
            if win_pct > 0.05:
                print(f"{team:<22} | {win_pct:>5.1f}% | {final_pct:>5.1f}% | {semi_pct:>5.1f}% | {r32_pct:>5.1f}% | {rating:.0f}")

    def find_team(self, search_str: str) -> str | None:
        search_str = search_str.strip().lower()
        if search_str in self.all_teams:
            return self.all_teams[search_str]
        for key, name in self.all_teams.items():
            if search_str in key:
                return name
        return None

    def prompt(self):
        print("\nWelcome to World Cup Oracle! Type 'quit' to exit, 'titles' for table, 'teams' for groups.")
        while True:
            try:
                cmd = input("> ").strip()
                if cmd.lower() in ("quit", "exit"):
                    break
                elif cmd.lower() == "titles":
                    self.print_table()
                elif cmd.lower() == "teams":
                    for g, t in GROUPS.items():
                        print(f"Group {g}: {' · '.join(t)}")
                elif " vs " in cmd.lower():
                    parts = cmd.lower().split(" vs ")
                    if len(parts) == 2:
                        self.predict_match(parts[0], parts[1])
                elif cmd != "":
                    print("Unknown command. Try 'Brazil vs France', 'titles', or 'quit'.")
            except (KeyboardInterrupt, EOFError):
                break

    def predict_match(self, t1_str: str, t2_str: str):
        team1 = self.find_team(t1_str)
        team2 = self.find_team(t2_str)
        
        if not team1 or not team2:
            print("Could not match one or both team names.")
            return

        r1, r2 = self.ratings.get(team1, 1500), self.ratings.get(team2, 1500)
        xg1, xg2 = self.engine.calculate_xg(r1, r2)
        
        wins1, draws, wins2 = 0, 0, 0
        match_sims = 10000
        for _ in range(match_sims):
            g1, g2 = self.engine.simulate_match(r1, r2)
            if g1 > g2: wins1 += 1
            elif g2 > g1: wins2 += 1
            else: draws += 1

        print(f"\n{team1} vs {team2}")
        print(f"Expected Goals: {team1} {xg1:.2f} - {xg2:.2f} {team2}")
        print(f"Probabilities : Win {team1} {(wins1/match_sims)*100:.1f}% | Draw {(draws/match_sims)*100:.1f}% | Win {team2} {(wins2/match_sims)*100:.1f}%")

def main():
    parser = argparse.ArgumentParser(description="World Cup Oracle 2026")
    parser.add_argument("--sims", type=int, default=10000, help="Number of Monte Carlo simulations")
    args = parser.parse_args()

    print("Loading historical data and computing Elo/Glicko ratings...")
    glicko = FootballGlicko2(tau=0.4)
    
    try:
        glicko.fit_csv("results.csv")
    except Exception as e:
        print(f"Error loading results.csv: {e}")
        print("Please ensure 'results.csv' is in the same directory.")
        return

    ratings_dict = {team: rating.mu * 173.7178 + 1500 for team, rating in glicko.ratings.items()}
    
    print(f"Running {args.sims} tournament simulations. Please wait...")
    engine = MatchEngine(rng=random.Random())
    simulator = TournamentSimulator(ratings=ratings_dict, engine=engine)
    simulator.run_simulation(args.sims)

    cli = OracleCLI(simulator.stats, ratings_dict, engine, args.sims)
    cli.print_table()
    cli.prompt()

if __name__ == "__main__":
    main()