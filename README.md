# Football Oracle 2026

A football forecasting project built around a custom **Glicko-2 rating
model** and a **Monte Carlo World Cup simulator**.

## Project Overview

This project estimates the strength of international football teams
using historical match results and simulates tournament outcomes.

Unlike the original version of the project, which relied on Elo ratings,
this implementation uses **Glicko-2**, allowing the model to account
for:

-   Team strength (`mu`)
-   Rating uncertainty (`RD`)
-   Rating volatility (`sigma`)

This makes the approach particularly suitable for international
football, where national teams play irregular schedules and experience
long periods of inactivity.

## Features

### Custom Glicko-2 implementation

-   Rating deviation (RD)
-   Volatility modelling (sigma)
-   Automatic home advantage estimation
-   Time decay for historical matches
-   Tournament importance weighting
-   Filtering of non-FIFA teams
-   Inactive team handling

### Match simulation engine

-   Expected goals generated from rating differences
-   Poisson goal model
-   Penalty shootout simulation
-   Monte Carlo match forecasting

### Tournament simulator

-   Full World Cup tournament simulation
-   Group stage and knockout rounds
-   Championship probability estimates
-   Team progression probabilities

## Project Structure

``` text
glicko2_football.py   # Rating system
match_engine.py       # Match simulation engine
oracle.py             # Tournament simulator and CLI
results.csv           # Historical match database
```

## Why Glicko-2 instead of Elo?

Elo assumes equal confidence in every rating.

International football does not satisfy this assumption because teams
play with highly irregular frequency.

Glicko-2 models: - uncertainty, - inactivity, - rating volatility,

which makes it a natural choice for national team forecasting.

## Example output

-   Team ratings
-   Match probabilities
-   World Cup title odds
-   Monte Carlo tournament simulations

## Future Improvements

-   Dixon-Coles or Bivariate Poisson model
-   Extra time simulation
-   Official World Cup bracket logic
-   Calibration using historical tournaments

## Disclaimer

This project is intended for research, experimentation and portfolio
purposes and is not intended for betting applications.
