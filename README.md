# Flight route optimization with a genetic algorithm

This academic simulation starts with 20 randomly generated routes between two cities. Each route gets a score based on distance, estimated fuel use, travel time and wind. The search uses tournament selection, crossover and mutation to explore new routes over 100 generations.

[FlightRouting.py](FlightRouting.py) contains the scoring functions, the genetic algorithm and the Flask app. The [web form](templates/main.html) sends the two cities and a date to `POST /calculate_route`.

## Try a route

Run these commands in a Unix shell with Python 3 installed. Start the app from the repository root so it can find the three CSV files.

```sh
git clone https://github.com/moonishaider/Flight-Route-Optimization-using-Genetic-Algorithm.git
cd Flight-Route-Optimization-using-Genetic-Algorithm
python3 -m venv .venv
source .venv/bin/activate
python -m pip install flask numpy pandas
python FlightRouting.py
```

Open `http://127.0.0.1:5012` and try **Lahore to Karachi** on `2015-01-01`. The result uses four-letter city codes. Run the same search twice and the stopovers can change.

Choose a date that appears in [weatherDataset.csv](weatherDataset.csv). The simulation reads a fixed set of wind observations and uses simplified airport codes and coordinates. Its scores are for comparing routes within the exercise.

## Contributor

Moonis Haider
