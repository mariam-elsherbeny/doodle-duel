import pandas as pd

d = pd.read_csv("events.csv", parse_dates=["time"])
rounds = d[d.event == "round"]
print("visits:", (d.event == "visit").sum())
print("rounds:", len(rounds))
if len(rounds):
    print("guess accuracy:", round(rounds.correct.mean(), 3))
    print("idk rate:", round((rounds.guess == "idk").mean(), 3))
    print(rounds.groupby("target").correct.agg(["count", "mean"]))
print("visits per hour:")
print(d[d.event == "visit"].set_index("time").resample("1h").size())
