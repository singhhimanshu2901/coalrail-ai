"""
CoalRail AI - Synthetic Data Generator
----------------------------------------
Generates realistic-but-synthetic data for the MVP:
  - sidings.json   : 10 virtual coal sidings (stock, capacity, distance, loading rate, geo)
  - rakes.json      : 30 virtual rakes (id, capacity, current status)
  - demand_history.csv : 365 days of historical daily rake-demand (trend+season+noise)

NOTE: This is 100% simulated data created for demo/MVP purposes ONLY.
It is NOT sourced from Indian Railways / Ministry of Coal and must never
be presented as real operational data (see project doc, section 14).
"""

import json
import random
import math
from datetime import datetime, timedelta
from pathlib import Path

random.seed(42)

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# Reference mine (approx. Talcher coalfield region, Odisha) used only as a
# plausible synthetic map anchor -- not a real operational coordinate feed.
MINE_LAT, MINE_LON = 20.95, 85.22

SIDING_NAMES = [
    "Jagannath Siding", "Kaniha Junction", "Talcher Yard", "Nandira Siding",
    "Bhubaneswari Siding", "Handidhua Yard", "Balram Siding", "Deulbera Junction",
    "Samaleswari Yard", "Lingaraj Siding",
]

COAL_GRADES = ["G6", "G7", "G8", "G9", "G10"]


def gen_sidings():
    sidings = []
    for i, name in enumerate(SIDING_NAMES):
        capacity = random.choice([15000, 20000, 25000, 30000, 35000, 40000])
        stock = round(capacity * random.uniform(0.15, 0.98))
        # scatter sidings around the reference mine (~20-140 km)
        angle = random.uniform(0, 2 * math.pi)
        dist_km = random.randint(35, 140)
        lat = MINE_LAT + (dist_km / 111.0) * math.cos(angle)
        lon = MINE_LON + (dist_km / 111.0) * math.sin(angle)
        loading_time_hr = round(random.uniform(3.0, 11.0), 1)
        ready = stock / capacity >= 0.35 and loading_time_hr <= 9.0
        sidings.append({
            "siding_id": f"SD{i+1:02d}",
            "name": name,
            "coal_grade": random.choice(COAL_GRADES),
            "stock_tonnes": stock,
            "capacity_tonnes": capacity,
            "distance_km": dist_km,
            "loading_time_hr": loading_time_hr,
            "status": "Ready" if ready else ("Low Stock" if stock / capacity < 0.35 else "Slow Loading"),
            "lat": round(lat, 4),
            "lon": round(lon, 4),
        })
    return sidings


def gen_rakes(n=30):
    statuses = ["Available", "En Route", "Loading", "Idle"]
    rakes = []
    for i in range(n):
        rakes.append({
            "rake_id": f"RK{i+1:03d}",
            "capacity_tonnes": random.choice([2500, 3000, 3500, 4000]),
            "status": random.choices(statuses, weights=[0.5, 0.25, 0.15, 0.1])[0],
            "current_location": random.choice(["Yard-A", "Yard-B", "Junction-1", "Junction-2", "Mine-Loop"]),
        })
    return rakes


def gen_demand_history(days=365):
    rows = []
    start = datetime.today() - timedelta(days=days)
    base = 18  # base rakes/day
    trend = 0.01
    for d in range(days):
        date = start + timedelta(days=d)
        dow = date.weekday()  # 0=Mon
        weekly_season = {0: 1.05, 1: 1.08, 2: 1.1, 3: 1.05, 4: 0.95, 5: 0.75, 6: 0.6}[dow]
        month_season = 1 + 0.15 * math.sin((date.timetuple().tm_yday / 365) * 2 * math.pi)
        noise = random.gauss(0, 1.6)
        value = (base + trend * d) * weekly_season * month_season + noise
        rows.append({"date": date.strftime("%Y-%m-%d"), "rakes_demand": max(3, round(value))})
    return rows


def main():
    sidings = gen_sidings()
    rakes = gen_rakes()
    demand = gen_demand_history()

    (DATA_DIR / "sidings.json").write_text(json.dumps(sidings, indent=2))
    (DATA_DIR / "rakes.json").write_text(json.dumps(rakes, indent=2))

    import csv
    with open(DATA_DIR / "demand_history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["date", "rakes_demand"])
        writer.writeheader()
        writer.writerows(demand)

    print(f"Generated {len(sidings)} sidings, {len(rakes)} rakes, {len(demand)} days of demand history.")
    print(f"Data written to: {DATA_DIR}")


if __name__ == "__main__":
    main()
