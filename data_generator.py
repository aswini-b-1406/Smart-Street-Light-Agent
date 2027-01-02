"""
Synthetic Data Generator for Smart Street Light Agent.
Generates city street light metadata and historical hourly telemetry
for training the adaptive dimming ML model and powering the dashboard.
"""

import os
import numpy as np
import pandas as pd


ZONES = {
    "Highway": {"count": 15, "base_wattage": 250, "base_traffic": 85, "base_pedestrian": 5, "priority": "High"},
    "Commercial": {"count": 15, "base_wattage": 150, "base_traffic": 65, "base_pedestrian": 75, "priority": "High"},
    "Residential": {"count": 15, "base_wattage": 100, "base_traffic": 30, "base_pedestrian": 40, "priority": "Medium"},
    "Park": {"count": 15, "base_wattage": 60, "base_traffic": 5, "base_pedestrian": 50, "priority": "Low"},
}


def generate_streetlights(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    light_id = 1
    # Centered around a generic city grid (lat/lon offsets for clean scatter plotting)
    zone_centers = {
        "Highway": (13.085, 80.270),
        "Commercial": (13.082, 80.278),
        "Residential": (13.076, 80.268),
        "Park": (13.074, 80.277),
    }

    for zone, cfg in ZONES.items():
        c_lat, c_lon = zone_centers[zone]
        for i in range(cfg["count"]):
            lat = c_lat + rng.normal(0, 0.0022)
            lon = c_lon + rng.normal(0, 0.0022)
            install_year = int(rng.integers(2019, 2026))
            health = float(np.clip(rng.normal(94, 6), 55, 100))
            status = "Active"
            if i == 3 and zone == "Commercial":
                status = "Faulty"
                health = 32.0
            elif i == 11 and zone == "Residential":
                status = "Maintenance"
                health = 58.0

            rows.append({
                "light_id": f"SL-{light_id:03d}",
                "zone": zone,
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "rated_wattage": cfg["base_wattage"],
                "priority": cfg["priority"],
                "install_year": install_year,
                "health_score": round(health, 1),
                "status": status,
                "auto_mode": True,
                "current_dimming": 0,
            })
            light_id += 1

    return pd.DataFrame(rows)


def generate_telemetry_history(days: int = 14, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    weathers = ["Clear", "Cloudy", "Rain", "Fog"]
    weather_probs = [0.55, 0.25, 0.13, 0.07]

    for day in range(days):
        is_weekend = 1 if (day % 7) in (5, 6) else 0
        for hour in range(24):
            weather = rng.choice(weathers, p=weather_probs)
            # Ambient light curve (lux): daylight from 6 AM to 6 PM
            if 6 <= hour <= 18:
                base_lux = max(0, np.sin((hour - 6) * np.pi / 12) * 850)
                if weather == "Cloudy":
                    base_lux *= 0.65
                elif weather == "Rain":
                    base_lux *= 0.45
                elif weather == "Fog":
                    base_lux *= 0.50
            else:
                base_lux = rng.uniform(0, 8)

            ambient_lux = round(max(0.0, base_lux + rng.normal(0, 5)), 1)

            for zone, cfg in ZONES.items():
                # Traffic & pedestrian curves
                if 7 <= hour <= 10 or 17 <= hour <= 21:
                    time_factor = 1.0 if not is_weekend else 0.7
                elif 11 <= hour <= 16:
                    time_factor = 0.65 if not is_weekend else 0.85
                elif 22 <= hour <= 23:
                    time_factor = 0.45 if not is_weekend else 0.65
                else:
                    time_factor = 0.15

                traffic = float(np.clip(cfg["base_traffic"] * time_factor + rng.normal(0, 8), 0, 100))
                pedestrians = float(np.clip(cfg["base_pedestrian"] * time_factor + rng.normal(0, 7), 0, 100))

                # Target optimal dimming level (%)
                if ambient_lux >= 180:
                    optimal_dimming = 0
                else:
                    lux_need = np.clip((180 - ambient_lux) / 180, 0, 1) * 100
                    activity = 0.6 * traffic + 0.4 * pedestrians
                    weather_boost = 18 if weather in ("Rain", "Fog") else (6 if weather == "Cloudy" else 0)
                    zone_min = 35 if cfg["priority"] == "High" else (20 if cfg["priority"] == "Medium" else 15)
                    raw_dim = zone_min + 0.55 * activity + weather_boost
                    optimal_dimming = int(np.clip(raw_dim * (lux_need / 100.0 + 0.25), 0, 100))

                # Energy used vs baseline (always 100% at night)
                smart_kwh = round((cfg["base_wattage"] * (optimal_dimming / 100.0)) / 1000.0, 4)
                baseline_kwh = round((cfg["base_wattage"] * (1.0 if ambient_lux < 180 else 0.0)) / 1000.0, 4)

                rows.append({
                    "day": day + 1,
                    "hour": hour,
                    "is_weekend": is_weekend,
                    "zone": zone,
                    "weather": weather,
                    "ambient_lux": ambient_lux,
                    "traffic_density": round(traffic, 1),
                    "pedestrian_count": round(pedestrians, 1),
                    "optimal_dimming_pct": optimal_dimming,
                    "smart_kwh_per_light": smart_kwh,
                    "baseline_kwh_per_light": baseline_kwh,
                })

    return pd.DataFrame(rows)


def save_default_datasets(output_dir: str = "data") -> None:
    os.makedirs(output_dir, exist_ok=True)
    lights_df = generate_streetlights()
    telemetry_df = generate_telemetry_history()
    lights_df.to_csv(os.path.join(output_dir, "streetlights.csv"), index=False)
    telemetry_df.to_csv(os.path.join(output_dir, "telemetry_history.csv"), index=False)


if __name__ == "__main__":
    save_default_datasets()
    print("Synthetic datasets generated in ./data/")
