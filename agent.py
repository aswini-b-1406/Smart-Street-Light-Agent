"""
Autonomous Smart Street Light Agent.
Combines a trained Random Forest Regressor for adaptive dimming prediction
with a safety-first rule engine, anomaly/fault detector, and sustainability calculator.
"""

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


ZONE_MAP = {"Highway": 0, "Commercial": 1, "Residential": 2, "Park": 3}
WEATHER_MAP = {"Clear": 0, "Cloudy": 1, "Rain": 2, "Fog": 3}
CO2_KG_PER_KWH = 0.82  # Standard grid emission factor (kg CO2 / kWh)
COST_PER_KWH_USD = 0.12


class SmartStreetLightAgent:
    """Autonomous agent that decides optimal dimming levels and monitors grid health."""

    def __init__(self, telemetry_df: pd.DataFrame):
        self.telemetry_df = telemetry_df.copy()
        self.model = RandomForestRegressor(
            n_estimators=120,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )
        self.metrics: Dict[str, float] = {}
        self._train_model()

    def _encode_features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame({
            "hour": df["hour"],
            "is_weekend": df["is_weekend"],
            "zone_code": df["zone"].map(ZONE_MAP).fillna(0).astype(int),
            "weather_code": df["weather"].map(WEATHER_MAP).fillna(0).astype(int),
            "ambient_lux": df["ambient_lux"],
            "traffic_density": df["traffic_density"],
            "pedestrian_count": df["pedestrian_count"],
        })
        return X

    def _train_model(self) -> None:
        X = self._encode_features(self.telemetry_df)
        y = self.telemetry_df["optimal_dimming_pct"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_test)
        self.metrics = {
            "mae": round(float(mean_absolute_error(y_test, preds)), 2),
            "r2": round(float(r2_score(y_test, preds)), 3),
        }

    def decide_dimming(
        self,
        hour: int,
        is_weekend: int,
        zone: str,
        weather: str,
        ambient_lux: float,
        traffic_density: float,
        pedestrian_count: float,
        emergency_override: bool = False,
        energy_saver_mode: bool = False,
    ) -> Tuple[int, str]:
        """
        Decides optimal dimming (0-100%) with safety guardrails and returns (dimming_pct, reason).
        """
        if emergency_override:
            return 100, "Emergency override active: forced 100% illumination for public safety."

        if ambient_lux >= 220:
            return 0, f"Sufficient daylight ({ambient_lux:.0f} lux): lights OFF to conserve power."

        sample = pd.DataFrame([{
            "hour": hour,
            "is_weekend": is_weekend,
            "zone": zone,
            "weather": weather,
            "ambient_lux": ambient_lux,
            "traffic_density": traffic_density,
            "pedestrian_count": pedestrian_count,
        }])
        X = self._encode_features(sample)
        ml_pred = float(self.model.predict(X)[0])

        # Safety-first policy adjustments
        reason_parts = [f"ML target {ml_pred:.0f}%"]
        adjusted = ml_pred

        if weather in ("Rain", "Fog"):
            adjusted = max(adjusted, 65.0)
            reason_parts.append(f"visibility boost for {weather}")

        if zone == "Highway" and ambient_lux < 180:
            adjusted = max(adjusted, 50.0)
            reason_parts.append("highway minimum safety floor (50%)")

        if pedestrian_count >= 70 and ambient_lux < 180:
            adjusted = max(adjusted, 70.0)
            reason_parts.append("high pedestrian activity floor (70%)")

        if energy_saver_mode and weather not in ("Rain", "Fog"):
            adjusted *= 0.82
            reason_parts.append("eco-saver scaling (-18%)")

        final_dim = int(np.clip(round(adjusted), 0, 100))
        return final_dim, " | ".join(reason_parts)

    def evaluate_fleet(
        self,
        lights_df: pd.DataFrame,
        hour: int,
        is_weekend: int,
        weather: str,
        ambient_lux: float,
        traffic_scale: float = 1.0,
        pedestrian_scale: float = 1.0,
        emergency_override: bool = False,
        energy_saver_mode: bool = False,
    ) -> pd.DataFrame:
        """Applies the autonomous agent across the entire street light fleet."""
        zone_base_traffic = {"Highway": 85, "Commercial": 65, "Residential": 30, "Park": 5}
        zone_base_ped = {"Highway": 5, "Commercial": 75, "Residential": 40, "Park": 50}

        if 7 <= hour <= 10 or 17 <= hour <= 21:
            t_factor = 1.0 if not is_weekend else 0.7
        elif 11 <= hour <= 16:
            t_factor = 0.65 if not is_weekend else 0.85
        elif 22 <= hour <= 23:
            t_factor = 0.45 if not is_weekend else 0.65
        else:
            t_factor = 0.15

        results = []
        for _, row in lights_df.iterrows():
            zone = row["zone"]
            traffic = float(np.clip(zone_base_traffic[zone] * t_factor * traffic_scale, 0, 100))
            peds = float(np.clip(zone_base_ped[zone] * t_factor * pedestrian_scale, 0, 100))

            if row["status"] == "Faulty":
                dimming = 0
                reason = "FAULT DETECTED: No power draw / driver failure."
                smart_w = 0.0
            else:
                dimming, reason = self.decide_dimming(
                    hour=hour,
                    is_weekend=is_weekend,
                    zone=zone,
                    weather=weather,
                    ambient_lux=ambient_lux,
                    traffic_density=traffic,
                    pedestrian_count=peds,
                    emergency_override=emergency_override,
                    energy_saver_mode=energy_saver_mode,
                )
                smart_w = row["rated_wattage"] * (dimming / 100.0)

            baseline_w = row["rated_wattage"] if (ambient_lux < 180 and row["status"] != "Faulty") else 0.0

            results.append({
                "dimming_pct": dimming,
                "agent_reason": reason,
                "smart_watts": round(smart_w, 1),
                "baseline_watts": round(baseline_w, 1),
                "savings_watts": round(max(0.0, baseline_w - smart_w), 1),
            })

        out = lights_df.copy().reset_index(drop=True)
        res_df = pd.DataFrame(results)
        return pd.concat([out, res_df], axis=1)

    @staticmethod
    def summarize_impact(fleet_df: pd.DataFrame) -> Dict[str, Any]:
        """Computes instantaneous power, energy savings, cost, and CO2 reduction."""
        smart_kw = fleet_df["smart_watts"].sum() / 1000.0
        baseline_kw = fleet_df["baseline_watts"].sum() / 1000.0
        saved_kw = max(0.0, baseline_kw - smart_kw)
        savings_pct = (saved_kw / baseline_kw * 100.0) if baseline_kw > 0 else 0.0

        return {
            "smart_kw": round(smart_kw, 2),
            "baseline_kw": round(baseline_kw, 2),
            "saved_kw": round(saved_kw, 2),
            "savings_pct": round(savings_pct, 1),
            "hourly_cost_saved_usd": round(saved_kw * COST_PER_KWH_USD, 2),
            "hourly_co2_saved_kg": round(saved_kw * CO2_KG_PER_KWH, 2),
            "active_lights": int((fleet_df["status"] == "Active").sum()),
            "faulty_lights": int((fleet_df["status"] == "Faulty").sum()),
            "maintenance_lights": int((fleet_df["status"] == "Maintenance").sum()),
        }
