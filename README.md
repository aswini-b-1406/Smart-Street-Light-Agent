# Smart Street Light Agent

An autonomous AI & Data Science web application that simulates a city-wide smart street lighting network. It uses a **Random Forest Regressor** paired with a safety-first policy engine to dynamically adjust dimming levels based on ambient light (lux), traffic density, pedestrian activity, and weather conditions.

## Features
- **Autonomous Adaptive Dimming:** Predicts optimal dimming percentages (0–100%) per zone using machine learning and safety guardrails (minimum floors for highways, high pedestrian activity, and poor visibility).
- **Interactive Simulation Dashboard:** Adjust time of day, weather, ambient lux, traffic, pedestrian flow, Eco-Saver mode, and Emergency 100% override in real time.
- **Spatial Grid Map & Zone Breakdown:** Visualize all 60 street light nodes across 4 zones (Highway, Commercial, Residential, Park) with live dimming levels and power draw comparisons.
- **Energy & Sustainability Analytics:** Compare baseline conventional lighting against the smart agent across 24-hour load curves, calculating kW saved, cost saved, and CO₂ emission reductions.
- **Explainable Decision Log & Fault Diagnostics:** Inspect the exact rationale behind every light's dimming level and flag faulty or maintenance-needed nodes.

## Tech Stack
- **Language:** Python 3.9+
- **Web UI:** Streamlit
- **Machine Learning:** scikit-learn (Random Forest Regressor)
- **Data Processing:** pandas, NumPy
- **Visualization:** Plotly

## Project Structure
```text
smart_street_light_agent/
├── app.py                  # Interactive Streamlit dashboard
├── agent.py                # ML dimming agent, policy engine & impact calculator
├── data_generator.py       # Synthetic city grid & telemetry CSV generator
├── data/
│   ├── streetlights.csv    # 60-node city street light metadata
│   └── telemetry_history.csv # 14-day hourly telemetry for model training
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## Setup & Run Locally
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Launch the app:**
   ```bash
   streamlit run app.py
   ```
3. *(Optional)* **Regenerate synthetic data:**
   ```bash
   python data_generator.py
   ```
