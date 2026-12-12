# A13 Traffic Digital Twin – student prototype

This is a small Streamlit prototype for exploring traffic demand, road capacity and queue formation on a selected Dutch motorway section (initial case idea: A13 Delft-Noord–Delft).

## What it includes

- A simple **point-queue simulation** in 5/10/15/30-minute time steps.
- Four WLO scenario selectors (Laag Snel, Laag Vertraagd, Hoog Snel, Hoog Vertraagd).
- A comparison between existing capacity and a hypothetical extra-lane intervention.
- A live NDW DATEX II feed connector (best-effort parser) with manual refresh and optional 60-second auto-refresh.
- An INWEVA 2024 ArcGIS REST connector to search annual traffic-intensity records for A13 segments.
- Manual baseline input and optional CSV upload for a measured 15-minute traffic profile.
- CSV export of the selected simulation.

## Important data limitations

1. The default WLO growth percentages are **illustrative placeholders**, not official PBL values. Replace them with values derived from the exact WLO mobility indicator and reference year you select.
2. A single NDW detector reading is a point measurement and may represent a lane or detector-specific aggregate. Check the NDW measurement-site metadata before using it as a full carriageway flow.
3. INWEVA is annual/historical road-section data, not live data. Some road sections are measured and others are model-estimated.
4. Capacity per lane is an assumption in this prototype, not a direct measurement from PDOK or NDW. Justify and test it.
5. The queue model is a simplified point-queue model. It does not simulate individual vehicles, lane changes, shockwaves, ramp merging or spillback.
6. The NDW live parser is best-effort because the public DATEX II feed formats are transitioning from v2.3 to v3. If parsing fails, use INWEVA or manual/CSV data.

## Run locally

1. Install Python 3.10 or newer.
2. Unzip the package.
3. Open a terminal in this folder.
4. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Start the dashboard:

   ```bash
   streamlit run app.py
   ```

6. The dashboard opens in your browser (normally at http://localhost:8501).

## Suggested first test

- Start with **Manual / uploaded profile** or load **INWEVA 2024 annual data**.
- Set the road and direction once the exact segment has been confirmed.
- Use two lanes as a placeholder only if that matches the selected direction and road section.
- Keep capacity per lane as a clearly labelled assumption and test several plausible values.
- Replace illustrative WLO percentages with official growth factors from the PBL WLO dataset.
- Compare the queue results under each scenario, then try the extra-lane intervention.

## CSV input template

The app accepts a CSV with either:

- `demand_factor`: relative demand multiplier per time step (e.g. 0.8, 0.9, 1.05), or
- `flow_veh_h`: measured flow rate in vehicles/hour for each time step. The app converts this into a profile relative to the mean.

Example file: `sample_demand_profile.csv`.
