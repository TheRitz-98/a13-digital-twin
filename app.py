from __future__ import annotations

import gzip
import io
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# -----------------------------------------------------------------------------
# A13 traffic Digital Twin prototype
# Educational prototype: point-queue model, not an operational traffic model.
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="A13 Traffic Digital Twin",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

NDW_V3_COMBINED = (
    "https://opendata.ndw.nu/"
    "snelheden_en_intensiteiten_meetgegevens_en_configuratie_meetlocaties.xml.gz"
)
NDW_V3_MEASUREMENTS = "https://opendata.ndw.nu/snelheden_en_intensiteiten_meetgegevens.xml.gz"
NDW_V3_CONFIG = "https://opendata.ndw.nu/snelheden_en_intensiteiten_configuratie_meetlocaties.xml.gz"
NDW_V23_MEASUREMENTS = "https://opendata.ndw.nu/trafficspeed.xml.gz"
NDW_V23_CONFIG = "https://opendata.ndw.nu/measurement_current.xml.gz"

INWEVA_LAYER_URL = (
    "https://services-eu1.arcgis.com/4D1GBrbE6xp1T4YG/ArcGIS/rest/services/"
    "Inweva2024/FeatureServer/3/query"
)

SCENARIOS = ["Laag Snel", "Laag Vertraagd", "Hoog Snel", "Hoog Vertraagd"]
# These are explicitly illustrative starting values, not official WLO estimates.
ILLUSTRATIVE_GROWTH = {
    "Laag Snel": 5.0,
    "Laag Vertraagd": 8.0,
    "Hoog Snel": 20.0,
    "Hoog Vertraagd": 16.0,
}


def local_name(tag: str) -> str:
    """Return an XML local tag name without namespace or prefix."""
    if "}" in tag:
        tag = tag.rsplit("}", 1)[-1]
    if ":" in tag:
        tag = tag.rsplit(":", 1)[-1]
    return tag.strip().lower()


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).replace(",", ".").strip())
    except (TypeError, ValueError):
        return None


def text_content(element: ET.Element) -> str:
    return " ".join(t.strip() for t in element.itertext() if t and t.strip())


def get_first_descendant_text(element: ET.Element, wanted_names: set[str]) -> str | None:
    for child in element.iter():
        if local_name(child.tag) in wanted_names and child.text and child.text.strip():
            return child.text.strip()
    return None


def get_reference_id(element: ET.Element, ref_names: set[str]) -> str | None:
    for child in element.iter():
        if local_name(child.tag) in ref_names:
            for key, value in child.attrib.items():
                if local_name(key) == "id" and value:
                    return value
            if child.text and child.text.strip():
                return child.text.strip()
    return None


def parse_site_config(root: ET.Element) -> dict[str, dict[str, Any]]:
    """Best-effort parser for NDW DATEX II v2/v3 measurement-site metadata."""
    sites: dict[str, dict[str, Any]] = {}
    record_names = {"measurementsiterecord", "measurementsite"}
    for el in root.iter():
        if local_name(el.tag) not in record_names:
            continue
        site_id = None
        for k, v in el.attrib.items():
            if local_name(k) == "id":
                site_id = v
                break
        if not site_id:
            site_id = get_reference_id(el, {"measurementsiterecordreference", "measurementsitereference"})
        if not site_id:
            continue

        name = get_first_descendant_text(
            el,
            {"measurementsitename", "name", "descriptor", "roadnumber", "roadname", "road"},
        )
        full_text = text_content(el)
        lat = None
        lon = None
        for child in el.iter():
            lname = local_name(child.tag)
            if lname in {"latitude", "lat"}:
                lat = lat or safe_float(child.text)
            elif lname in {"longitude", "long", "lon"}:
                lon = lon or safe_float(child.text)
        sites[site_id] = {
            "site_id": site_id,
            "name": name or site_id,
            "description": full_text[:1500],
            "latitude": lat,
            "longitude": lon,
        }
    return sites


def extract_numeric_observations(site_measurement: ET.Element) -> list[dict[str, Any]]:
    """Extract flow and speed observations from a DATEX II siteMeasurements node."""
    site_id = get_reference_id(site_measurement, {"measurementsitereference"})
    if not site_id:
        return []
    timestamp = get_first_descendant_text(
        site_measurement,
        {"measurementtimedefault", "measurementtime", "measurementtimevalue"},
    )
    observations: list[dict[str, Any]] = []

    for node in site_measurement.iter():
        lname = local_name(node.tag)
        # Avoid interpreting every numerical leaf as a traffic value.
        if lname not in {
            "vehicleflowrate",
            "trafficflowrate",
            "vehicleflow",
            "trafficflow",
            "speed",
            "averagevehiclespeed",
            "averagespeed",
            "vehiclespeed",
        }:
            continue
        value = safe_float(node.text)
        if value is None:
            continue
        if "speed" in lname:
            kind = "speed_kmh"
            if value > 255 or value < 0:
                continue
        else:
            kind = "flow_veh_h"
            if value < 0 or value > 20000:
                continue
        observations.append(
            {"site_id": site_id, "timestamp": timestamp, "kind": kind, "value": value, "source_tag": lname}
        )
    return observations


def parse_ndw_xml(content: bytes) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Parse an NDW DATEX II XML or gzipped XML payload (v2.3/v3 best effort)."""
    raw = content
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    root = ET.fromstring(raw)
    sites = parse_site_config(root)
    records: list[dict[str, Any]] = []

    for el in root.iter():
        if local_name(el.tag) in {"sitemeasurements", "sitemeasurement"}:
            records.extend(extract_numeric_observations(el))

    # Some v3 feeds package publication data differently. Search measured-value
    # containers as a secondary strategy if the first strategy finds no values.
    if not records:
        for el in root.iter():
            if local_name(el.tag) in {"measuredvalue", "measureddata"}:
                site_id = get_reference_id(el, {"measurementsitereference"})
                if not site_id:
                    continue
                records.extend(extract_numeric_observations(el))

    df = pd.DataFrame(records)
    return df, sites


@st.cache_data(ttl=45, show_spinner=False)
def fetch_ndw_live() -> tuple[pd.DataFrame, dict[str, dict[str, Any]], str, str]:
    """Fetch current NDW data. Try current v3 combined feed, then v2.3 fallback."""
    session = requests.Session()
    headers = {"User-Agent": "A13-Digital-Twin-Student-Prototype/0.1"}
    errors = []

    # v3 combined feed is the current successor to the v2.3 traffic feed.
    try:
        r = session.get(NDW_V3_COMBINED, headers=headers, timeout=35)
        r.raise_for_status()
        df, sites = parse_ndw_xml(r.content)
        if not df.empty:
            if not sites:
                try:
                    r_cfg = session.get(NDW_V3_CONFIG, headers=headers, timeout=35)
                    r_cfg.raise_for_status()
                    _, sites = parse_ndw_xml(r_cfg.content)
                except Exception:
                    pass
            return df, sites, "NDW DATEX II v3", r.headers.get("Last-Modified", "timestamp not supplied")
        errors.append("v3 combined feed downloaded but no flow/speed values were recognised")
    except Exception as exc:
        errors.append(f"v3 combined feed: {exc}")

    # v2.3 remains available during the published migration period; app can use
    # this as a fallback. NDW has announced its retirement on 9 February 2027.
    try:
        r_data = session.get(NDW_V23_MEASUREMENTS, headers=headers, timeout=35)
        r_data.raise_for_status()
        r_config = session.get(NDW_V23_CONFIG, headers=headers, timeout=35)
        r_config.raise_for_status()
        data_df, _ = parse_ndw_xml(r_data.content)
        _, sites = parse_ndw_xml(r_config.content)
        if not data_df.empty:
            return data_df, sites, "NDW DATEX II v2.3 fallback", r_data.headers.get("Last-Modified", "timestamp not supplied")
        errors.append("v2.3 feed downloaded but no flow/speed values were recognised")
    except Exception as exc:
        errors.append(f"v2.3 fallback: {exc}")

    raise RuntimeError("Could not retrieve/parse NDW traffic data. " + " | ".join(errors))


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_inweva_a13() -> pd.DataFrame:
    """Download the INWEVA 2024 weekday average features and filter A13 text records."""
    fields = (
        "OBJECTID,vbn_oms_tx,vbn_oms_bp,al_e_wr,al_os_wr,al_as_wr,"
        "wegnrhm_b,wegnrhm_e,bpszijde_b,bpszijde_e,km_b,km_e,hm_midden,bron"
    )
    all_features: list[dict[str, Any]] = []
    offset = 0
    session = requests.Session()
    while True:
        params = {
            "where": "1=1",
            "outFields": fields,
            "returnGeometry": "false",
            "resultOffset": offset,
            "resultRecordCount": 2000,
            "f": "json",
        }
        response = session.get(INWEVA_LAYER_URL, params=params, timeout=45)
        response.raise_for_status()
        payload = response.json()
        if payload.get("error"):
            raise RuntimeError(str(payload["error"]))
        features = payload.get("features", [])
        if not features:
            break
        all_features.extend(f.get("attributes", {}) for f in features)
        if len(features) < 2000:
            break
        offset += len(features)
        if offset > 20000:
            break
    df = pd.DataFrame(all_features)
    if df.empty:
        return df
    text_cols = [c for c in ["vbn_oms_tx", "vbn_oms_bp", "wegnrhm_b", "wegnrhm_e"] if c in df.columns]
    joined = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1)
    out = df[joined.str.contains(r"\bA13\b|13R|13L", case=False, regex=True)].copy()
    return out.reset_index(drop=True)


def simulate_point_queue(
    base_demand_vph: float,
    growth_pct: float,
    lanes: int,
    capacity_per_lane_vph: float,
    profile: list[float],
    interval_minutes: int = 15,
    initial_queue: float = 0.0,
) -> pd.DataFrame:
    """Simple deterministic point-queue model with a persistent queue."""
    dt_hours = interval_minutes / 60.0
    total_capacity_vph = lanes * capacity_per_lane_vph
    growth_factor = 1.0 + growth_pct / 100.0
    queue = float(initial_queue)
    rows = []

    for idx, factor in enumerate(profile):
        demand_vph = base_demand_vph * growth_factor * factor
        arrivals = demand_vph * dt_hours
        service = total_capacity_vph * dt_hours
        q_start = queue
        available = queue + arrivals
        served = min(available, service)
        queue = max(0.0, available - service)
        unmet = max(0.0, demand_vph - total_capacity_vph)
        delay_vehicle_hours = ((q_start + queue) / 2.0) * dt_hours
        rows.append(
            {
                "Time step": f"+{idx * interval_minutes:02d} min",
                "Traffic demand (veh/h)": demand_vph,
                "Road capacity (veh/h)": total_capacity_vph,
                "Arrivals (vehicles)": arrivals,
                "Vehicles served": served,
                "Queue at start (vehicles)": q_start,
                "Queue at end (vehicles)": queue,
                "Excess demand (veh/h)": unmet,
                "Capacity utilisation (%)": demand_vph / total_capacity_vph * 100 if total_capacity_vph else np.nan,
                "Delay (vehicle-hours)": delay_vehicle_hours,
            }
        )
    return pd.DataFrame(rows)


def simulate_scenario_set(
    base_demand_vph: float,
    lanes_existing: int,
    capacity_per_lane_vph: float,
    profile: list[float],
    growths: dict[str, float],
    added_lanes: int,
    interval_minutes: int,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    all_rows = []
    detail = {}
    for scenario, growth in growths.items():
        for intervention, lanes in [
            ("Existing capacity", lanes_existing),
            (f"+{added_lanes} lane(s)", lanes_existing + added_lanes),
        ]:
            result = simulate_point_queue(
                base_demand_vph=base_demand_vph,
                growth_pct=growth,
                lanes=lanes,
                capacity_per_lane_vph=capacity_per_lane_vph,
                profile=profile,
                interval_minutes=interval_minutes,
            )
            key = f"{scenario} | {intervention}"
            result["Scenario"] = scenario
            result["Intervention"] = intervention
            detail[key] = result
            all_rows.append(
                {
                    "Scenario": scenario,
                    "Traffic growth (%)": growth,
                    "Intervention": intervention,
                    "Lanes per direction": lanes,
                    "Peak capacity utilisation (%)": result["Capacity utilisation (%)"].max(),
                    "Maximum queue (vehicles)": result["Queue at end (vehicles)"].max(),
                    "Total modelled delay (vehicle-hours)": result["Delay (vehicle-hours)"].sum(),
                    "Intervals above capacity": int((result["Excess demand (veh/h)"] > 0).sum()),
                }
            )
    return pd.DataFrame(all_rows), detail


def make_default_profile() -> list[float]:
    # Illustrative 2-hour peak shape; user can replace it with an observed profile.
    return [0.72, 0.80, 0.88, 0.96, 1.05, 1.12, 1.08, 0.98]


def parse_uploaded_profile(file) -> list[float] | None:
    try:
        df = pd.read_csv(file)
        lower = {c.lower().strip(): c for c in df.columns}
        if "demand_factor" in lower:
            values = pd.to_numeric(df[lower["demand_factor"]], errors="coerce").dropna().tolist()
            return values if values else None
        if "flow_veh_h" in lower:
            vals = pd.to_numeric(df[lower["flow_veh_h"]], errors="coerce").dropna()
            if len(vals) == 0:
                return None
            mean = float(vals.mean())
            return (vals / mean).tolist() if mean else None
        return None
    except Exception:
        return None


# ------------------------------ Header ---------------------------------------
st.title("🚗 A13 Traffic Digital Twin")
st.caption("Student prototype · Traffic demand, queue formation and WLO scenario exploration")
st.markdown(
    "This prototype represents a selected motorway section as a digital road model. "
    "It combines traffic data, road capacity assumptions and future scenarios, then simulates "
    "how queues may develop over time."
)

with st.expander("What this prototype does — and does not do", expanded=False):
    st.markdown(
        "**Does:** ingest traffic data when available, represent a road section, simulate a simple "
        "point queue in 15-minute steps, compare WLO growth assumptions, and test an extra-lane scenario.\n\n"
        "**Does not yet:** simulate individual vehicles, reproduce all motorway interactions, or provide "
        "an official traffic forecast. The queue model is a simplified educational mechanism and its "
        "capacity assumptions must be calibrated against observations."
    )

# ------------------------------ Sidebar --------------------------------------
st.sidebar.header("1 · Road and data")
road_name = st.sidebar.text_input("Road section", "A13 – Delft-Noord to Delft")
direction = st.sidebar.selectbox("Direction", ["Towards Rotterdam", "Towards The Hague", "Other / not yet fixed"])
data_mode = st.sidebar.radio(
    "Traffic data source",
    ["Live NDW feed (experimental parser)", "INWEVA 2024 annual data", "Manual / uploaded profile"],
    index=2,
)

live_flow_vph: float | None = None
live_data_status = "Not connected"
live_site_details = None
inweva_selected = None
baseline_default = 3200.0

if data_mode == "Live NDW feed (experimental parser)":
    st.sidebar.caption("NDW publishes minute-based speed and intensity measurements. The app attempts to read the public DATEX II feed.")
    auto_refresh = st.sidebar.checkbox("Auto-refresh live feed every 60 seconds", value=False)
    if auto_refresh:
        try:
            from streamlit_autorefresh import st_autorefresh
            st_autorefresh(interval=60_000, key="ndw_auto_refresh")
        except Exception:
            st.sidebar.warning("Install streamlit-autorefresh to enable automatic refresh. Manual refresh remains available.")
    site_search = st.sidebar.text_input("Find measurement site (e.g. A13 or Delft)", "A13")
    manual_site_id = st.sidebar.text_input("Or enter an NDW measurement-site ID", "")
    fetch_live = st.sidebar.button("Fetch latest NDW data", type="primary", use_container_width=True)
    if fetch_live or st.session_state.get("ndw_last_fetch", False):
        try:
            with st.spinner("Connecting to NDW and reading the latest feed..."):
                live_df, site_map, feed_version, feed_modified = fetch_ndw_live()
            if not live_df.empty:
                available_site_ids = sorted(live_df["site_id"].dropna().astype(str).unique().tolist())
                matching = []
                needle = site_search.lower().strip()
                for sid in available_site_ids:
                    meta = site_map.get(sid, {})
                    haystack = (sid + " " + meta.get("name", "") + " " + meta.get("description", "")).lower()
                    if not needle or needle in haystack:
                        matching.append(sid)
                if not matching:
                    matching = available_site_ids[:]
                    st.warning("No site matched the text filter. Showing all parsed sites; choose a site ID manually.")
                choices = matching[:500]
                if manual_site_id.strip():
                    selected_site = manual_site_id.strip()
                    if selected_site not in available_site_ids:
                        st.sidebar.warning("The entered site ID is not in the latest downloaded feed.")
                else:
                    selected_site = st.sidebar.selectbox(
                        "NDW measurement site ID",
                        choices,
                        format_func=lambda sid: f"{site_map.get(sid, {}).get('name', sid)} [{sid}]",
                    )
                site_rows = live_df[live_df["site_id"].astype(str) == str(selected_site)].copy()
                if not site_rows.empty:
                    site_rows["timestamp_parsed"] = pd.to_datetime(site_rows["timestamp"], errors="coerce", utc=True)
                    latest_time = site_rows["timestamp_parsed"].max()
                    if pd.notna(latest_time):
                        site_rows = site_rows[site_rows["timestamp_parsed"] == latest_time]
                    flow_values = site_rows.loc[site_rows["kind"] == "flow_veh_h", "value"]
                    speed_values = site_rows.loc[site_rows["kind"] == "speed_kmh", "value"]
                    if not flow_values.empty:
                        # Do not silently sum detector/lane measurements: report a mean
                        # per site to avoid duplicate detector values. User should validate
                        # whether the chosen site is lane-level or carriageway-level.
                        live_flow_vph = float(flow_values.mean())
                    meta = site_map.get(selected_site, {})
                    live_site_details = {
                        "site_id": selected_site,
                        "name": meta.get("name", selected_site),
                        "time": str(latest_time) if pd.notna(latest_time) else "Not parsed",
                        "flow": live_flow_vph,
                        "speed": float(speed_values.mean()) if not speed_values.empty else None,
                        "feed": feed_version,
                        "modified": feed_modified,
                        "description": meta.get("description", ""),
                    }
                    if live_flow_vph is not None:
                        st.session_state["live_flow_vph"] = live_flow_vph
                        st.session_state["live_site_details"] = live_site_details
                        st.session_state["ndw_last_fetch"] = True
                        live_data_status = "Connected"
                    else:
                        st.warning("The site was found, but the parser did not recognise a flow value. Use manual input or upload data.")
                else:
                    st.warning("No numeric observations were found for the selected site.")
            else:
                st.warning("The NDW file was downloaded but did not contain recognised measurements.")
        except Exception as exc:
            st.error(f"NDW connection/parser issue: {exc}")
            st.caption("The live feed is public, but its XML structure may change. Use INWEVA or manual input as a fallback.")

    if st.session_state.get("live_flow_vph") is not None:
        live_flow_vph = float(st.session_state["live_flow_vph"])
        live_site_details = st.session_state.get("live_site_details")
        live_data_status = "Latest successful NDW snapshot loaded"
        st.sidebar.success(f"Latest parsed flow: {live_flow_vph:,.0f} vehicles/hour")
        st.sidebar.caption("Confirm in NDW metadata whether this detector value represents one lane or a full carriageway before using it as a road-wide baseline.")
    else:
        st.sidebar.info("No live value loaded yet. You can still run the model with a manual baseline.")

elif data_mode == "INWEVA 2024 annual data":
    st.sidebar.caption("INWEVA is annual/historical road-section intensity data, not a live feed. The app searches the public ArcGIS service for A13 records.")
    inweva_search = st.sidebar.text_input("Filter A13 road section / description", "Delft")
    load_inweva = st.sidebar.button("Load INWEVA A13 records", type="primary", use_container_width=True)
    if load_inweva or st.session_state.get("inweva_loaded", False):
        try:
            with st.spinner("Downloading INWEVA 2024 A13 records..."):
                inweva_df = fetch_inweva_a13()
            if inweva_df.empty:
                st.warning("No A13 records were found in the returned INWEVA layer. Try the live NDW option or upload a data extract.")
            else:
                text_cols = [c for c in ["vbn_oms_tx", "vbn_oms_bp", "wegnrhm_b", "wegnrhm_e"] if c in inweva_df.columns]
                mask = inweva_df[text_cols].fillna("").astype(str).agg(" ".join, axis=1).str.contains(inweva_search, case=False, regex=False)
                choices_df = inweva_df[mask] if mask.any() else inweva_df
                if choices_df.empty:
                    choices_df = inweva_df
                labels = []
                for idx, row in choices_df.iterrows():
                    desc = str(row.get("vbn_oms_tx", "A13 road segment"))
                    bp = str(row.get("vbn_oms_bp", ""))
                    labels.append(f"{idx}: {desc} {bp} | daily avg {row.get('al_e_wr', 'n/a')}")
                chosen_label = st.sidebar.selectbox("INWEVA road section", labels)
                chosen_idx = int(chosen_label.split(":", 1)[0])
                selected_row = choices_df.loc[chosen_idx]
                # al_os_wr is the total motor-vehicle intensity during the morning peak
                # period 07:00–09:00; use /2 as a rough hourly peak baseline.
                morning_total = safe_float(selected_row.get("al_os_wr"))
                if morning_total and morning_total > 0:
                    baseline_default = morning_total / 2.0
                    st.session_state["inweva_baseline"] = baseline_default
                    st.session_state["inweva_selected"] = selected_row.to_dict()
                    st.session_state["inweva_loaded"] = True
                    inweva_selected = selected_row.to_dict()
                    st.sidebar.success(f"Morning peak hourly average: {baseline_default:,.0f} vehicles/hour")
                    st.sidebar.caption("Derived from the INWEVA 07:00–09:00 morning-peak total divided by two. This is an average rate, not a 15-minute profile.")
                else:
                    st.warning("The selected record has no usable morning peak intensity (al_os_wr). Try another section.")
        except Exception as exc:
            st.error(f"Could not load INWEVA data: {exc}")
    if st.session_state.get("inweva_baseline"):
        baseline_default = float(st.session_state["inweva_baseline"])
        inweva_selected = st.session_state.get("inweva_selected")

else:
    st.sidebar.caption("Use a measured baseline or upload a CSV profile. A template is included in the download package.")

# ------------------------------ Model inputs ---------------------------------
st.sidebar.header("2 · Model settings")
if live_flow_vph is not None and data_mode.startswith("Live"):
    use_live = st.sidebar.checkbox("Use latest NDW flow as baseline", value=True)
else:
    use_live = False

manual_baseline = st.sidebar.number_input(
    "Baseline peak traffic demand (vehicles/hour, per direction)",
    min_value=50,
    max_value=12000,
    value=int(round(live_flow_vph if (use_live and live_flow_vph) else baseline_default)),
    step=50,
    help="Use a consistent direction and road section. If a live NDW measurement is lane-specific, do not treat it as a full carriageway total without aggregation.",
)

lanes = st.sidebar.number_input("Existing lanes in this direction", min_value=1, max_value=6, value=2, step=1)
capacity_per_lane = st.sidebar.number_input(
    "Assumed capacity per lane (vehicles/hour)",
    min_value=500,
    max_value=3000,
    value=1800,
    step=50,
    help="This is an editable model assumption, not a direct PDOK or NDW measurement. Calibrate/test it using observed conditions and credible traffic-engineering references.",
)
added_lanes = st.sidebar.number_input("Extra lanes in intervention scenario", min_value=0, max_value=3, value=1, step=1)
interval_minutes = st.sidebar.select_slider("Simulation time step", options=[5, 10, 15, 30], value=15)

st.sidebar.header("3 · Future scenarios")
target_year = st.sidebar.selectbox("Future year", [2040, 2050, 2060], index=1)
use_illustrative = st.sidebar.checkbox("Use illustrative growth assumptions", value=True)
if not use_illustrative:
    st.sidebar.caption("Enter growth factors from the selected PBL WLO indicator. The numbers below are user inputs, not auto-downloaded official values.")
growth_values: dict[str, float] = {}
for scenario in SCENARIOS:
    default_growth = ILLUSTRATIVE_GROWTH[scenario] if use_illustrative else 0.0
    growth_values[scenario] = st.sidebar.number_input(
        f"{scenario} growth (%)",
        min_value=-50.0,
        max_value=150.0,
        value=float(default_growth),
        step=1.0,
        key=f"growth_{scenario}_{target_year}_{use_illustrative}",
    )

# ------------------------------ Main data status -----------------------------
col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Study road", "A13", help=road_name)
col_b.metric("Future year", str(target_year))
col_c.metric("Baseline flow", f"{manual_baseline:,.0f} veh/h")
col_d.metric("Road capacity", f"{lanes * capacity_per_lane:,.0f} veh/h")

if data_mode.startswith("Live"):
    if live_site_details:
        st.success(
            f"NDW snapshot loaded · {live_site_details.get('name')} · "
            f"site {live_site_details.get('site_id')} · measurement time: {live_site_details.get('time')} · "
            f"feed: {live_site_details.get('feed')}"
        )
        if live_site_details.get("speed") is not None:
            st.caption(f"Latest parsed speed: {live_site_details['speed']:.1f} km/h. Verify the measurement-site definition before treating this as representative for the entire road section.")
    else:
        st.info("Live NDW is selected, but no current measurement has been loaded. The simulation currently uses the baseline value shown in the sidebar.")
elif data_mode.startswith("INWEVA") and inweva_selected:
    st.success("INWEVA 2024 data loaded. This is annual/historical intensity data, not a real-time update.")
    st.caption(f"Selected road record: {inweva_selected.get('vbn_oms_tx', 'A13 segment')} · Source: {inweva_selected.get('bron', 'Rijkswaterstaat INWEVA 2024')}")
else:
    st.info("Manual / demo baseline. Replace with an observed NDW or INWEVA value before using the results as an evidence-based case study.")

# Profile upload and editable profile
with st.expander("Traffic demand profile (15-minute shape)", expanded=False):
    st.write("The queue model needs demand over time, not just one daily/hourly total. Upload a CSV with a `demand_factor` column (e.g. 0.8, 0.9, 1.1...) or a `flow_veh_h` column. Without an upload, the model uses an illustrative two-hour peak profile.")
    profile_file = st.file_uploader("Upload 15-minute demand profile CSV (optional)", type=["csv"])
    uploaded_profile = parse_uploaded_profile(profile_file) if profile_file is not None else None
    if uploaded_profile:
        st.success(f"Loaded {len(uploaded_profile)} profile steps from CSV.")
        profile = [float(x) for x in uploaded_profile]
    else:
        profile = make_default_profile()
        st.caption("Using illustrative profile: " + ", ".join(f"{x:.2f}" for x in profile))
    if profile:
        profile_preview = pd.DataFrame({"Step": range(1, len(profile) + 1), "Demand factor": profile})
        st.dataframe(profile_preview, use_container_width=True, hide_index=True)

# profile is defined in expander above; create fallback when expander not interacted.
if "profile" not in locals():
    profile = make_default_profile()

# ------------------------------ Simulation -----------------------------------
summary, details = simulate_scenario_set(
    base_demand_vph=float(manual_baseline),
    lanes_existing=int(lanes),
    capacity_per_lane_vph=float(capacity_per_lane),
    profile=profile,
    growths=growth_values,
    added_lanes=int(added_lanes),
    interval_minutes=int(interval_minutes),
)

st.subheader("Scenario comparison")
st.caption("Each scenario is simulated over the selected peak-period profile. The extra-lane case is a hypothetical intervention, not an approved road project.")

summary_display = summary.copy()
summary_display["Peak capacity utilisation (%)"] = summary_display["Peak capacity utilisation (%)"].map(lambda x: f"{x:.1f}%")
summary_display["Maximum queue (vehicles)"] = summary_display["Maximum queue (vehicles)"].map(lambda x: f"{x:,.0f}")
summary_display["Total modelled delay (vehicle-hours)"] = summary_display["Total modelled delay (vehicle-hours)"].map(lambda x: f"{x:,.1f}")
st.dataframe(summary_display, use_container_width=True, hide_index=True)

left, right = st.columns(2)
with left:
    selected_scenario = st.selectbox("Choose a WLO scenario to inspect", SCENARIOS, index=2)
with right:
    selected_intervention = st.radio("Road capacity", ["Existing capacity", f"+{int(added_lanes)} lane(s)"], horizontal=True)

selected_key = f"{selected_scenario} | {selected_intervention}"
selected_result = details[selected_key]

plot_df = selected_result.copy()
fig_queue = go.Figure()
fig_queue.add_trace(go.Scatter(x=plot_df["Time step"], y=plot_df["Queue at end (vehicles)"], mode="lines+markers", name="Queue at end", line=dict(width=3)))
fig_queue.update_layout(title="Simulated queue over the peak period", xaxis_title="Time from start", yaxis_title="Vehicles in queue", height=340, margin=dict(l=20, r=20, t=55, b=20))

fig_demand = go.Figure()
fig_demand.add_trace(go.Scatter(x=plot_df["Time step"], y=plot_df["Traffic demand (veh/h)"], mode="lines+markers", name="Traffic demand"))
fig_demand.add_trace(go.Scatter(x=plot_df["Time step"], y=plot_df["Road capacity (veh/h)"], mode="lines", name="Road capacity", line=dict(dash="dash")))
fig_demand.update_layout(title="Traffic demand versus road capacity", xaxis_title="Time from start", yaxis_title="Vehicles/hour", height=340, margin=dict(l=20, r=20, t=55, b=20))

chart1, chart2 = st.columns(2)
with chart1:
    st.plotly_chart(fig_queue, use_container_width=True)
with chart2:
    st.plotly_chart(fig_demand, use_container_width=True)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Peak queue", f"{selected_result['Queue at end (vehicles)'].max():,.0f} vehicles")
k2.metric("Peak capacity use", f"{selected_result['Capacity utilisation (%)'].max():.1f}%")
k3.metric("Modelled delay", f"{selected_result['Delay (vehicle-hours)'].sum():,.1f} vehicle-hours")
k4.metric("Intervals above capacity", f"{int((selected_result['Excess demand (veh/h)'] > 0).sum())} / {len(selected_result)}")

with st.expander("Show the 15-minute simulation calculations"):
    st.dataframe(selected_result, use_container_width=True, hide_index=True)

csv = selected_result.to_csv(index=False).encode("utf-8")
st.download_button("Download selected simulation as CSV", data=csv, file_name="a13_digital_twin_simulation.csv", mime="text/csv")

# ------------------------------ Model notes ----------------------------------
st.subheader("Model assumptions and limitations")
st.markdown(
    "- The simulation uses a **point-queue model**: arrivals above the discharge capacity remain in a queue and carry over to the next time step.\n"
    "- The model represents one direction at a time. Repeat it for the opposite direction if needed.\n"
    "- The traffic profile is illustrative unless the user uploads a measured 15-minute profile. A single live detector value is a snapshot, not a full peak-hour profile.\n"
    "- The WLO growth values shown by default are **illustrative placeholders**, not official PBL growth estimates. Replace them with factors derived from the exact WLO mobility indicator and baseline year used in the study.\n"
    "- Capacity per lane is an assumption. It should be supported by a traffic-engineering reference and tested in a sensitivity analysis.\n"
    "- A queue in this simplified model indicates demand pressure; it is not a full simulation of shockwaves, lane changing, ramp merging or spillback."
)

st.markdown("---")
st.caption(
    "Data sources: NDW Open Data (DATEX II speeds and intensities); Rijkswaterstaat INWEVA 2024; "
    "PDOK/Rijkswaterstaat Weggegevens; PBL WLO 2025. This is a student prototype and not an operational traffic-management tool."
)
