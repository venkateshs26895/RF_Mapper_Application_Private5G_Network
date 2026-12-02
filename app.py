import io
import re
import html
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap, Fullscreen
from streamlit_folium import st_folium
import matplotlib.pyplot as plt

# ============================================================
# 5G PRIVATE NETWORK RF DRIVE TEST ANALYTICS
# ============================================================

st.set_page_config(
    page_title="5G Private Network RF Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {
    background: #f6f8fb; border: 1px solid #e5eaf1;
    padding: 12px 14px; border-radius: 10px;
}
[data-testid="stMetricLabel"] {font-size: 0.82rem;}
[data-testid="stMetricValue"] {font-size: 1.55rem;}
section[data-testid="stSidebar"] {min-width: 285px; max-width: 330px;}
div[data-testid="stTabs"] button {font-weight: 600;}
</style>
""", unsafe_allow_html=True)

st.title("📡 5G Private Network RF Mapper")
st.caption(
    "Drive-test coverage • RF quality • Cell analysis • Mobility • Export"
)

# ------------------------- helpers -------------------------

def norm_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

def find_col(columns, aliases):
    lookup = {norm_name(c): c for c in columns}
    for alias in aliases:
        key = norm_name(alias)
        if key in lookup:
            return lookup[key]
    return None

def find_rf_col(columns, aliases):
    # Prefer an exact canonical column name, then known source aliases.
    return find_col(columns, aliases)

def numeric_series(series):
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce"
    )

def safe_unique(series):
    vals = series.dropna().astype(str).str.strip()
    vals = vals[vals.ne("")].unique().tolist()
    return sorted(vals, key=lambda x: x.lower())

def choose_filter(label, series, key):
    values = safe_unique(series)
    if not values:
        return []
    return st.sidebar.multiselect(
        label, options=values, default=[], key=key,
        help="Leave empty to include all values."
    )

def rf_quality(value, parameter):
    p = parameter.upper()
    if pd.isna(value):
        return "Unknown"
    if p == "RSRP":
        return "Excellent" if value >= -80 else "Good" if value >= -90 else "Fair" if value >= -100 else "Poor"
    if p == "RSRQ":
        return "Excellent" if value >= -10 else "Good" if value >= -15 else "Fair" if value >= -20 else "Poor"
    if p == "SINR":
        return "Excellent" if value >= 20 else "Good" if value >= 13 else "Fair" if value >= 0 else "Poor"
    if p == "RSSI":
        return "Excellent" if value >= -65 else "Good" if value >= -75 else "Fair" if value >= -85 else "Poor"
    return "Unclassified"

def rf_color(value, parameter):
    grade = rf_quality(value, parameter)
    return {
        "Excellent": "#16a34a",
        "Good": "#84cc16",
        "Fair": "#f59e0b",
        "Poor": "#dc2626",
    }.get(grade, "#64748b")

def metric_value(frame, col, operation="mean", decimals=1):
    if not col or col not in frame.columns:
        return "—"
    vals = numeric_series(frame[col]).dropna()
    if vals.empty:
        return "—"
    value = vals.mean() if operation == "mean" else vals.min() if operation == "min" else vals.max()
    return f"{value:.{decimals}f}"

def make_excel(sheets):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet_name, dataframe in sheets.items():
            safe_name = str(sheet_name)[:31]
            dataframe.to_excel(writer, sheet_name=safe_name, index=False)
    output.seek(0)
    return output.getvalue()

def make_map(data, lat_col, lon_col, param_col, param_name, cell_col=None,
             pci_col=None, band_col=None, plmn_col=None, time_col=None,
             show_heat=True, show_points=True, show_route=True):
    center = [data[lat_col].mean(), data[lon_col].mean()]
    m = folium.Map(
        location=center, zoom_start=14, control_scale=True,
        tiles="OpenStreetMap", prefer_canvas=True
    )
    Fullscreen(position="topright").add_to(m)
    # Fit the map to all valid measurement locations.
    bounds = data[[lat_col, lon_col]].dropna().values.tolist()
    if bounds:
        m.fit_bounds(bounds, padding=(25, 25))

    if show_heat:
        # Heatmap intensity is a quality score based on fixed engineering bands,
        # not min/max normalization of the current upload.
        heat = []
        for _, row in data.iterrows():
            value = row[param_col]
            grade = rf_quality(value, param_name)
            weight = {"Excellent": 1.0, "Good": 0.75, "Fair": 0.45, "Poor": 0.2}.get(grade, 0.1)
            heat.append([row[lat_col], row[lon_col], weight])
        if heat:
            HeatMap(heat, radius=14, blur=18, min_opacity=0.35, max_zoom=18).add_to(m)

    if show_route and len(data) > 1:
        route_data = data
        if time_col and time_col in data.columns:
            route_data = data.sort_values(time_col)
        coords = route_data[[lat_col, lon_col]].dropna().values.tolist()
        if len(coords) > 1:
            folium.PolyLine(coords, color="#2563eb", weight=3, opacity=0.75,
                            tooltip="Drive-test route").add_to(m)
            folium.Marker(coords[0], tooltip="Start",
                          icon=folium.Icon(color="green", icon="play")).add_to(m)
            folium.Marker(coords[-1], tooltip="End",
                          icon=folium.Icon(color="red", icon="stop")).add_to(m)

    if show_points:
        for _, row in data.iterrows():
            value = row[param_col]
            details = [
                f"<b>{html.escape(param_name)}:</b> {value:.2f}",
                f"<b>Latitude:</b> {row[lat_col]:.6f}",
                f"<b>Longitude:</b> {row[lon_col]:.6f}",
            ]
            for label, col in [
                ("PLMN", plmn_col), ("Cell ID", cell_col), ("PCI", pci_col), ("Band", band_col)
            ]:
                if col and col in data.columns and pd.notna(row[col]):
                    details.append(f"<b>{label}:</b> {html.escape(str(row[col]))}")
            popup = folium.Popup("<br>".join(details), max_width=330)
            folium.CircleMarker(
                [row[lat_col], row[lon_col]], radius=5,
                color=rf_color(value, param_name), fill=True,
                fill_color=rf_color(value, param_name), fill_opacity=0.9,
                weight=1, popup=popup,
                tooltip=f"{param_name}: {value:.1f}"
            ).add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    return m

# ------------------------- upload -------------------------

uploaded = st.file_uploader(
    "Upload a drive-test file (Gyokov TXT, CSV or Excel)",
    type=["txt", "csv", "xlsx", "xls"],
    help="Gyokov Pro tab-separated TXT is supported, along with CSV and Excel files."
)

if uploaded is None:
    st.info("Upload an RF log to begin. The dashboard will detect common G-Net Track, Gyokov and normalized RF column names.")
    st.markdown("""
    **Supported upload formats:** Gyokov Pro tab-separated `.txt`, `.csv`, `.xlsx` and `.xls`.

    **Recognized RF source mappings**
    - RSRP: `RSRP`, `Level`, `SecondCell_RSRP`, `CSI_RSRP`
    - RSSI: `RSSI`, `LTERSSI`
    - RSRQ: `RSRQ`, `Qual`, `SecondCell_RSRQ`, `CSI_RSRQ`
    - SINR: `SINR`, `SNR`, `SecondCell_SNR`, `CSI_SNR`
    - Cell identity: `CellID`, `Cell ID`, `NCI`, `ECI`, `XCI`
    """)
    st.stop()

try:
    filename = uploaded.name.lower()
    if filename.endswith(".txt"):
        # Gyokov Pro exports are normally tab-separated. Detect common delimiters
        # from the first line so TXT variants can also be imported safely.
        sample = uploaded.getvalue()[:8192]
        try:
            sample_text = sample.decode("utf-8-sig")
        except UnicodeDecodeError:
            sample_text = sample.decode("latin-1", errors="replace")
        first_line = sample_text.splitlines()[0] if sample_text.splitlines() else ""
        delimiter = "\t" if first_line.count("\t") >= max(first_line.count(","), first_line.count(";")) else (";" if first_line.count(";") > first_line.count(",") else ",")
        uploaded.seek(0)
        try:
            raw_df = pd.read_csv(uploaded, sep=delimiter, low_memory=False, encoding="utf-8-sig")
        except UnicodeDecodeError:
            uploaded.seek(0)
            raw_df = pd.read_csv(uploaded, sep=delimiter, low_memory=False, encoding="latin-1")
    elif filename.endswith(".csv"):
        try:
            raw_df = pd.read_csv(uploaded, low_memory=False)
        except UnicodeDecodeError:
            uploaded.seek(0)
            raw_df = pd.read_csv(uploaded, encoding="latin-1", low_memory=False)
    else:
        raw_df = pd.read_excel(uploaded)
except Exception as exc:
    st.error(f"Could not read the uploaded file: {exc}")
    st.stop()

raw_df.columns = [str(c).strip() for c in raw_df.columns]
if raw_df.empty:
    st.error("The uploaded file contains no data rows.")
    st.stop()

st.success(f"Loaded **{uploaded.name}** — {len(raw_df):,} rows and {len(raw_df.columns):,} columns.")

# ------------------------- column detection -------------------------

cols = raw_df.columns.tolist()
mapping = {
    "PLMN": find_col(cols, ["PLMN", "PLMN ID", "Operator", "Operatorname"]),
    "Cell ID": find_col(cols, ["Cell ID", "CellID", "NR Cell ID", "NCI", "ECI", "XCI", "CGI"]),
    "PCI": find_col(cols, ["PCI", "Physical Cell ID", "Physical_Cell_ID"]),
    "TAC": find_col(cols, ["TAC", "Tracking Area Code", "LAC"]),
    "ARFCN": find_col(cols, ["NR ARFCN", "ARFCN", "EARFCN"]),
    "Band": find_col(cols, ["Band", "NR Band", "LTE Band"]),
    "Latitude": find_col(cols, ["Latitude", "Lat"]),
    "Longitude": find_col(cols, ["Longitude", "Lon", "Long", "Lng"]),
    "Timestamp": find_col(cols, ["Timestamp", "DateTime", "Date Time", "TimeStamp_Original"]),
    "Date": find_col(cols, ["Date"]),
    "Time": find_col(cols, ["Time"]),
    "Speed": find_col(cols, ["Speed", "Speed_kmh", "Velocity"]),
    "Event": find_col(cols, ["Event", "EVENT", "Details", "EVENT_DETAILS"]),
    "Technology": find_col(cols, ["NetworkTech", "Network Technology", "Technology", "Mode"]),
    "CQI": find_col(cols, ["CQI", "Channel Quality Indicator"]),
    "DL Throughput": find_col(cols, ["DL bitrate", "DL_bitrate", "DL Throughput", "Download"]),
    "UL Throughput": find_col(cols, ["UL bitrate", "UL_bitrate", "UL Throughput", "Upload"]),
    "Ping": find_col(cols, ["Ping", "PING", "Ping_ms", "Latency"]),
    "Device": find_col(cols, ["Device", "DEVICE", "Phone Model", "Model"]),
    "Operator": find_col(cols, ["Operatorname", "Operator", "Network Operator"]),
}
neighbour_cols = {
    "Neighbour RSRP": find_col(cols, ["SecondCell_RSRP", "Neighbor_RSRP", "Neighbour_RSRP"]),
    "Neighbour RSRQ": find_col(cols, ["SecondCell_RSRQ", "Neighbor_RSRQ", "Neighbour_RSRQ"]),
    "Neighbour SINR": find_col(cols, ["SecondCell_SNR", "SecondCell_SINR", "Neighbor_SINR", "Neighbour_SINR"]),
    "CSI RSRP": find_col(cols, ["CSI_RSRP"]),
    "CSI RSRQ": find_col(cols, ["CSI_RSRQ"]),
    "CSI SINR": find_col(cols, ["CSI_SNR", "CSI_SINR"]),
}
rf_candidates = {
    "RSRP": ["RSRP", "Level"],
    "RSSI": ["RSSI", "LTERSSI"],
    "RSRQ": ["RSRQ", "Qual"],
    "SINR": ["SINR", "SNR"],
}
rf_source_cols = {name: find_rf_col(cols, aliases) for name, aliases in rf_candidates.items()}
available_rf = [name for name, col in rf_source_cols.items() if col]

# If canonical field is absent, use the first matching neighbour/CSI field as a fallback.
for canonical, aliases in {
    "RSRP": ["SecondCell_RSRP", "CSI_RSRP"],
    "RSRQ": ["SecondCell_RSRQ", "CSI_RSRQ"],
    "SINR": ["SecondCell_SNR", "CSI_SNR"],
}.items():
    if canonical not in available_rf:
        fallback = find_col(cols, aliases)
        if fallback:
            rf_source_cols[canonical] = fallback
            available_rf.append(canonical)

with st.expander("Detected source columns", expanded=False):
    detect_rows = [{"Dashboard field": k, "Detected source column": v or "Not detected"} for k, v in mapping.items()]
    detect_rows += [{"Dashboard field": k, "Detected source column": rf_source_cols.get(k) or "Not detected"} for k in rf_candidates]
    detect_rows += [{"Dashboard field": k, "Detected source column": v or "Not detected"} for k, v in neighbour_cols.items()]
    st.dataframe(pd.DataFrame(detect_rows), hide_index=True, use_container_width=True)
    st.caption("For G-Net/Gyokov files, Level is treated as RSRP, Qual as RSRQ, SNR as SINR and LTERSSI as RSSI.")

lat_col, lon_col = mapping["Latitude"], mapping["Longitude"]
if not lat_col or not lon_col:
    st.error("Latitude and Longitude columns are required for map plotting. Please check the uploaded file headers.")
    st.stop()
if not available_rf:
    st.error("No supported RF parameter was detected. Expected RSRP/Level, RSSI/LTERSSI, RSRQ/Qual or SINR/SNR.")
    st.stop()

# Work on a copy. Keep unfiltered data available so filter options remain stable.
df = raw_df.copy()
df[lat_col] = numeric_series(df[lat_col])
df[lon_col] = numeric_series(df[lon_col])
valid_gps_mask = (
    df[lat_col].between(-90, 90) &
    df[lon_col].between(-180, 180) &
    df[lat_col].notna() & df[lon_col].notna()
)
gps_count = int(valid_gps_mask.sum())
df = df.loc[valid_gps_mask].copy()
if df.empty:
    st.error("No valid GPS coordinates were found.")
    st.stop()

# Numeric conversions for RF and throughput fields
for canonical, source_col in rf_source_cols.items():
    if source_col:
        df[source_col] = numeric_series(df[source_col])
for key in ["DL Throughput", "UL Throughput", "Ping", "Speed", "CQI"]:
    col = mapping.get(key)
    if col:
        df[col] = numeric_series(df[col])
for col in neighbour_cols.values():
    if col:
        df[col] = numeric_series(df[col])

# Create a parsed timestamp where possible
time_col = mapping["Timestamp"]
if time_col:
    df["_parsed_time"] = pd.to_datetime(df[time_col], errors="coerce", dayfirst=True)
elif mapping["Date"] and mapping["Time"]:
    df["_parsed_time"] = pd.to_datetime(
        df[mapping["Date"]].astype(str) + " " + df[mapping["Time"]].astype(str),
        errors="coerce", dayfirst=True
    )
else:
    df["_parsed_time"] = pd.NaT

# ------------------------- sidebar filters -------------------------

st.sidebar.title("🔎 Network Filters")
st.sidebar.caption("Filters apply to the map, KPIs, charts and records.")

filtered = df.copy()
filter_fields = [
    ("PLMN", mapping["PLMN"], "flt_plmn"),
    ("Technology", mapping["Technology"], "flt_tech"),
    ("Band", mapping["Band"], "flt_band"),
    ("Cell ID", mapping["Cell ID"], "flt_cell"),
    ("PCI", mapping["PCI"], "flt_pci"),
    ("TAC / LAC", mapping["TAC"], "flt_tac"),
    ("ARFCN", mapping["ARFCN"], "flt_arfcn"),
]
for label, col, key in filter_fields:
    if col and col in df.columns:
        selected = choose_filter(label, df[col], key)
        if selected:
            filtered = filtered[filtered[col].astype(str).str.strip().isin(selected)]

if filtered.empty:
    st.warning("No rows remain after applying network filters. Clear one or more filters.")
    st.stop()

# Date range filter only when timestamps were parsed
if filtered["_parsed_time"].notna().any():
    valid_times = filtered["_parsed_time"].dropna()
    start_date, end_date = valid_times.min().date(), valid_times.max().date()
    date_range = st.sidebar.date_input(
        "Drive-test date range", value=(start_date, end_date),
        min_value=start_date, max_value=end_date
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_dt = pd.Timestamp(date_range[0])
        end_dt = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        filtered = filtered[
            filtered["_parsed_time"].isna() |
            filtered["_parsed_time"].between(start_dt, end_dt)
        ]

st.sidebar.markdown("---")
st.sidebar.subheader("📈 RF Parameter")
selected_param = st.sidebar.selectbox("Display parameter", available_rf, index=0)
selected_col = rf_source_cols[selected_param]
filtered[selected_col] = numeric_series(filtered[selected_col])
filtered = filtered[filtered[selected_col].notna()].copy()

if filtered.empty:
    st.warning(f"No valid {selected_param} measurements remain after filtering.")
    st.stop()

# Thresholds and custom range
thresholds = {
    "RSRP": (-80, -90, -100),
    "RSRQ": (-10, -15, -20),
    "SINR": (20, 13, 0),
    "RSSI": (-65, -75, -85),
}
excellent, good, fair = thresholds.get(selected_param, (None, None, None))
st.sidebar.subheader("⚡ Signal quality filter")
quality_options = ["All", "Excellent", "Good", "Fair", "Poor"]
quality_choice = st.sidebar.selectbox("Quality category", quality_options, index=0)
if quality_choice != "All":
    filtered = filtered[
        filtered[selected_col].apply(lambda v: rf_quality(v, selected_param) == quality_choice)
    ]
if filtered.empty:
    st.warning("No measurements match the selected RF quality category.")
    st.stop()

vmin, vmax = float(filtered[selected_col].min()), float(filtered[selected_col].max())
if vmin < vmax:
    value_range = st.sidebar.slider(
        f"{selected_param} value range",
        min_value=float(np.floor(vmin * 10) / 10),
        max_value=float(np.ceil(vmax * 10) / 10),
        value=(vmin, vmax),
    )
    filtered = filtered[filtered[selected_col].between(value_range[0], value_range[1])]
if filtered.empty:
    st.warning("No measurements match the selected RF value range.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.subheader("🗺️ Map layers")
show_heat = st.sidebar.checkbox("RF quality heatmap", value=True)
show_points = st.sidebar.checkbox("Individual RF points", value=True)
show_route = st.sidebar.checkbox("Drive-test route", value=True)

# ------------------------- KPI overview -------------------------

st.markdown("### Network performance overview")
total_rows = len(raw_df)
mapped_rows = len(filtered)
avg_rsrp = metric_value(filtered, rf_source_cols.get("RSRP"), "mean")
avg_rsrq = metric_value(filtered, rf_source_cols.get("RSRQ"), "mean")
avg_sinr = metric_value(filtered, rf_source_cols.get("SINR"), "mean")
avg_rssi = metric_value(filtered, rf_source_cols.get("RSSI"), "mean")
unique_cells = filtered[mapping["Cell ID"]].nunique() if mapping["Cell ID"] else None
unique_plmns = filtered[mapping["PLMN"]].nunique() if mapping["PLMN"] else None
gps_pct = (gps_count / total_rows * 100) if total_rows else 0

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Uploaded records", f"{total_rows:,}")
k2.metric("Filtered GPS points", f"{mapped_rows:,}")
k3.metric("Average RSRP", f"{avg_rsrp} dBm" if avg_rsrp != "—" else "—")
k4.metric("Average RSRQ", f"{avg_rsrq} dB" if avg_rsrq != "—" else "—")
k5.metric("Average SINR", f"{avg_sinr} dB" if avg_sinr != "—" else "—")
k6.metric("Detected cells", f"{unique_cells:,}" if unique_cells is not None else "—")

k7, k8, k9, k10, k11, k12 = st.columns(6)
k7.metric("Average RSSI", f"{avg_rssi} dBm" if avg_rssi != "—" else "—")
k8.metric("GPS-valid records", f"{gps_count:,} ({gps_pct:.1f}%)")
k9.metric("PLMNs detected", f"{unique_plmns:,}" if unique_plmns is not None else "—")
k10.metric(f"Average {selected_param}", f"{filtered[selected_col].mean():.2f}")
cqi_col = mapping.get("CQI")
k11.metric("Average CQI", f"{numeric_series(filtered[cqi_col]).mean():.1f}" if cqi_col and numeric_series(filtered[cqi_col]).notna().any() else "—")
event_col_for_kpi = mapping.get("Event")
event_count_for_kpi = int(filtered[event_col_for_kpi].notna().sum()) if event_col_for_kpi else 0
k12.metric("Event records", f"{event_count_for_kpi:,}" if event_col_for_kpi else "—")

# ------------------------- tabs -------------------------

tab_overview, tab_map, tab_analytics, tab_mobility, tab_records, tab_quality, tab_export = st.tabs([
    "📊 Overview", "🗺️ RF Coverage Map", "📈 RF Analytics",
    "🚗 Mobility", "📋 Measurements", "🧪 Data Quality", "⬇️ Export"
])

with tab_overview:
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### Selected RF parameter distribution")
        fig, ax = plt.subplots(figsize=(8, 3.3))
        ax.hist(filtered[selected_col].dropna(), bins=20, edgecolor="white")
        ax.set_xlabel(f"{selected_param} ({'dBm' if selected_param in ['RSRP','RSSI'] else 'dB'})")
        ax.set_ylabel("Measurement count")
        ax.grid(axis="y", alpha=0.25)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        st.markdown("#### Signal quality breakdown")
        quality_counts = filtered[selected_col].apply(lambda v: rf_quality(v, selected_param)).value_counts()
        quality_order = ["Excellent", "Good", "Fair", "Poor"]
        quality_counts = quality_counts.reindex(quality_order, fill_value=0)
        st.dataframe(
            pd.DataFrame({"Quality": quality_counts.index, "Records": quality_counts.values}),
            hide_index=True, use_container_width=True
        )
        st.caption("Quality bands are indicative engineering thresholds. Adjust them to your project acceptance criteria.")
    st.markdown("#### Detected network information")
    info_cols = [mapping[k] for k in ["PLMN", "Cell ID", "PCI", "TAC", "ARFCN", "Band"] if mapping[k]]
    if info_cols:
        summary_rows = []
        for col in info_cols:
            summary_rows.append({
                "Field": col,
                "Unique values": filtered[col].nunique(dropna=True),
                "Detected values (sample)": ", ".join(safe_unique(filtered[col])[:12])
            })
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)
    else:
        st.info("No network identity columns were detected.")

with tab_map:
    st.markdown(f"#### {selected_param} geographic coverage")
    st.caption("Point colors use fixed quality bands. Heatmap intensity represents a quality score, not a calibrated RF propagation prediction.")
    rf_map = make_map(
        filtered, lat_col, lon_col, selected_col, selected_param,
        cell_col=mapping["Cell ID"], pci_col=mapping["PCI"],
        band_col=mapping["Band"], plmn_col=mapping["PLMN"],
        time_col="_parsed_time", show_heat=show_heat,
        show_points=show_points, show_route=show_route
    )
    st.caption(f"Plotting {len(filtered):,} GPS measurements. Map centre: "
               f"{filtered[lat_col].mean():.6f}, {filtered[lon_col].mean():.6f}")
    map_html = rf_map.get_root().render()
    components.html(map_html, height=700, scrolling=False)
    st.markdown("**Map legend**")
    legend_cols = st.columns(4)
    for col, label, color in zip(legend_cols, ["Excellent", "Good", "Fair", "Poor"],
                                 ["#16a34a", "#84cc16", "#f59e0b", "#dc2626"]):
        col.markdown(
            f"<div style='display:flex;align-items:center;gap:8px'>"
            f"<span style='width:13px;height:13px;background:{color};border-radius:50%;display:inline-block'></span>"
            f"{label}</div>", unsafe_allow_html=True
        )

with tab_analytics:
    st.markdown("#### RF parameter statistics")
    stat_rows = []
    for name in available_rf:
        col = rf_source_cols[name]
        vals = numeric_series(filtered[col]).dropna()
        if not vals.empty:
            stat_rows.append({
                "Parameter": name, "Samples": len(vals),
                "Average": round(vals.mean(), 2),
                "Minimum": round(vals.min(), 2),
                "Maximum": round(vals.max(), 2),
                "Median": round(vals.median(), 2),
            })
    if stat_rows:
        st.dataframe(pd.DataFrame(stat_rows), hide_index=True, use_container_width=True)

    if mapping.get("CQI"):
        cqi_values = numeric_series(filtered[mapping["CQI"]]).dropna()
        if not cqi_values.empty:
            cq1, cq2, cq3 = st.columns(3)
            cq1.metric("Average CQI", f"{cqi_values.mean():.2f}")
            cq2.metric("Minimum CQI", f"{cqi_values.min():.0f}")
            cq3.metric("Maximum CQI", f"{cqi_values.max():.0f}")

    neighbour_stats = []
    for label, col in neighbour_cols.items():
        if col:
            vals = numeric_series(filtered[col]).dropna()
            if not vals.empty:
                neighbour_stats.append({
                    "Neighbour / CSI field": label, "Source column": col,
                    "Samples": len(vals), "Average": round(vals.mean(), 2),
                    "Minimum": round(vals.min(), 2), "Maximum": round(vals.max(), 2)
                })
    if neighbour_stats:
        st.markdown("#### Neighbour-cell and CSI measurements")
        st.dataframe(pd.DataFrame(neighbour_stats), hide_index=True, use_container_width=True)

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.markdown("#### RF values by measurement sequence")
        series = filtered.sort_values("_parsed_time") if filtered["_parsed_time"].notna().any() else filtered
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(np.arange(len(series)), series[selected_col].values, linewidth=1.2)
        ax.set_xlabel("Measurement sequence")
        ax.set_ylabel(selected_param)
        ax.grid(alpha=0.25)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with chart_right:
        st.markdown("#### RF parameter correlation")
        corr_cols = [rf_source_cols[p] for p in available_rf if rf_source_cols[p]]
        corr_df = filtered[corr_cols].apply(numeric_series).dropna(how="all")
        if len(corr_cols) >= 2 and len(corr_df) >= 2:
            corr = corr_df.corr()
            fig, ax = plt.subplots(figsize=(7, 3.5))
            image = ax.imshow(corr.values, vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=35, ha="right")
            ax.set_yticks(range(len(corr.index)), corr.index)
            for i in range(len(corr.index)):
                for j in range(len(corr.columns)):
                    if pd.notna(corr.iloc[i, j]):
                        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info("At least two RF parameters with numeric samples are required for correlation.")

    perf_cols = [mapping.get(label) for label in ["DL Throughput", "UL Throughput", "Ping", "Speed"]]
    perf_labels = ["DL Throughput", "UL Throughput", "Ping", "Speed"]
    perf_metrics = []
    for label, col in zip(perf_labels, perf_cols):
        if col:
            vals = numeric_series(filtered[col]).dropna()
            if not vals.empty:
                perf_metrics.append((label, vals))
    if perf_metrics:
        st.markdown("#### Drive-test performance indicators")
        metric_columns = st.columns(len(perf_metrics))
        for metric_column, (label, vals) in zip(metric_columns, perf_metrics):
            metric_column.metric(f"Average {label}", f"{vals.mean():.2f}")
        if filtered["_parsed_time"].notna().any():
            perf_plot = filtered.sort_values("_parsed_time").copy()
            selected_perf = st.selectbox(
                "Performance trend", [label for label, _ in perf_metrics],
                key="performance_trend_select"
            )
            selected_perf_col = mapping[selected_perf]
            perf_plot[selected_perf_col] = numeric_series(perf_plot[selected_perf_col])
            perf_plot = perf_plot.dropna(subset=["_parsed_time", selected_perf_col])
            if not perf_plot.empty:
                st.line_chart(perf_plot.set_index("_parsed_time")[[selected_perf_col]])

with tab_mobility:
    st.markdown("#### Cell distribution and mobility indicators")
    cell_col = mapping["Cell ID"]
    event_col = mapping["Event"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Unique serving-cell IDs", f"{filtered[cell_col].nunique()}" if cell_col else "Not available")
    if event_col:
        event_text = filtered[event_col].fillna("").astype(str)
        handover_mask = event_text.str.contains(r"handover|ho_|irat", case=False, regex=True)
        m2.metric("Handover / IRAT event rows", f"{int(handover_mask.sum()):,}")
    else:
        m2.metric("Handover / IRAT event rows", "Not available")
    m3.metric("Rows with timestamp", f"{filtered['_parsed_time'].notna().sum():,}")

    if cell_col:
        st.markdown("**Serving-cell summary**")
        cell_work = filtered.copy()
        cell_work["_cell_label"] = cell_work[cell_col].astype(str)
        agg_spec = {"Measurements": ("_cell_label", "size")}
        if rf_source_cols.get("RSRP"):
            agg_spec["Average RSRP"] = (rf_source_cols["RSRP"], "mean")
            agg_spec["Minimum RSRP"] = (rf_source_cols["RSRP"], "min")
        if rf_source_cols.get("SINR"):
            agg_spec["Average SINR"] = (rf_source_cols["SINR"], "mean")
        if mapping.get("PCI"):
            agg_spec["PCI"] = (mapping["PCI"], "first")
        if mapping.get("Band"):
            agg_spec["Band"] = (mapping["Band"], "first")
        cell_summary = cell_work.groupby("_cell_label", dropna=False).agg(**agg_spec).reset_index()
        cell_summary = cell_summary.rename(columns={"_cell_label": "Cell ID"})
        st.dataframe(cell_summary.sort_values("Measurements", ascending=False),
                     hide_index=True, use_container_width=True)
        st.markdown("**Top serving cells by measurement count**")
        st.bar_chart(cell_summary.set_index("Cell ID")["Measurements"].head(20))
    else:
        cell_summary = pd.DataFrame()
        st.info("Cell ID was not detected; cell-wise analysis is unavailable.")

    if event_col:
        st.markdown("**Event / details distribution**")
        events = filtered[event_col].fillna("Blank").astype(str).value_counts().head(25)
        st.dataframe(events.rename_axis("Event").reset_index(name="Records"),
                     hide_index=True, use_container_width=True)
    else:
        st.info("No Event/Details column was detected. Handover event analysis cannot be calculated from this file.")

    st.caption("A serving-cell change count is not inferred from row order alone. Reliable handover counts require timestamped serving-cell records or explicit event markers.")

with tab_records:
    st.markdown("#### Filtered RF measurements")
    display_cols = []
    for key in ["Timestamp", "Date", "Time", "PLMN", "Cell ID", "PCI", "TAC", "ARFCN", "Band",
                "Latitude", "Longitude", "Speed"]:
        col = mapping.get(key)
        if col and col not in display_cols:
            display_cols.append(col)
    for name in available_rf:
        col = rf_source_cols[name]
        if col and col not in display_cols:
            display_cols.append(col)
    for key in ["CQI", "DL Throughput", "UL Throughput", "Ping", "Event", "Technology", "Device"]:
        col = mapping.get(key)
        if col and col not in display_cols:
            display_cols.append(col)
    for label, col in neighbour_cols.items():
        if col and col not in display_cols:
            display_cols.append(col)
    if not display_cols:
        display_cols = filtered.columns.tolist()
    records_view = filtered[display_cols].copy()
    search = st.text_input("Search within displayed records", placeholder="Enter Cell ID, PCI, PLMN, event...")
    if search:
        mask = records_view.astype(str).apply(
            lambda col: col.str.contains(re.escape(search), case=False, na=False)
        ).any(axis=1)
        records_view = records_view[mask]
    st.caption(f"Showing {len(records_view):,} records after filters and search.")
    st.dataframe(records_view, use_container_width=True, hide_index=True, height=520)

with tab_quality:
    st.markdown("#### Input data quality assessment")
    quality_rows = []
    for column in raw_df.columns:
        missing = int(raw_df[column].isna().sum())
        quality_rows.append({
            "Column": column,
            "Missing values": missing,
            "Missing %": round(missing / len(raw_df) * 100, 2) if len(raw_df) else 0,
            "Unique values": int(raw_df[column].nunique(dropna=True)),
            "Data type": str(raw_df[column].dtype)
        })
    quality_table = pd.DataFrame(quality_rows).sort_values("Missing %", ascending=False)
    duplicate_count = int(raw_df.duplicated().sum())
    invalid_gps_count = int(len(raw_df) - gps_count)
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Total source rows", f"{len(raw_df):,}")
    q2.metric("Duplicate full rows", f"{duplicate_count:,}")
    q3.metric("Invalid / missing GPS", f"{invalid_gps_count:,}")
    q4.metric("GPS validity", f"{gps_pct:.1f}%")
    st.markdown("**Column completeness**")
    st.dataframe(quality_table, hide_index=True, use_container_width=True, height=420)

    st.markdown("**RF parameter availability**")
    rf_quality_rows = []
    for name, col in rf_source_cols.items():
        if col:
            valid_count = int(numeric_series(raw_df[col]).notna().sum())
            rf_quality_rows.append({
                "RF parameter": name, "Source column": col,
                "Valid numeric samples": valid_count,
                "Missing / non-numeric": len(raw_df) - valid_count,
                "Completeness %": round(valid_count / len(raw_df) * 100, 2)
            })
    if rf_quality_rows:
        st.dataframe(pd.DataFrame(rf_quality_rows), hide_index=True, use_container_width=True)

    st.caption("Duplicate count checks exact duplicate rows. GPS validity checks numeric latitude/longitude within geographic coordinate limits. These checks do not certify the accuracy of the device GPS.")

with tab_export:
    st.markdown("#### Export filtered results")
    export_cols = list(dict.fromkeys(
        [c for c in display_cols if c in filtered.columns] +
        [lat_col, lon_col, selected_col]
    ))
    export_df = filtered[export_cols].copy()
    summary_data = []
    for name in available_rf:
        vals = numeric_series(filtered[rf_source_cols[name]]).dropna()
        if not vals.empty:
            summary_data.append({
                "Parameter": name, "Samples": len(vals),
                "Average": round(vals.mean(), 2),
                "Minimum": round(vals.min(), 2),
                "Maximum": round(vals.max(), 2),
            })
    summary_df = pd.DataFrame(summary_data)
    csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ Download filtered CSV", data=csv_bytes,
        file_name="private_5g_rf_filtered.csv", mime="text/csv",
        use_container_width=True
    )
    export_sheets = {
        "Filtered Measurements": export_df,
        "RF KPI Summary": summary_df,
    }
    if cell_col and not cell_summary.empty:
        export_sheets["Cell Summary"] = cell_summary
    if event_col:
        event_export = filtered[event_col].fillna("Blank").astype(str).value_counts().rename_axis("Event").reset_index(name="Records")
        export_sheets["Event Summary"] = event_export
    export_sheets["Data Quality"] = quality_table
    try:
        xlsx_bytes = make_excel(export_sheets)
        st.download_button(
            "⬇️ Download multi-sheet Excel report",
            data=xlsx_bytes, file_name="private_5g_rf_analytics_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
    except Exception as exc:
        st.warning(f"Excel export is unavailable: {exc}. Install openpyxl to enable it.")

    st.markdown("#### Export preview")
    st.dataframe(summary_df, hide_index=True, use_container_width=True)
    st.caption("The Excel export contains the filtered measurements and an RF KPI summary. It does not claim to be a calibrated propagation or acceptance report.")

st.markdown("---")
st.caption("5G Private Network RF Mapper | Local file processing | No data is uploaded by this script to an external analytics service.")
