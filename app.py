import io
import re
import html
import csv
import shutil
import json
import hashlib
from datetime import datetime
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap, Fullscreen
import matplotlib.pyplot as plt

try:
    from streamlit_autorefresh import st_autorefresh
    AUTO_REFRESH_AVAILABLE = True
except ImportError:
    st_autorefresh = None
    AUTO_REFRESH_AVAILABLE = False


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
st.caption("Drive-test coverage • RF quality • Cell analysis • Mobility • Export")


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


PCI_COLOR_PALETTE = [
    "#FF1744", "#00C853", "#2979FF", "#FF9100", "#D500F9",
    "#00B8D4", "#F50057", "#76FF03", "#651FFF", "#FF6D00",
    "#1DE9B6", "#C51162", "#304FFE", "#AEEA00", "#F9A825",
    "#AA00FF", "#00BFA5", "#FF3D00", "#3D5AFE", "#64DD17",
]


def pci_color(value):
    if pd.isna(value) or not str(value).strip():
        return "#64748b"
    key = str(value).strip()
    index = int(hashlib.sha1(key.encode("utf-8")).hexdigest(), 16) % len(PCI_COLOR_PALETTE)
    return PCI_COLOR_PALETTE[index]


def metric_value(frame, col, operation="mean", decimals=1):
    if not col or col not in frame.columns:
        return "—"
    vals = numeric_series(frame[col]).dropna()
    if vals.empty:
        return "—"
    if operation == "min":
        value = vals.min()
    elif operation == "max":
        value = vals.max()
    else:
        value = vals.mean()
    return f"{value:.{decimals}f}"


def build_detected_cell_key(frame, identity_cols):
    """
    Build a composite cell key from all available network identity fields.
    PCI and PSC are treated as the same source identity field by the column
    mapping, but the original source column name is retained for display.
    """
    if not identity_cols:
        return pd.Series(pd.NA, index=frame.index, dtype="object")

    identity = pd.DataFrame(index=frame.index)
    valid = pd.Series(False, index=frame.index)

    for col in identity_cols:
        values = frame[col].astype("string").str.strip()
        has_value = values.notna() & values.ne("")
        valid = valid | has_value
        identity[col] = values.mask(~has_value, "Unknown")

    keys = identity.astype(str).agg(" | ".join, axis=1)
    return keys.where(valid, pd.NA)


def make_excel(dataframe, summary, cell_summary=None):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        dataframe.to_excel(writer, sheet_name="Filtered Measurements", index=False)
        summary.to_excel(writer, sheet_name="KPI Summary", index=False)
        if cell_summary is not None and not cell_summary.empty:
            cell_summary.to_excel(writer, sheet_name="Cell Summary", index=False)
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

    bounds = data[[lat_col, lon_col]].dropna().values.tolist()
    if bounds:
        m.fit_bounds(bounds, padding=(25, 25))

    if show_heat:
        heat = []
        for _, row in data.iterrows():
            value = row[param_col]
            grade = rf_quality(value, param_name)
            weight = {
                "Excellent": 1.0, "Good": 0.75,
                "Fair": 0.45, "Poor": 0.2
            }.get(grade, 0.1)
            heat.append([row[lat_col], row[lon_col], weight])
        if heat:
            HeatMap(
                heat, radius=14, blur=18,
                min_opacity=0.35, max_zoom=18
            ).add_to(m)

    if show_route and len(data) > 1:
        route_data = data.sort_values(time_col) if time_col and time_col in data.columns else data
        coords = route_data[[lat_col, lon_col]].dropna().values.tolist()
        if len(coords) > 1:
            folium.PolyLine(
                coords, color="#2563eb", weight=3, opacity=0.75,
                tooltip="Drive-test route"
            ).add_to(m)
            folium.Marker(
                coords[0], tooltip="Start",
                icon=folium.Icon(color="green", icon="play")
            ).add_to(m)
            folium.Marker(
                coords[-1], tooltip="End",
                icon=folium.Icon(color="red", icon="stop")
            ).add_to(m)

    if show_points:
        for _, row in data.iterrows():
            value = row[param_col]
            details = [
                f"<b>{html.escape(param_name)}:</b> {value:.2f}",
                f"<b>Latitude:</b> {row[lat_col]:.6f}",
                f"<b>Longitude:</b> {row[lon_col]:.6f}",
            ]
            for label, col in [
                ("PLMN", plmn_col), ("Cell ID", cell_col),
                ("PCI / PSC", pci_col), ("Band", band_col)
            ]:
                if col and col in data.columns and pd.notna(row[col]):
                    details.append(
                        f"<b>{label}:</b> {html.escape(str(row[col]))}"
                    )
            popup = folium.Popup("<br>".join(details), max_width=330)
            marker_color = (
                pci_color(row[pci_col])
                if pci_col and pci_col in data.columns and pd.notna(row[pci_col])
                else rf_color(value, param_name)
            )
            pci_text = (
                f" | PCI/PSC: {row[pci_col]}"
                if pci_col and pci_col in data.columns and pd.notna(row[pci_col])
                else ""
            )
            folium.CircleMarker(
                [row[lat_col], row[lon_col]], radius=6,
                color=marker_color, fill=True,
                fill_color=marker_color, fill_opacity=0.95,
                weight=1.5, popup=popup,
                tooltip=f"{param_name}: {value:.1f}{pci_text}"
            ).add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    return m


# ------------------------- Gyokov TXT / live-folder ingestion -------------------------

APP_DIR = Path(__file__).resolve().parent
LIVE_DIR = APP_DIR / "live_data"
INCOMING_DIR = LIVE_DIR / "incoming"
ARCHIVE_DIR = LIVE_DIR / "archive"
OUTPUT_DIR = LIVE_DIR / "output"
MASTER_CSV = OUTPUT_DIR / "rf_master.csv"
IMPORT_STATUS_JSON = OUTPUT_DIR / "import_status.json"

for folder in (INCOMING_DIR, ARCHIVE_DIR, OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)


def make_unique_headers(headers):
    result, counts = [], {}
    for index, item in enumerate(headers):
        name = str(item).strip() or f"Unnamed_Column_{index + 1}"
        if name in counts:
            counts[name] += 1
            name = f"{name}_{counts[name]}"
        else:
            counts[name] = 0
        result.append(name)
    return result


def read_gyokov_txt(source):
    if hasattr(source, "read"):
        raw = source.read()
        if isinstance(raw, bytes):
            text = raw.decode("utf-8-sig", errors="replace")
        else:
            text = str(raw)
    else:
        text = Path(source).read_text(encoding="utf-8-sig", errors="replace")

    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        row = next(csv.reader([line], delimiter="\t", quotechar='"'))
        if row:
            row[-1] = row[-1].strip()
            if row[-1] == "\\":
                row[-1] = ""
            elif row[-1].endswith("\\"):
                row[-1] = row[-1][:-1].strip()
        rows.append(row)

    if len(rows) < 2:
        raise ValueError("Gyokov TXT must contain a header and at least one data row.")

    headers = make_unique_headers(rows[0])
    width = max(len(headers), max(len(row) for row in rows[1:]))
    while len(headers) < width:
        headers.append(f"Extra_Column_{len(headers) + 1}")

    normalized = [
        row[:width] + [""] * max(0, width - len(row))
        for row in rows[1:]
    ]
    frame = pd.DataFrame(normalized, columns=headers, dtype=str).fillna("")
    return frame.apply(lambda col: col.astype(str).str.strip())


def _row_hashes(frame):
    stable = frame.fillna("").astype(str)
    return pd.util.hash_pandas_object(stable, index=False).astype(str)


def append_to_master(new_frame):
    if new_frame.empty:
        return 0, 0
    new_frame = new_frame.copy().fillna("")
    old_count = 0
    if MASTER_CSV.exists():
        old = pd.read_csv(
            MASTER_CSV, dtype=str, keep_default_na=False, low_memory=False
        )
        old_count = len(old)
        combined = pd.concat([old, new_frame], ignore_index=True, sort=False).fillna("")
    else:
        combined = new_frame

    hashes = _row_hashes(combined)
    deduped = combined.loc[~hashes.duplicated(keep="first")].copy()
    added = max(0, len(deduped) - old_count)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    deduped.to_csv(MASTER_CSV, index=False, encoding="utf-8-sig")
    return added, len(deduped)


def read_import_status():
    if IMPORT_STATUS_JSON.exists():
        try:
            return json.loads(IMPORT_STATUS_JSON.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def write_import_status(status):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMPORT_STATUS_JSON.write_text(json.dumps(status, indent=2), encoding="utf-8")


def process_incoming_gyokov_files(stable_only=False):
    candidates = sorted(INCOMING_DIR.glob("*.txt"))
    if not candidates:
        master_rows = (
            len(pd.read_csv(MASTER_CSV, dtype=str, keep_default_na=False))
            if MASTER_CSV.exists() else 0
        )
        return 0, master_rows, ["No .txt files found in live_data/incoming."]

    total_added, total_rows, messages = 0, 0, []
    observations = st.session_state.setdefault("_gyokov_file_observations", {})

    for path in candidates:
        try:
            stat = path.stat()
            if stat.st_size == 0:
                messages.append(f"Skipped empty file: {path.name}")
                continue

            signature = (stat.st_size, stat.st_mtime_ns)
            if stable_only:
                previous = observations.get(path.name)
                if previous != signature:
                    observations[path.name] = signature
                    messages.append(f"Waiting for copy to finish: {path.name}")
                    continue

            frame = read_gyokov_txt(path)
            stat_after = path.stat()
            if signature != (stat_after.st_size, stat_after.st_mtime_ns):
                observations[path.name] = (stat_after.st_size, stat_after.st_mtime_ns)
                messages.append(f"Skipped file still changing: {path.name}")
                continue

            added, total_rows = append_to_master(frame)
            total_added += added

            destination = ARCHIVE_DIR / path.name
            counter = 1
            while destination.exists():
                destination = ARCHIVE_DIR / f"{path.stem}_{counter}{path.suffix}"
                counter += 1
            shutil.move(str(path), str(destination))
            observations.pop(path.name, None)

            status = {
                "last_file": path.name,
                "processed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "rows_read": int(len(frame)),
                "rows_added": int(added),
                "master_rows": int(total_rows),
                "archived_as": destination.name,
            }
            write_import_status(status)
            messages.append(
                f"Processed {path.name}: {len(frame):,} rows read, "
                f"{added:,} new rows added."
            )
        except Exception as exc:
            messages.append(f"Could not process {path.name}: {exc}")

    return total_added, total_rows, messages


# ------------------------- data sources -------------------------

st.subheader("📥 RF data input")
st.caption(
    "Use Excel/CSV upload, upload a Gyokov TXT directly, or process TXT "
    "files copied into live_data/incoming."
)

upload_col, folder_col = st.columns([1.25, 1])
with upload_col:
    uploaded = st.file_uploader(
        "Upload drive-test data",
        type=["xlsx", "xls", "csv", "txt"],
        help="Supports Excel, CSV and Gyokov tab-separated TXT."
    )

with folder_col:
    st.markdown("**Folder-based import**")
    st.code(str(INCOMING_DIR), language=None)
    auto_enabled = st.toggle(
        "Automatically check this folder", value=True,
        key="auto_gyokov_import"
    )
    refresh_seconds = st.selectbox(
        "Check interval", [10, 15, 30, 60], index=1,
        format_func=lambda x: f"Every {x} seconds"
    )
    if st.button(
        "🔄 Process new Gyokov TXT files now",
        use_container_width=True
    ):
        added_rows, master_rows, import_messages = process_incoming_gyokov_files(
            stable_only=False
        )
        for message in import_messages:
            st.write("• " + message)
        if added_rows:
            st.success(
                f"Added {added_rows:,} records. "
                f"Master dataset now contains {master_rows:,} rows."
            )
        st.rerun()

if auto_enabled:
    if AUTO_REFRESH_AVAILABLE:
        st_autorefresh(
            interval=refresh_seconds * 1000,
            key="gyokov_folder_poll"
        )
        auto_added, auto_master_rows, auto_messages = process_incoming_gyokov_files(
            stable_only=True
        )
        for msg in auto_messages:
            if msg.startswith("Processed") or msg.startswith("Could not"):
                st.info(msg)
        if auto_added:
            st.success(
                f"Automatic import: {auto_added:,} new rows added. "
                f"Master dataset now has {auto_master_rows:,} rows."
            )
            st.rerun()
    else:
        st.warning(
            "Automatic refresh needs streamlit-autorefresh. "
            "Install it with: python -m pip install streamlit-autorefresh"
        )

status = read_import_status()
st.markdown("#### 📋 Import status")
status_cols = st.columns(4)
master_count = (
    len(pd.read_csv(MASTER_CSV, dtype=str, keep_default_na=False, low_memory=False))
    if MASTER_CSV.exists() else 0
)
status_cols[0].metric("Master records", f"{master_count:,}")
status_cols[1].metric("Last file", status.get("last_file", "—"))
last_added = status.get("rows_added")
status_cols[2].metric(
    "Rows added last time",
    f"{last_added:,}" if isinstance(last_added, int) else "—"
)
status_cols[3].metric("Last processed", status.get("processed_at", "—"))
if status:
    st.caption(
        f"Last file contained {status.get('rows_read', '—')} rows; "
        f"archived as {status.get('archived_as', '—')}."
    )

try:
    if uploaded is not None:
        file_name = uploaded.name
        suffix = Path(file_name).suffix.lower()
        if suffix == ".txt":
            raw_df = read_gyokov_txt(uploaded)
        elif suffix == ".csv":
            try:
                raw_df = pd.read_csv(uploaded, low_memory=False)
            except UnicodeDecodeError:
                uploaded.seek(0)
                raw_df = pd.read_csv(uploaded, encoding="latin-1", low_memory=False)
        else:
            raw_df = pd.read_excel(uploaded)
        st.success(
            f"Loaded **{file_name}** — {len(raw_df):,} rows "
            f"and {len(raw_df.columns):,} columns."
        )
    elif MASTER_CSV.exists():
        raw_df = pd.read_csv(
            MASTER_CSV, dtype=str, keep_default_na=False, low_memory=False
        )
        st.success(f"Loaded live master dataset — {len(raw_df):,} rows.")
    else:
        st.info(
            "No dataset loaded yet. Upload a file or copy Gyokov TXT logs "
            "into the incoming folder."
        )
        st.markdown("""
        **Gyokov RF field mapping**
        - RSRP: `Level`
        - RSSI: `LTERSSI`
        - RSRQ: `Qual`
        - SINR: `SNR`
        - Cell ID: `CellID`
        - PCI / PSC: `PSC`
        """)
        st.stop()
except Exception as exc:
    st.error(f"Could not read the selected RF file: {exc}")
    st.stop()


# ------------------------- column detection -------------------------

cols = raw_df.columns.tolist()
mapping = {
    "PLMN": find_col(cols, ["PLMN", "PLMN ID", "Operator"]),
    "Cell ID": find_col(cols, ["Cell ID", "CellID", "NR Cell ID", "NCI", "ECI", "XCI", "CGI"]),
    "PCI": find_col(cols, ["PCI", "PSC", "Physical Cell ID", "Physical_Cell_ID"]),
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
    "DL Throughput": find_col(cols, ["DL bitrate", "DL_bitrate", "DL Throughput", "Download"]),
    "UL Throughput": find_col(cols, ["UL bitrate", "UL_bitrate", "UL Throughput", "Upload"]),
    "Ping": find_col(cols, ["Ping", "PING", "Ping_ms", "Latency"]),
}

technology_col = find_col(
    cols, ["NetworkTech", "Network Technology", "Technology", "Mode"]
)

rf_candidates = {
    "RSRP": ["RSRP", "Level"],
    "RSSI": ["RSSI", "LTERSSI"],
    "RSRQ": ["RSRQ", "Qual"],
    "SINR": ["SINR", "SNR"],
}
rf_source_cols = {
    name: find_col(cols, aliases)
    for name, aliases in rf_candidates.items()
}
available_rf = [
    name for name, col in rf_source_cols.items() if col
]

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
    detect_rows = [
        {
            "Dashboard field": k,
            "Detected source column": v or "Not detected"
        }
        for k, v in mapping.items()
    ]
    detect_rows += [
        {
            "Dashboard field": "Technology",
            "Detected source column": technology_col or "Not detected"
        }
    ]
    detect_rows += [
        {
            "Dashboard field": k,
            "Detected source column": rf_source_cols.get(k) or "Not detected"
        }
        for k in rf_candidates
    ]
    st.dataframe(
        pd.DataFrame(detect_rows),
        hide_index=True, use_container_width=True
    )
    st.caption(
        "For G-Net/Gyokov files, Level is treated as RSRP, Qual as RSRQ, "
        "SNR as SINR, LTERSSI as RSSI and PSC as PCI/PSC."
    )

lat_col, lon_col = mapping["Latitude"], mapping["Longitude"]
if not lat_col or not lon_col:
    st.error(
        "Latitude and Longitude columns are required for map plotting. "
        "Please check the uploaded file headers."
    )
    st.stop()
if not available_rf:
    st.error(
        "No supported RF parameter was detected. Expected RSRP/Level, "
        "RSSI/LTERSSI, RSRQ/Qual or SINR/SNR."
    )
    st.stop()


# ------------------------- data preparation -------------------------

df = raw_df.copy()
df[lat_col] = numeric_series(df[lat_col])
df[lon_col] = numeric_series(df[lon_col])

valid_gps_mask = (
    df[lat_col].between(-90, 90)
    & df[lon_col].between(-180, 180)
    & df[lat_col].notna()
    & df[lon_col].notna()
)
gps_count = int(valid_gps_mask.sum())
df = df.loc[valid_gps_mask].copy()

if df.empty:
    st.error("No valid GPS coordinates were found.")
    st.stop()

for canonical, source_col in rf_source_cols.items():
    if source_col:
        df[source_col] = numeric_series(df[source_col])
        if canonical in ("RSRP", "RSRQ", "SINR", "RSSI"):
            df.loc[df[source_col] <= -200, source_col] = np.nan

for key in ["DL Throughput", "UL Throughput", "Ping", "Speed"]:
    col = mapping.get(key)
    if col:
        df[col] = numeric_series(df[col])

time_col = mapping["Timestamp"]
if time_col:
    gyokov_time = pd.to_datetime(
        df[time_col].astype(str),
        format="%Y.%m.%d_%H.%M.%S",
        errors="coerce"
    )
    generic_time = pd.to_datetime(
        df[time_col], errors="coerce", dayfirst=True
    )
    df["_parsed_time"] = gyokov_time.fillna(generic_time)
elif mapping["Date"] and mapping["Time"]:
    df["_parsed_time"] = pd.to_datetime(
        df[mapping["Date"]].astype(str) + " " + df[mapping["Time"]].astype(str),
        errors="coerce", dayfirst=True
    )
else:
    df["_parsed_time"] = pd.NaT

# Composite cell identity: use all available dimensions, including PCI/PSC.
cell_identity_cols = [
    mapping["PLMN"],
    technology_col,
    mapping["Band"],
    mapping["ARFCN"],
    mapping["PCI"],
    mapping["Cell ID"],
]
cell_identity_cols = list(dict.fromkeys(
    col for col in cell_identity_cols if col and col in df.columns
))
df["_detected_cell_key"] = build_detected_cell_key(
    df, cell_identity_cols
)


# ------------------------- sidebar filters -------------------------

st.sidebar.title("🔎 Network Filters")
st.sidebar.caption("Filters apply to the map, KPIs, charts and records.")

filtered = df.copy()
# Comparison dataset intentionally ignores the PCI and Cell ID sidebar filters,
# so selecting one serving cell does not hide the other cell from comparison.
comparison_filtered = df.copy()
filter_fields = [
    ("PLMN", mapping["PLMN"], "flt_plmn"),
    ("Technology", technology_col, "flt_tech"),
    ("Band", mapping["Band"], "flt_band"),
    ("Cell ID", mapping["Cell ID"], "flt_cell"),
    ("PCI / PSC", mapping["PCI"], "flt_pci"),
    ("TAC / LAC", mapping["TAC"], "flt_tac"),
    ("ARFCN", mapping["ARFCN"], "flt_arfcn"),
]

for label, col, key in filter_fields:
    if col and col in df.columns:
        selected = choose_filter(label, df[col], key)
        if selected:
            selected_mask = df[col].astype(str).str.strip().isin(selected)
            filtered = filtered.loc[selected_mask.reindex(filtered.index, fill_value=False)]
            if label not in ("Cell ID", "PCI / PSC"):
                comparison_filtered = comparison_filtered.loc[
                    comparison_filtered[col].astype(str).str.strip().isin(selected)
                ]

if filtered.empty:
    st.warning(
        "No rows remain after applying network filters. "
        "Clear one or more filters."
    )
    st.stop()

if filtered["_parsed_time"].notna().any():
    valid_times = filtered["_parsed_time"].dropna()
    start_date = valid_times.min().date()
    end_date = valid_times.max().date()
    date_range = st.sidebar.date_input(
        "Drive-test date range",
        value=(start_date, end_date),
        min_value=start_date,
        max_value=end_date
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_dt = pd.Timestamp(date_range[0])
        end_dt = (
            pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
            - pd.Timedelta(microseconds=1)
        )
        time_mask = (
            filtered["_parsed_time"].isna()
            | filtered["_parsed_time"].between(start_dt, end_dt)
        )
        filtered = filtered.loc[time_mask]
        comparison_filtered = comparison_filtered[
            comparison_filtered["_parsed_time"].isna()
            | comparison_filtered["_parsed_time"].between(start_dt, end_dt)
        ]

st.sidebar.markdown("---")
st.sidebar.subheader("📈 RF Parameter")
selected_param = st.sidebar.selectbox(
    "Display parameter", available_rf, index=0
)
selected_col = rf_source_cols[selected_param]
filtered[selected_col] = numeric_series(filtered[selected_col])
filtered = filtered[filtered[selected_col].notna()].copy()

if filtered.empty:
    st.warning(
        f"No valid {selected_param} measurements remain after filtering."
    )
    st.stop()

thresholds = {
    "RSRP": (-80, -90, -100),
    "RSRQ": (-10, -15, -20),
    "SINR": (20, 13, 0),
    "RSSI": (-65, -75, -85),
}
quality_options = ["All", "Excellent", "Good", "Fair", "Poor"]
st.sidebar.subheader("⚡ Signal quality filter")
quality_choice = st.sidebar.selectbox(
    "Quality category", quality_options, index=0
)
if quality_choice != "All":
    filtered = filtered[
        filtered[selected_col].apply(
            lambda v: rf_quality(v, selected_param) == quality_choice
        )
    ]

if filtered.empty:
    st.warning("No measurements match the selected RF quality category.")
    st.stop()

vmin = float(filtered[selected_col].min())
vmax = float(filtered[selected_col].max())
if vmin < vmax:
    value_range = st.sidebar.slider(
        f"{selected_param} value range",
        min_value=float(np.floor(vmin * 10) / 10),
        max_value=float(np.ceil(vmax * 10) / 10),
        value=(vmin, vmax),
    )
    filtered = filtered[
        filtered[selected_col].between(value_range[0], value_range[1])
    ]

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

unique_cells = (
    filtered["_detected_cell_key"].nunique()
    if cell_identity_cols else None
)
unique_plmns = (
    filtered[mapping["PLMN"]].nunique()
    if mapping["PLMN"] else None
)
gps_pct = (gps_count / total_rows * 100) if total_rows else 0

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Uploaded records", f"{total_rows:,}")
k2.metric("Filtered GPS points", f"{mapped_rows:,}")
k3.metric("Average RSRP", f"{avg_rsrp} dBm" if avg_rsrp != "—" else "—")
k4.metric("Average RSRQ", f"{avg_rsrq} dB" if avg_rsrq != "—" else "—")
k5.metric("Average SINR", f"{avg_sinr} dB" if avg_sinr != "—" else "—")
k6.metric(
    "Detected cells",
    f"{unique_cells:,}" if unique_cells is not None else "—"
)

k7, k8, k9, k10 = st.columns(4)
k7.metric("Average RSSI", f"{avg_rssi} dBm" if avg_rssi != "—" else "—")
k8.metric("GPS-valid records", f"{gps_count:,} ({gps_pct:.1f}%)")
k9.metric(
    "PLMNs detected",
    f"{unique_plmns:,}" if unique_plmns is not None else "—"
)
k10.metric(
    f"Average {selected_param}",
    f"{filtered[selected_col].mean():.2f}"
)


# ------------------------- cell summary for current filters -------------------------

cell_summary = pd.DataFrame()
if cell_identity_cols:
    cell_rows = filtered.dropna(subset=["_detected_cell_key"]).copy()
    if not cell_rows.empty:
        aggregations = {
            "Records": ("_detected_cell_key", "size"),
            "Average RF": (selected_col, "mean"),
            "Minimum RF": (selected_col, "min"),
            "Maximum RF": (selected_col, "max"),
        }
        if rf_source_cols.get("RSRP"):
            aggregations["Average RSRP"] = (rf_source_cols["RSRP"], "mean")
        if rf_source_cols.get("RSRQ"):
            aggregations["Average RSRQ"] = (rf_source_cols["RSRQ"], "mean")
        if rf_source_cols.get("SINR"):
            aggregations["Average SINR"] = (rf_source_cols["SINR"], "mean")

        cell_summary = (
            cell_rows.groupby("_detected_cell_key")
            .agg(**aggregations)
            .reset_index()
        )
        identity_details = (
            cell_rows.drop_duplicates("_detected_cell_key")
            [["_detected_cell_key"] + cell_identity_cols]
        )
        cell_summary = cell_summary.merge(
            identity_details, on="_detected_cell_key", how="left"
        )
        cell_summary = cell_summary.sort_values(
            "Records", ascending=False
        )


# ------------------------- tabs -------------------------

tab_overview, tab_map, tab_analytics, tab_mobility, tab_cell_compare, tab_records, tab_export = st.tabs([
    "📊 Overview", "🗺️ RF Coverage Map", "📈 RF Analytics",
    "🚗 Mobility", "📡 Cell-wise RF Comparison", "📋 Measurements", "⬇️ Export"
])

with tab_overview:
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### Selected RF parameter distribution")
        fig, ax = plt.subplots(figsize=(8, 3.3))
        ax.hist(filtered[selected_col].dropna(), bins=20, edgecolor="white")
        ax.set_xlabel(
            f"{selected_param} ({'dBm' if selected_param in ['RSRP', 'RSSI'] else 'dB'})"
        )
        ax.set_ylabel("Measurement count")
        ax.grid(axis="y", alpha=0.25)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        st.markdown("#### Signal quality breakdown")
        quality_counts = (
            filtered[selected_col]
            .apply(lambda v: rf_quality(v, selected_param))
            .value_counts()
        )
        quality_order = ["Excellent", "Good", "Fair", "Poor"]
        quality_counts = quality_counts.reindex(
            quality_order, fill_value=0
        )
        st.dataframe(
            pd.DataFrame({
                "Quality": quality_counts.index,
                "Records": quality_counts.values
            }),
            hide_index=True, use_container_width=True
        )
        st.caption(
            "Quality bands are indicative engineering thresholds. "
            "Adjust them to your project acceptance criteria."
        )

    st.markdown("#### Detected network information")
    info_cols = [
        mapping[k] for k in
        ["PLMN", "Cell ID", "PCI", "TAC", "ARFCN", "Band"]
        if mapping[k]
    ]
    if info_cols:
        summary_rows = []
        for col in info_cols:
            summary_rows.append({
                "Field": col,
                "Unique values": filtered[col].nunique(dropna=True),
                "Detected values (sample)": ", ".join(
                    safe_unique(filtered[col])[:12]
                )
            })
        st.dataframe(
            pd.DataFrame(summary_rows),
            hide_index=True, use_container_width=True
        )
    else:
        st.info("No network identity columns were detected.")

    st.markdown("#### Detected cell summary")
    if not cell_summary.empty:
        st.dataframe(
            cell_summary.drop(columns=["_detected_cell_key"]),
            hide_index=True, use_container_width=True
        )
    else:
        st.info("No usable cell identity records were detected.")


with tab_map:
    st.markdown(f"#### {selected_param} geographic coverage")
    st.caption(
        "Point colours identify PCI/PSC values. If PCI/PSC is unavailable, "
        "markers fall back to RF-quality colours. Heatmap intensity is a "
        "quality score, not a calibrated RF propagation prediction."
    )
    rf_map = make_map(
        filtered, lat_col, lon_col, selected_col, selected_param,
        cell_col=mapping["Cell ID"],
        pci_col=mapping["PCI"],
        band_col=mapping["Band"],
        plmn_col=mapping["PLMN"],
        time_col="_parsed_time",
        show_heat=show_heat,
        show_points=show_points,
        show_route=show_route
    )
    st.caption(
        f"Plotting {len(filtered):,} GPS measurements. Map centre: "
        f"{filtered[lat_col].mean():.6f}, {filtered[lon_col].mean():.6f}"
    )
    components.html(
        rf_map.get_root().render(),
        height=700,
        scrolling=False
    )

    st.markdown("**Map legend — PCI / PSC colours**")
    if mapping["PCI"] and mapping["PCI"] in filtered.columns:
        pci_values = safe_unique(filtered[mapping["PCI"]])
        legend_cols = st.columns(5)
        for index, pci_value in enumerate(pci_values):
            col = legend_cols[index % len(legend_cols)]
            color = pci_color(pci_value)
            col.markdown(
                f"<div style='display:flex;align-items:center;gap:7px;margin:3px 0'>"
                f"<span style='width:13px;height:13px;background:{color};"
                f"border:1px solid #333;border-radius:50%;display:inline-block;"
                f"flex-shrink:0'></span>"
                f"PCI / PSC {html.escape(str(pci_value))}</div>",
                unsafe_allow_html=True
            )
        if not pci_values:
            st.caption("No PCI/PSC values available in the filtered records.")
    else:
        st.caption(
            "PCI/PSC column not detected. Markers are coloured by RF quality instead."
        )
        legend_cols = st.columns(4)
        for col, label, color in zip(
            legend_cols,
            ["Excellent", "Good", "Fair", "Poor"],
            ["#16a34a", "#84cc16", "#f59e0b", "#dc2626"]
        ):
            col.markdown(
                f"<div style='display:flex;align-items:center;gap:8px'>"
                f"<span style='width:13px;height:13px;background:{color};"
                f"border-radius:50%;display:inline-block'></span>{label}</div>",
                unsafe_allow_html=True
            )


with tab_analytics:
    st.markdown("#### RF parameter statistics")
    stat_rows = []
    for name in available_rf:
        col = rf_source_cols[name]
        vals = numeric_series(filtered[col]).dropna()
        if not vals.empty:
            stat_rows.append({
                "Parameter": name,
                "Samples": len(vals),
                "Average": round(vals.mean(), 2),
                "Minimum": round(vals.min(), 2),
                "Maximum": round(vals.max(), 2),
                "Median": round(vals.median(), 2),
            })
    if stat_rows:
        st.dataframe(
            pd.DataFrame(stat_rows),
            hide_index=True, use_container_width=True
        )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.markdown("#### RF values by measurement sequence")
        series = (
            filtered.sort_values("_parsed_time")
            if filtered["_parsed_time"].notna().any()
            else filtered
        )
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(
            np.arange(len(series)), series[selected_col].values,
            linewidth=1.2
        )
        ax.set_xlabel("Measurement sequence")
        ax.set_ylabel(selected_param)
        ax.grid(alpha=0.25)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with chart_right:
        st.markdown("#### RF parameter correlation")
        corr_cols = [
            rf_source_cols[p] for p in available_rf
            if rf_source_cols[p]
        ]
        corr_df = filtered[corr_cols].apply(numeric_series).dropna(how="all")
        if len(corr_cols) >= 2 and len(corr_df) >= 2:
            corr = corr_df.corr()
            fig, ax = plt.subplots(figsize=(7, 3.5))
            image = ax.imshow(
                corr.values, vmin=-1, vmax=1, aspect="auto"
            )
            ax.set_xticks(
                range(len(corr.columns)),
                corr.columns, rotation=35, ha="right"
            )
            ax.set_yticks(range(len(corr.index)), corr.index)
            for i in range(len(corr.index)):
                for j in range(len(corr.columns)):
                    if pd.notna(corr.iloc[i, j]):
                        ax.text(
                            j, i, f"{corr.iloc[i, j]:.2f}",
                            ha="center", va="center", fontsize=8
                        )
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info(
                "At least two RF parameters with numeric samples "
                "are required for correlation."
            )

    for label in ["DL Throughput", "UL Throughput", "Ping"]:
        col = mapping.get(label)
        if col:
            vals = numeric_series(filtered[col]).dropna()
            if not vals.empty:
                st.metric(f"Average {label}", f"{vals.mean():.2f}")


with tab_mobility:
    st.markdown("#### Cell distribution and mobility indicators")
    cell_col = mapping["Cell ID"]
    event_col = mapping["Event"]

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Unique detected cells",
        f"{filtered['_detected_cell_key'].nunique():,}"
        if cell_identity_cols else "Not available"
    )

    if event_col:
        event_text = filtered[event_col].fillna("").astype(str)
        handover_mask = event_text.str.contains(
            r"handover|ho_|irat", case=False, regex=True
        )
        m2.metric(
            "Handover / IRAT event rows",
            f"{int(handover_mask.sum()):,}"
        )
    else:
        m2.metric("Handover / IRAT event rows", "Not available")

    m3.metric(
        "Rows with timestamp",
        f"{filtered['_parsed_time'].notna().sum():,}"
    )

    if not cell_summary.empty:
        st.markdown("**Detected cells and measurement distribution**")
        st.dataframe(
            cell_summary.drop(columns=["_detected_cell_key"]),
            hide_index=True, use_container_width=True
        )

        st.markdown("**Measurement count by detected cell**")
        chart_data = cell_summary.copy()
        chart_data["Cell"] = [
            f"Cell {i + 1}" for i in range(len(chart_data))
        ]
        st.bar_chart(
            chart_data.set_index("Cell")["Records"]
        )
    elif cell_col:
        st.info(
            "Cell ID is present, but there are no usable network identity records."
        )
    else:
        st.info("Cell identity fields were not detected.")

    if event_col:
        st.markdown("**Event / details distribution**")
        events = (
            filtered[event_col].fillna("Blank").astype(str)
            .value_counts().head(25)
        )
        st.dataframe(
            events.rename_axis("Event").reset_index(name="Records"),
            hide_index=True, use_container_width=True
        )
    else:
        st.info(
            "No Event/Details column was detected. "
            "Handover event analysis cannot be calculated from this file."
        )

    st.caption(
        "A serving-cell change count is not inferred from row order alone. "
        "Reliable handover counts require timestamped serving-cell records "
        "or explicit event markers."
    )


with tab_cell_compare:
    st.markdown("#### PCI / PSC-wise RF performance comparison")
    st.caption(
        "This comparison uses the active PLMN, technology, band, TAC, ARFCN and date filters, "
        "but deliberately ignores the sidebar PCI and Cell ID filters so that two cells can "
        "be compared side by side. RF quality and value-range filters are also excluded to "
        "avoid biasing the per-cell averages."
    )

    pci_col = mapping.get("PCI")
    if not pci_col or pci_col not in comparison_filtered.columns:
        st.warning("PCI / PSC column was not detected. A cell-wise comparison cannot be created.")
    else:
        compare_data = comparison_filtered.copy()
        compare_data[pci_col] = compare_data[pci_col].astype("string").str.strip()
        compare_data = compare_data[
            compare_data[pci_col].notna() & compare_data[pci_col].ne("")
        ].copy()
        pci_options = safe_unique(compare_data[pci_col])

        if len(pci_options) < 2:
            st.warning(
                f"Only {len(pci_options)} PCI / PSC value(s) are available in the comparison dataset. "
                "At least two are required. Check the uploaded records and active non-PCI filters."
            )
            if pci_options:
                st.write("Detected PCI / PSC:", ", ".join(pci_options))
        else:
            preferred = [v for v in ["21", "51"] if v in pci_options]
            default_pcis = preferred if len(preferred) == 2 else pci_options[:2]
            selected_pcis = st.multiselect(
                "Select two or more PCI / PSC values to compare",
                options=pci_options,
                default=default_pcis,
                key="cell_comparison_pcis"
            )

            if len(selected_pcis) < 2:
                st.info("Select at least two PCI / PSC values to display the comparison.")
            else:
                compare_data = compare_data[
                    compare_data[pci_col].isin(selected_pcis)
                ].copy()

                compare_rows = []
                for pci_value in selected_pcis:
                    cell_data = compare_data[compare_data[pci_col] == pci_value]
                    item = {
                        "PCI / PSC": pci_value,
                        "Samples": int(len(cell_data)),
                        "GPS points": int(cell_data[[lat_col, lon_col]].dropna().shape[0]),
                    }
                    if mapping.get("Cell ID"):
                        item["Cell ID(s)"] = ", ".join(
                            safe_unique(cell_data[mapping["Cell ID"]])[:8]
                        )
                    for metric in ["RSRP", "RSRQ", "SINR"]:
                        source = rf_source_cols.get(metric)
                        if source and source in cell_data.columns:
                            values = numeric_series(cell_data[source]).dropna()
                            item[f"Avg {metric}"] = round(values.mean(), 2) if not values.empty else np.nan
                            if metric == "RSRP":
                                item["Min RSRP"] = round(values.min(), 2) if not values.empty else np.nan
                                item["Max RSRP"] = round(values.max(), 2) if not values.empty else np.nan
                        else:
                            item[f"Avg {metric}"] = np.nan
                            if metric == "RSRP":
                                item["Min RSRP"] = np.nan
                                item["Max RSRP"] = np.nan
                    item["Mean Latitude"] = round(cell_data[lat_col].mean(), 6) if not cell_data.empty else np.nan
                    item["Mean Longitude"] = round(cell_data[lon_col].mean(), 6) if not cell_data.empty else np.nan
                    item["North-South span (km)"] = round(
                        (cell_data[lat_col].max() - cell_data[lat_col].min()) * 111.32, 3
                    ) if len(cell_data) else np.nan
                    item["East-West span (km)"] = round(
                        (cell_data[lon_col].max() - cell_data[lon_col].min())
                        * 111.32 * np.cos(np.radians(cell_data[lat_col].mean())), 3
                    ) if len(cell_data) else np.nan
                    compare_rows.append(item)

                comparison_summary = pd.DataFrame(compare_rows)
                metric_cols = [c for c in ["Samples", "GPS points", "Avg RSRP", "Avg RSRQ", "Avg SINR", "Min RSRP", "Max RSRP"] if c in comparison_summary.columns]
                metric_grid = st.columns(min(4, len(selected_pcis)))
                for idx, pci_value in enumerate(selected_pcis):
                    row_data = comparison_summary[comparison_summary["PCI / PSC"] == pci_value].iloc[0]
                    with metric_grid[idx % len(metric_grid)]:
                        st.markdown(f"**PCI {pci_value}**")
                        st.metric("Samples", f"{int(row_data['Samples']):,}")
                        if "Avg RSRP" in row_data and pd.notna(row_data["Avg RSRP"]):
                            st.metric("Average RSRP", f"{row_data['Avg RSRP']:.2f} dBm")
                        if "Avg RSRQ" in row_data and pd.notna(row_data["Avg RSRQ"]):
                            st.metric("Average RSRQ", f"{row_data['Avg RSRQ']:.2f} dB")
                        if "Avg SINR" in row_data and pd.notna(row_data["Avg SINR"]):
                            st.metric("Average SINR", f"{row_data['Avg SINR']:.2f} dB")

                st.markdown("**Cell-wise RF statistics and geographic extent**")
                st.dataframe(comparison_summary, hide_index=True, use_container_width=True)

                chart_metrics = [m for m in ["Avg RSRP", "Avg RSRQ", "Avg SINR"] if m in comparison_summary.columns and comparison_summary[m].notna().any()]
                if chart_metrics:
                    chart_choice = st.selectbox(
                        "RF metric for side-by-side chart",
                        chart_metrics,
                        key="cell_comparison_chart_metric"
                    )
                    chart_frame = comparison_summary.set_index("PCI / PSC")[[chart_choice]]
                    st.bar_chart(chart_frame)

                st.markdown("**Geographic distribution of selected PCI / PSC values**")
                geo = compare_data.dropna(subset=[lat_col, lon_col]).copy()
                if not geo.empty:
                    map_center = [geo[lat_col].mean(), geo[lon_col].mean()]
                    compare_map = folium.Map(
                        location=map_center, zoom_start=14,
                        control_scale=True, tiles="OpenStreetMap",
                        prefer_canvas=True
                    )
                    Fullscreen(position="topright").add_to(compare_map)
                    pci_colors = {value: pci_color(value) for value in selected_pcis}
                    for pci_value in selected_pcis:
                        pci_geo = geo[geo[pci_col] == pci_value]
                        coords = pci_geo[[lat_col, lon_col]].values.tolist()
                        if len(coords) > 1:
                            folium.PolyLine(
                                coords, color=pci_colors[pci_value], weight=3,
                                opacity=0.65, tooltip=f"PCI {pci_value} drive-test path"
                            ).add_to(compare_map)
                        # Limit rendered markers for large drive-test files while retaining all samples in statistics.
                        marker_data = pci_geo if len(pci_geo) <= 3000 else pci_geo.iloc[::max(1, len(pci_geo)//3000)]
                        for _, point in marker_data.iterrows():
                            popup_parts = [
                                f"<b>PCI / PSC:</b> {html.escape(str(pci_value))}",
                                f"<b>Latitude:</b> {point[lat_col]:.6f}",
                                f"<b>Longitude:</b> {point[lon_col]:.6f}",
                            ]
                            for metric in ["RSRP", "RSRQ", "SINR"]:
                                source = rf_source_cols.get(metric)
                                if source and source in point.index and pd.notna(point[source]):
                                    popup_parts.append(f"<b>{metric}:</b> {float(point[source]):.2f}")
                            folium.CircleMarker(
                                [point[lat_col], point[lon_col]], radius=5,
                                color=pci_colors[pci_value], fill=True,
                                fill_color=pci_colors[pci_value], fill_opacity=0.85,
                                weight=1, popup=folium.Popup("<br>".join(popup_parts), max_width=300),
                                tooltip=f"PCI {pci_value}"
                            ).add_to(compare_map)
                    bounds = geo[[lat_col, lon_col]].values.tolist()
                    if bounds:
                        compare_map.fit_bounds(bounds, padding=(25, 25))
                    folium.LayerControl(collapsed=False).add_to(compare_map)
                    components.html(compare_map.get_root().render(), height=620, scrolling=False)
                    st.caption(
                        "All available GPS samples are included in the statistics. For display performance, "
                        "the map may draw a representative subset when a PCI has more than 3,000 samples."
                    )
                else:
                    st.info("No valid GPS points are available for the selected PCI / PSC values.")

                st.download_button(
                    "⬇️ Download cell comparison CSV",
                    data=comparison_summary.to_csv(index=False).encode("utf-8-sig"),
                    file_name="private_5g_cell_wise_comparison.csv",
                    mime="text/csv",
                    use_container_width=True
                )


with tab_records:
    st.markdown("#### Filtered RF measurements")
    display_cols = []

    for key in [
        "Timestamp", "Date", "Time", "PLMN", "Cell ID", "PCI",
        "TAC", "ARFCN", "Band", "Latitude", "Longitude", "Speed"
    ]:
        col = mapping.get(key)
        if col and col not in display_cols:
            display_cols.append(col)

    for name in available_rf:
        col = rf_source_cols[name]
        if col and col not in display_cols:
            display_cols.append(col)

    for key in ["DL Throughput", "UL Throughput", "Ping", "Event"]:
        col = mapping.get(key)
        if col and col not in display_cols:
            display_cols.append(col)

    if not display_cols:
        display_cols = filtered.columns.tolist()

    records_view = filtered[display_cols].copy()
    search = st.text_input(
        "Search within displayed records",
        placeholder="Enter Cell ID, PCI/PSC, PLMN, event..."
    )
    if search:
        mask = records_view.astype(str).apply(
            lambda col: col.str.contains(
                re.escape(search), case=False, na=False
            )
        ).any(axis=1)
        records_view = records_view[mask]

    st.caption(
        f"Showing {len(records_view):,} records after filters and search."
    )
    st.dataframe(
        records_view, use_container_width=True,
        hide_index=True, height=520
    )


with tab_export:
    st.markdown("#### Export filtered results")
    export_cols = list(dict.fromkeys(
        [c for c in display_cols if c in filtered.columns]
        + [lat_col, lon_col, selected_col]
    ))
    export_df = filtered[export_cols].copy()

    summary_data = []
    for name in available_rf:
        vals = numeric_series(filtered[rf_source_cols[name]]).dropna()
        if not vals.empty:
            summary_data.append({
                "Parameter": name,
                "Samples": len(vals),
                "Average": round(vals.mean(), 2),
                "Minimum": round(vals.min(), 2),
                "Maximum": round(vals.max(), 2),
            })
    summary_df = pd.DataFrame(summary_data)

    cell_export = (
        cell_summary.drop(columns=["_detected_cell_key"]).copy()
        if not cell_summary.empty else pd.DataFrame()
    )

    csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ Download filtered CSV",
        data=csv_bytes,
        file_name="private_5g_rf_filtered.csv",
        mime="text/csv",
        use_container_width=True
    )

    try:
        xlsx_bytes = make_excel(
            export_df, summary_df, cell_export
        )
        st.download_button(
            "⬇️ Download Excel report (measurements + KPI + cell summary)",
            data=xlsx_bytes,
            file_name="private_5g_rf_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
    except Exception as exc:
        st.warning(
            f"Excel export is unavailable: {exc}. "
            "Install openpyxl to enable it."
        )

    st.markdown("#### Export preview — RF KPI summary")
    st.dataframe(
        summary_df, hide_index=True, use_container_width=True
    )

    if not cell_export.empty:
        st.markdown("#### Export preview — Detected cell summary")
        st.dataframe(
            cell_export, hide_index=True, use_container_width=True
        )

    st.caption(
        "The Excel export contains filtered measurements, RF KPI summary "
        "and detected-cell summary. It is not a calibrated propagation "
        "or acceptance report."
    )


st.markdown("---")
st.caption(
    "5G Private Network RF Mapper | Local file processing | "
    "No data is uploaded by this script to an external analytics service."
)
