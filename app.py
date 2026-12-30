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
    page_title="Private 5G Drive Test Analyzer",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: #07111f; color: #e6edf7; }
[data-testid="stAppViewContainer"] { background: linear-gradient(135deg,#07111f 0%,#0b1728 55%,#0a1422 100%); }
[data-testid="stHeader"] { background: rgba(7,17,31,.88); }
.block-container {padding-top: .7rem; padding-bottom: 1.5rem; max-width: 1900px;}
[data-testid="stSidebar"] { background: #091727; border-right: 1px solid #29435d; min-width: 285px; max-width: 330px; }
[data-testid="stVerticalBlockBorderWrapper"] { background: #0b1b2d; border-color: #29435d; border-radius: 8px; }
[data-testid="stHorizontalBlock"] { gap: .75rem; }
[data-testid="stMetric"] { border-radius: 6px; box-shadow: none; }
[data-testid="stTabs"] { background: #0a1929; padding: 5px 8px 0; border: 1px solid #203a54; border-radius: 7px; }
[data-testid="stMetric"] { background: linear-gradient(145deg,#10243a,#0d1d30); border: 1px solid #23415f; padding: 13px 15px; border-radius: 13px; box-shadow: 0 5px 18px rgba(0,0,0,.16); }
[data-testid="stMetricLabel"] { color: #9eb4cc; font-size: .78rem; }
[data-testid="stMetricValue"] { color: #f1f6fc; font-size: 1.55rem; }
[data-testid="stMetricDelta"] { font-size: .75rem; }
[data-testid="stTabs"] button { color: #b7c8da; font-weight: 650; }
[data-testid="stTabs"] button[aria-selected="true"] { color: #63c7ff; border-bottom-color: #28a9ed; }
[data-testid="stExpander"] { background: #0d1d30; border: 1px solid #1e3854; border-radius: 12px; }
[data-testid="stDataFrame"] { border: 1px solid #1e3854; border-radius: 10px; }
[data-testid="stAlert"] { border-radius: 10px; }
.stButton>button, .stDownloadButton>button { border-radius: 9px; border: 1px solid #2d5c82; background: #123451; color: #eaf6ff; }
.stButton>button:hover, .stDownloadButton>button:hover { border-color: #45bfff; color: white; }
h1,h2,h3,h4 { color: #f0f6ff !important; }
p, label, .stMarkdown { color: #d4e0ed; }
small, [data-testid="stCaptionContainer"] { color: #8fa7bf !important; }
hr { border-color: #1e3854; }
</style>
""", unsafe_allow_html=True)

# Keep Matplotlib charts visually consistent with the dark application shell.
plt.rcParams.update({
    "figure.facecolor": "#0d1d30",
    "axes.facecolor": "#0d1d30",
    "axes.edgecolor": "#45617d",
    "axes.labelcolor": "#d4e0ed",
    "xtick.color": "#b7c8da",
    "ytick.color": "#b7c8da",
    "text.color": "#e6edf7",
    "grid.color": "#29435d",
    "savefig.facecolor": "#0d1d30",
})

head_a, head_b = st.columns([3, 1])
with head_a:
    st.title("📡 Private 5G Drive Test Analyzer")
    st.caption("Nemo Analyze-inspired engineering workspace • Map • RF measurements • Events • Cell analysis")
with head_b:
    st.markdown("<div style='text-align:right;padding-top:18px;color:#58d2a3;font-weight:700'>● LOCAL ANALYTICS</div><div style='text-align:right;color:#8fa7bf;font-size:12px'>Private 5G engineering edition</div>", unsafe_allow_html=True)
st.caption("Additional engineering modules: 5G NR • QoS • Neighbour / PCI • Session comparison • Data quality")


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


def make_excel(dataframe, summary, cell_summary=None, quality_summary=None,
               data_quality=None, throughput_summary=None):
    """Create a multi-sheet engineering workbook with readable formatting."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        dataframe.to_excel(writer, sheet_name="Filtered Measurements", index=False)
        summary.to_excel(writer, sheet_name="KPI Summary", index=False)
        if cell_summary is not None and not cell_summary.empty:
            cell_summary.to_excel(writer, sheet_name="Cell Summary", index=False)
        if quality_summary is not None and not quality_summary.empty:
            quality_summary.to_excel(writer, sheet_name="RF Quality Split", index=False)
        if data_quality is not None and not data_quality.empty:
            data_quality.to_excel(writer, sheet_name="Data Quality", index=False)
        if throughput_summary is not None and not throughput_summary.empty:
            throughput_summary.to_excel(writer, sheet_name="Traffic KPIs", index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cells in ws.columns:
                letter = cells[0].column_letter
                width = min(42, max(12, max(len(str(c.value or "")) for c in cells) + 2))
                ws.column_dimensions[letter].width = width
            for cell in ws[1]:
                cell.font = cell.font.copy(bold=True, color="FFFFFF")
                cell.fill = __import__("openpyxl").styles.PatternFill(
                    fill_type="solid", fgColor="17365D"
                )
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
    "Ping": find_col(cols, ["Ping", "PING", "Ping_ms", "Latency", "RTT"]),
    "Jitter": find_col(cols, ["Jitter", "Jitter_ms", "Ping Jitter"]),
    "Packet Loss": find_col(cols, ["Packet Loss", "PacketLoss", "Packet_Loss", "Loss %", "PacketLossPercent"]),
}

technology_col = find_col(
    cols, ["NetworkTech", "Network Technology", "Technology", "Mode"]
)

# Optional 5G NR / protocol / radio scheduler fields. These remain optional:
# the app only analyses them when the source log actually contains them.
advanced_aliases = {
    "SS-RSRP": ["SS-RSRP", "SSRSRP", "SS RSRP", "NR SS-RSRP"],
    "SS-RSRQ": ["SS-RSRQ", "SSRSRQ", "SS RSRQ", "NR SS-RSRQ"],
    "SS-SINR": ["SS-SINR", "SSSINR", "SS SINR", "NR SS-SINR"],
    "CSI-RSRP": ["CSI-RSRP", "CSI RSRP"],
    "CSI-RSRQ": ["CSI-RSRQ", "CSI RSRQ"],
    "CSI-SINR": ["CSI-SINR", "CSI SINR"],
    "MCS": ["MCS", "DL MCS", "UL MCS", "PDSCH MCS", "PUSCH MCS"],
    "CQI": ["CQI", "Wideband CQI", "WB CQI"],
    "RI": ["RI", "Rank Indicator", "Rank"],
    "Modulation": ["Modulation", "QAM", "DL Modulation", "UL Modulation"],
    "Bandwidth": ["Bandwidth", "Channel Bandwidth", "NR Bandwidth"],
    "NR PCI": ["NR PCI", "NR-PCI", "Physical Cell ID NR"],
    "NR ARFCN": ["NR ARFCN", "NR-ARFCN", "NRARFCN", "NR EARFCN"],
    "gNB ID": ["gNB ID", "gNodeB ID", "gNBID"],
    "NCI": ["NCI", "NR Cell Identity", "NR Cell ID"],
    "TDD Pattern": ["TDD Pattern", "UL DL Pattern"],
    "SSB Index": ["SSB Index", "SSB Beam Index", "Beam Index", "SSB_ID"],
    "CA Status": ["CA Status", "Carrier Aggregation", "CA", "SCell Status"],
    "Secondary Cell": ["Secondary Cell", "SCell", "SecondCell_PCI", "SCell PCI"],
}
advanced_cols = {name: find_col(cols, aliases) for name, aliases in advanced_aliases.items()}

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

for key in ["DL Throughput", "UL Throughput", "Ping", "Jitter", "Packet Loss", "Speed"]:
    col = mapping.get(key)
    if col:
        df[col] = numeric_series(df[col])
for key, col in advanced_cols.items():
    if col and key not in ["Modulation", "CA Status", "Secondary Cell", "TDD Pattern"]:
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

# Keep a clean engineering dataset for KPI calculations. Display-only RF quality
# and numeric range filters must not bias averages of the other RF parameters.
analysis_filtered = filtered.copy()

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

avg_rsrp = metric_value(analysis_filtered, rf_source_cols.get("RSRP"), "mean")
avg_rsrq = metric_value(analysis_filtered, rf_source_cols.get("RSRQ"), "mean")
avg_sinr = metric_value(analysis_filtered, rf_source_cols.get("SINR"), "mean")
avg_rssi = metric_value(analysis_filtered, rf_source_cols.get("RSSI"), "mean")

unique_cells = (
    analysis_filtered["_detected_cell_key"].nunique()
    if cell_identity_cols else None
)
unique_plmns = (
    analysis_filtered[mapping["PLMN"]].nunique()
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
    metric_value(analysis_filtered, selected_col)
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


# Build report datasets once, using the network/date-filtered dataset.
quality_summary = pd.DataFrame()
if selected_col in analysis_filtered.columns:
    q = numeric_series(analysis_filtered[selected_col]).dropna().apply(
        lambda value: rf_quality(value, selected_param)
    ).value_counts()
    order = ["Excellent", "Good", "Fair", "Poor"]
    q = q.reindex(order, fill_value=0)
    q_total = int(q.sum())
    quality_summary = pd.DataFrame({
        "Quality": order, "Samples": q.values,
        "Percentage": [round(v / q_total * 100, 2) if q_total else 0 for v in q.values]
    })

data_quality_rows = [
    {"Check": "Source records", "Count": int(len(raw_df)), "Percentage": 100.0},
    {"Check": "Valid GPS records", "Count": int(gps_count),
     "Percentage": round(gps_count / len(raw_df) * 100, 2) if len(raw_df) else 0},
    {"Check": "Rows after network/date filters", "Count": int(len(analysis_filtered)),
     "Percentage": round(len(analysis_filtered) / len(raw_df) * 100, 2) if len(raw_df) else 0},
    {"Check": f"Valid {selected_param} records", "Count": int(numeric_series(analysis_filtered[selected_col]).notna().sum()),
     "Percentage": round(numeric_series(analysis_filtered[selected_col]).notna().mean() * 100, 2) if len(analysis_filtered) else 0},
    {"Check": "Rows with timestamp", "Count": int(analysis_filtered["_parsed_time"].notna().sum()),
     "Percentage": round(analysis_filtered["_parsed_time"].notna().mean() * 100, 2) if len(analysis_filtered) else 0},
]
data_quality_df = pd.DataFrame(data_quality_rows)

traffic_rows = []
for traffic_name in ["DL Throughput", "UL Throughput", "Ping", "Speed"]:
    traffic_col = mapping.get(traffic_name)
    if traffic_col and traffic_col in analysis_filtered.columns:
        values = numeric_series(analysis_filtered[traffic_col]).dropna()
        if not values.empty:
            traffic_rows.append({
                "Metric": traffic_name, "Samples": int(len(values)),
                "Average": round(values.mean(), 3),
                "Minimum": round(values.min(), 3),
                "Maximum": round(values.max(), 3),
                "Median": round(values.median(), 3),
                "Source column": traffic_col,
            })
throughput_summary_df = pd.DataFrame(traffic_rows)

# ------------------------- tabs -------------------------

tab_workspace, tab_overview, tab_map, tab_analytics, tab_mobility, tab_cell_compare, tab_records, tab_export, tab_nr, tab_qos, tab_neighbour, tab_sessions, tab_quality, tab_guide = st.tabs([
    "🖥️ Drive Test Workspace", "📊 Overview", "🗺️ RF Coverage Map", "📈 RF Analytics", "🚗 Mobility",
    "📡 Cell-wise RF Comparison", "📋 Measurements", "⬇️ Export",
    "5G NR", "QoS", "Neighbour / PCI", "Session Compare", "Data Quality", "Quick Guide"
])


with tab_workspace:
    st.markdown("### Drive-test session workspace")
    status_left, status_mid, status_right = st.columns([1.2, 1, 1])
    status_left.markdown("**SESSION:** Imported drive-test log")
    status_mid.markdown(f"**RECORDS:** {len(filtered):,} selected / {len(raw_df):,} total")
    status_right.markdown(f"**RF VIEW:** {selected_param}")

    # Compact engineering KPI ribbon.
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("RSRP", f"{avg_rsrp} dBm" if avg_rsrp != "—" else "—")
    m2.metric("RSRQ", f"{avg_rsrq} dB" if avg_rsrq != "—" else "—")
    m3.metric("SINR", f"{avg_sinr} dB" if avg_sinr != "—" else "—")
    m4.metric("RSSI", f"{avg_rssi} dBm" if avg_rssi != "—" else "—")
    m5.metric("Detected cells", f"{unique_cells:,}" if unique_cells is not None else "—")
    m6.metric("GPS records", f"{gps_count:,}")

    map_panel, cell_panel = st.columns([2.15, 1], gap="small")
    with map_panel:
        with st.container(border=True):
            st.markdown("**MAP WINDOW — DRIVE ROUTE / RF COVERAGE**")
            if lat_col and lon_col and filtered[[lat_col, lon_col]].dropna().shape[0] > 0:
                workspace_map = make_map(
                    filtered, lat_col, lon_col, selected_col, selected_param,
                    cell_col=mapping["Cell ID"], pci_col=mapping["PCI"],
                    band_col=mapping["Band"], plmn_col=mapping["PLMN"],
                    time_col="_parsed_time", show_heat=show_heat,
                    show_points=show_points, show_route=show_route
                )
                components.html(workspace_map.get_root().render(), height=570, scrolling=False)
            else:
                st.warning("GPS coordinates are not available in the selected measurements.")
            st.caption("Map layers are controlled from the sidebar. Point colours represent PCI / PSC where available.")

    with cell_panel:
        with st.container(border=True):
            st.markdown("**SERVING CELL / NETWORK**")
            identity_fields = ["PLMN", "Cell ID", "PCI", "TAC", "Band", "ARFCN"]
            for field in identity_fields:
                source_col = mapping.get(field)
                vals = safe_unique(filtered[source_col]) if source_col and source_col in filtered else []
                st.markdown(f"**{field}:** {', '.join(vals[:4]) if vals else 'Not available'}")
            st.divider()
            st.markdown("**NEIGHBOUR / DETECTED CELLS**")
            if not cell_summary.empty:
                st.dataframe(cell_summary.drop(columns=["_detected_cell_key"], errors="ignore").head(12), hide_index=True, use_container_width=True, height=230)
            else:
                st.caption("No cell identity data detected in this log.")
            st.divider()
            st.markdown("**SESSION DETAILS**")
            st.caption(f"Source records: {len(raw_df):,}")
            st.caption(f"Filtered records: {len(filtered):,}")
            st.caption(f"GPS validity: {gps_pct:.1f}%")

    chart_panel, event_panel = st.columns([2.15, 1], gap="small")
    with chart_panel:
        with st.container(border=True):
            st.markdown("**MEASUREMENT WINDOWS — RF TREND**")
            trend_cols = [name for name in ["RSRP", "RSRQ", "SINR"] if rf_source_cols.get(name)]
            if mapping["Timestamp"] and trend_cols:
                trend = filtered.copy()
                trend["_workspace_time"] = pd.to_datetime(trend["_parsed_time"], errors="coerce")
                trend = trend.dropna(subset=["_workspace_time"]).sort_values("_workspace_time")
                if not trend.empty:
                    if len(trend) > 1800:
                        trend = trend.iloc[np.linspace(0, len(trend)-1, 1800).astype(int)]
                    fig, ax = plt.subplots(figsize=(12, 3.3))
                    for metric in trend_cols:
                        col_name = rf_source_cols[metric]
                        vals = numeric_series(trend[col_name])
                        ax.plot(trend["_workspace_time"], vals, label=metric, linewidth=1.15)
                    ax.set_xlabel("Measurement time")
                    ax.set_ylabel("RF level (dBm / dB)")
                    ax.grid(True, alpha=.22)
                    ax.legend(loc="upper right", ncol=3, frameon=False)
                    fig.autofmt_xdate()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                else:
                    st.info("Timestamp values could not be parsed for the RF trend chart.")
            else:
                st.info("Timestamp and RF measurement columns are required for synchronized trend charts.")
            st.caption("Charts are generated from recorded measurements; no missing RF samples are interpolated.")

    with event_panel:
        with st.container(border=True):
            st.markdown("**EVENT / MOBILITY LOG**")
            event_col = mapping.get("Event")
            if event_col and event_col in filtered.columns:
                event_rows = filtered[filtered[event_col].notna()][[c for c in ["_parsed_time", event_col, mapping.get("PCI"), mapping.get("Cell ID")] if c and c in filtered.columns]].copy()
                st.dataframe(event_rows.tail(15), hide_index=True, use_container_width=True, height=245)
                if event_rows.empty:
                    st.caption("No event records found in the selected log.")
            else:
                st.caption("No event column detected. Handover and mobility events will appear here when included in the source log.")

    with st.container(border=True):
        st.markdown("**MEASUREMENT RECORDS — LATEST SAMPLES**")
        display_cols = [c for c in ["_parsed_time", mapping.get("Latitude"), mapping.get("Longitude"), mapping.get("PLMN"), mapping.get("Band"), mapping.get("PCI"), mapping.get("Cell ID"), rf_source_cols.get("RSRP"), rf_source_cols.get("RSRQ"), rf_source_cols.get("SINR"), mapping.get("Speed"), mapping.get("Event")] if c and c in filtered.columns]
        st.dataframe(filtered[display_cols].tail(30), hide_index=True, use_container_width=True, height=260)

with tab_overview:
    st.info("Start here: upload a Gyokov TXT, CSV or Excel drive-test file. Use the sidebar filters to narrow the network, cell, PCI, band or date. The other tabs update from the selected dataset and filters.")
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
        quality_counts = quality_counts.reindex(quality_order, fill_value=0)
        q_total = int(quality_counts.sum())
        st.dataframe(
            pd.DataFrame({
                "Quality": quality_counts.index,
                "Records": quality_counts.values,
                "Share (%)": [round(v / q_total * 100, 1) if q_total else 0 for v in quality_counts.values]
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
        vals = numeric_series(analysis_filtered[col]).dropna()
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
        corr_df = analysis_filtered[corr_cols].apply(numeric_series).dropna(how="all")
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

    st.markdown("#### Traffic and latency KPIs")
    if not throughput_summary_df.empty:
        st.dataframe(throughput_summary_df, hide_index=True, use_container_width=True)
        dl_col, ul_col, ping_col = (mapping.get("DL Throughput"),
                                    mapping.get("UL Throughput"),
                                    mapping.get("Ping"))
        rf_for_corr = rf_source_cols.get("RSRP") or selected_col
        for label, traffic_col in [("DL Throughput", dl_col), ("UL Throughput", ul_col), ("Ping", ping_col)]:
            if traffic_col and traffic_col in analysis_filtered.columns and rf_for_corr in analysis_filtered.columns:
                pair = pd.DataFrame({
                    "RF": numeric_series(analysis_filtered[rf_for_corr]),
                    "Traffic": numeric_series(analysis_filtered[traffic_col])
                }).dropna()
                if len(pair) >= 3 and pair["RF"].nunique() > 1 and pair["Traffic"].nunique() > 1:
                    st.caption(f"Pearson correlation between {rf_for_corr} and {label}: {pair.corr().iloc[0, 1]:.3f} (n={len(pair):,}). Correlation does not establish causation.")
    else:
        st.info("No numeric throughput, ping or speed columns were detected.")


with tab_mobility:
    st.markdown("#### Cell distribution and mobility indicators")
    cell_col = mapping["Cell ID"]
    event_col = mapping["Event"]

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Unique detected cells",
        f"{analysis_filtered['_detected_cell_key'].nunique():,}"
        if cell_identity_cols else "Not available"
    )

    if event_col:
        event_text = analysis_filtered[event_col].fillna("").astype(str)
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
        f"{analysis_filtered['_parsed_time'].notna().sum():,}"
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
            analysis_filtered[event_col].fillna("Blank").astype(str)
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


with tab_nr:
    st.markdown("#### 5G NR radio and scheduler measurements")
    st.caption("Only source fields actually detected are analysed. SS-RSRP/RSRQ/SINR are distinct from LTE-style RSRP/RSRQ/SINR.")
    nr_names = ["SS-RSRP", "SS-RSRQ", "SS-SINR", "CSI-RSRP", "CSI-RSRQ", "CSI-SINR"]
    nr_rows = []
    for name in nr_names:
        source = advanced_cols.get(name)
        if source:
            vals = numeric_series(analysis_filtered[source]).dropna()
            if not vals.empty:
                nr_rows.append({"Parameter": name, "Source column": source, "Samples": len(vals), "Average": round(vals.mean(), 2), "Min": round(vals.min(), 2), "Max": round(vals.max(), 2)})
    if nr_rows:
        st.dataframe(pd.DataFrame(nr_rows), hide_index=True, use_container_width=True)
        selected_nr = st.selectbox("NR measurement trend", [r["Parameter"] for r in nr_rows], key="nr_trend_select")
        nr_source = advanced_cols[selected_nr]
        nr_series = analysis_filtered[["_parsed_time", nr_source]].dropna(subset=[nr_source]).copy()
        if nr_series["_parsed_time"].notna().any():
            nr_series = nr_series.sort_values("_parsed_time").set_index("_parsed_time")
            st.line_chart(nr_series[nr_source], height=280)
        else:
            st.line_chart(numeric_series(nr_series[nr_source]).reset_index(drop=True), height=240)
    else:
        st.info("No SS-RSRP, SS-RSRQ, SS-SINR or CSI radio measurements were detected in this dataset.")
    scheduler_rows = []
    for name in ["MCS", "CQI", "RI", "Modulation", "Bandwidth", "SSB Index", "TDD Pattern", "CA Status", "Secondary Cell", "gNB ID", "NCI"]:
        source = advanced_cols.get(name)
        if source:
            values = safe_unique(analysis_filtered[source])
            scheduler_rows.append({"Parameter": name, "Source column": source, "Unique values": analysis_filtered[source].nunique(dropna=True), "Observed values (sample)": ", ".join(values[:15])})
    if scheduler_rows:
        st.markdown("#### Scheduler, beam and carrier information")
        st.dataframe(pd.DataFrame(scheduler_rows), hide_index=True, use_container_width=True)
    st.caption("MCS, CQI, RI, modulation, SSB/beam, CA and gNB/NCI fields depend on handset/logger support. No values are inferred from RSRP.")

with tab_qos:
    st.markdown("#### User-experience and traffic quality")
    qos_specs = [("DL Throughput", "DL Throughput"), ("UL Throughput", "UL Throughput"), ("Ping latency", "Ping"), ("Jitter", "Jitter"), ("Packet loss", "Packet Loss")]
    qos_stats = []
    for label, key in qos_specs:
        source = mapping.get(key)
        if source:
            vals = numeric_series(analysis_filtered[source]).dropna()
            if not vals.empty:
                qos_stats.append({"Metric": label, "Source": source, "Samples": len(vals), "Average": round(vals.mean(), 3), "Median": round(vals.median(), 3), "Minimum": round(vals.min(), 3), "Maximum": round(vals.max(), 3), "P95": round(vals.quantile(.95), 3)})
    if qos_stats:
        st.dataframe(pd.DataFrame(qos_stats), hide_index=True, use_container_width=True)
        traffic_options = [key for _, key in qos_specs if mapping.get(key) and numeric_series(analysis_filtered[mapping[key]]).notna().any()]
        if traffic_options:
            selected_qos = st.selectbox("Traffic / QoS trend", traffic_options, format_func=lambda x: "Ping latency" if x == "Ping" else x, key="qos_trend")
            qcol = mapping[selected_qos]
            qdata = analysis_filtered[["_parsed_time", qcol]].dropna(subset=[qcol]).copy()
            if qdata["_parsed_time"].notna().any():
                qdata = qdata.sort_values("_parsed_time").set_index("_parsed_time")
                st.line_chart(qdata[qcol], height=280)
            else:
                st.line_chart(numeric_series(qdata[qcol]).reset_index(drop=True), height=240)
    else:
        st.info("No numeric throughput, latency, jitter or packet-loss fields were detected.")
    st.warning("A single Ping/Latency field is not sufficient to calculate jitter or packet loss. Those KPIs are shown only when explicitly present in the source logs.")

with tab_neighbour:
    st.markdown("#### Neighbour visibility and PCI reuse screening")
    pci_col = mapping.get("PCI")
    id_col = mapping.get("Cell ID")
    if pci_col and pci_col in analysis_filtered.columns:
        nd = analysis_filtered.dropna(subset=[pci_col, lat_col, lon_col]).copy()
        nd[pci_col] = nd[pci_col].astype(str).str.strip()
        nd = nd[nd[pci_col].ne("")]
        if not nd.empty:
            pci_summary = nd.groupby(pci_col).agg(Samples=(pci_col, "size"), Cell_IDs=(id_col, "nunique") if id_col else (pci_col, "nunique"), Mean_Latitude=(lat_col, "mean"), Mean_Longitude=(lon_col, "mean")).reset_index().rename(columns={pci_col:"PCI / PSC", "Cell_IDs":"Distinct Cell IDs"})
            pci_summary["Potential PCI reuse"] = pci_summary["Distinct Cell IDs"].gt(1).map({True:"Review", False:"Not observed"})
            st.dataframe(pci_summary, hide_index=True, use_container_width=True)
            st.caption("A PCI observed with multiple Cell IDs is a reuse indicator for engineering review, not proof of a collision. Confirm with synchronized neighbour and RF measurements.")
            # Approximate geographic co-observation bins; 0.001 degree is roughly 100 m.
            nd["_lat_bin"] = nd[lat_col].round(3)
            nd["_lon_bin"] = nd[lon_col].round(3)
            pairs = []
            for (la, lo), group in nd.groupby(["_lat_bin", "_lon_bin"]):
                vals = sorted(group[pci_col].dropna().astype(str).unique())
                if len(vals) > 1:
                    for i, a in enumerate(vals):
                        for b in vals[i+1:]:
                            pairs.append({"PCI A":a, "PCI B":b, "Approx. area latitude":la, "Approx. area longitude":lo, "Samples in area":len(group)})
            if pairs:
                st.markdown("**PCIs observed in the same approximate geographic area**")
                st.dataframe(pd.DataFrame(pairs).drop_duplicates(["PCI A","PCI B","Approx. area latitude","Approx. area longitude"]), hide_index=True, use_container_width=True)
            else:
                st.info("No overlapping PCI observations found at the approximate 100 m geographic bin resolution.")
        else:
            st.info("No usable PCI/PSC and GPS records are available.")
    else:
        st.info("PCI/PSC column was not detected. Neighbour and PCI reuse screening is unavailable.")

with tab_sessions:
    st.markdown("#### Compare another drive-test session")
    st.caption("Upload a second Gyokov TXT, CSV or Excel file. The comparison uses matching RF field names and does not merge or overwrite your current dataset.")
    second_file = st.file_uploader("Upload comparison session", type=["txt","csv","xlsx","xls"], key="second_session_upload")
    if second_file is not None:
        try:
            ext = Path(second_file.name).suffix.lower()
            if ext == ".txt":
                second_df = read_gyokov_txt(second_file)
            elif ext == ".csv":
                second_df = pd.read_csv(second_file, low_memory=False)
            else:
                second_df = pd.read_excel(second_file)
            second_rf = {name: find_col(second_df.columns, aliases) for name, aliases in rf_candidates.items()}
            session_rows = []
            for name in available_rf:
                col_a = rf_source_cols.get(name)
                col_b = second_rf.get(name)
                if col_a and col_b:
                    a = numeric_series(analysis_filtered[col_a]).dropna()
                    b = numeric_series(second_df[col_b]).dropna()
                    if not a.empty or not b.empty:
                        session_rows.append({"Metric":name,"Session A samples":len(a),"Session A average":round(a.mean(),2) if not a.empty else np.nan,"Session B samples":len(b),"Session B average":round(b.mean(),2) if not b.empty else np.nan,"Average difference (B-A)":round(b.mean()-a.mean(),2) if not a.empty and not b.empty else np.nan})
            if session_rows:
                session_compare = pd.DataFrame(session_rows)
                st.dataframe(session_compare, hide_index=True, use_container_width=True)
                st.bar_chart(session_compare.set_index("Metric")[["Session A average","Session B average"]])
                st.download_button("Download session comparison CSV", session_compare.to_csv(index=False).encode("utf-8-sig"), file_name="drive_test_session_comparison.csv", mime="text/csv")
            else:
                st.warning("No matching numeric RF parameters were found between the two sessions.")
            st.caption(f"Session B: {len(second_df):,} rows, {len(second_df.columns):,} columns. This is a summary comparison; geographic route comparison requires valid coordinates in both sessions.")
        except Exception as exc:
            st.error(f"Could not read comparison session: {exc}")
    else:
        st.info("Upload a second session to compare average RF performance against the current filtered session.")

with tab_quality:
    st.markdown("#### Measurement integrity and data completeness")
    st.dataframe(data_quality_df, hide_index=True, use_container_width=True)
    quality_checks = []
    for name, col in [("Latitude",lat_col),("Longitude",lon_col),("PCI / PSC",mapping.get("PCI")),("Cell ID",mapping.get("Cell ID")),("Timestamp",mapping.get("Timestamp")),("RSRP",rf_source_cols.get("RSRP")),("RSRQ",rf_source_cols.get("RSRQ")),("SINR",rf_source_cols.get("SINR"))]:
        if col and col in raw_df.columns:
            missing = int(raw_df[col].isna().sum() + raw_df[col].astype(str).str.strip().eq("").sum())
            quality_checks.append({"Field":name,"Source column":col,"Missing records":missing,"Completeness (%)":round((len(raw_df)-missing)/len(raw_df)*100,2) if len(raw_df) else 0})
    st.markdown("**Field completeness**")
    if quality_checks:
        st.dataframe(pd.DataFrame(quality_checks), hide_index=True, use_container_width=True)
    else:
        st.info("No optional field completeness checks could be calculated.")
    st.markdown("**Import and processing status**")
    st.write({"Loaded rows":int(len(raw_df)),"Valid GPS rows":int(gps_count),"Rows used for current network/date analysis":int(len(analysis_filtered)),"Rows currently displayed after RF filters":int(len(filtered)),"Source file":uploaded.name if uploaded is not None else "Live master dataset"})
    st.caption("Coordinate validation checks legal latitude/longitude ranges. It does not verify GPS accuracy or map-matching quality.")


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

    for key in ["DL Throughput", "UL Throughput", "Ping", "Jitter", "Packet Loss", "Event"]:
        col = mapping.get(key)
        if col and col not in display_cols:
            display_cols.append(col)

    for name, col in advanced_cols.items():
        if col and col in filtered.columns and col not in display_cols:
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
        vals = numeric_series(analysis_filtered[rf_source_cols[name]]).dropna()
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
            export_df, summary_df, cell_export, quality_summary,
            data_quality_df, throughput_summary_df
        )
        st.download_button(
            "⬇️ Download professional Excel report (6 worksheets)",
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

    st.markdown("#### Data quality checks")
    st.dataframe(data_quality_df, hide_index=True, use_container_width=True)
    if not throughput_summary_df.empty:
        st.markdown("#### Traffic KPI preview")
        st.dataframe(throughput_summary_df, hide_index=True, use_container_width=True)

    st.caption(
        "The Excel export contains measurements, RF KPI, cell summary, "
        "quality split, data quality and traffic KPIs. It is not a calibrated propagation "
        "or acceptance report."
    )


with tab_guide:
    st.markdown("#### How to use the RF Mapper")
    st.markdown("""
    **1. Load your drive-test data**
    - Upload a Gyokov / G-Net tab-separated TXT file, CSV, or Excel workbook (`.xlsx` / `.xls`).
    - Alternatively, place Gyokov TXT files in the application's `live_data/incoming` folder and use the live-folder import controls.
    - The application keeps the original source columns and maps recognised fields to standard RF names for analysis.

    **2. Apply filters**
    - Use the sidebar to select PLMN, technology, band, TAC, ARFCN, PCI / PSC, Cell ID, date range, RF parameter, quality level, and value range where available.
    - An empty multi-select means **include all values**. The cell-comparison tab intentionally ignores PCI and Cell ID filters so two cells can be compared side by side.

    **3. Read the RF measurements**
    | Parameter | What it tells you | Typical unit |
    |---|---|---|
    | RSRP | Reference signal strength; indicates received coverage level | dBm |
    | RSRQ | Reference signal quality; affected by interference and loading | dB |
    | SINR | Signal compared with interference and noise; higher is generally better | dB |
    | RSSI | Total received wideband power, including wanted and unwanted energy | dBm |
    | PCI / PSC | Physical cell identity broadcast by the radio cell | Number |
    | Cell ID / NCI | Logical cell identity; distinct from PCI | Identifier |
    | TAC | Tracking Area Code used for mobility / registration area identification | Number |
    | ARFCN | Radio channel number identifying the carrier frequency | Number |

    **4. Understand the map**
    - Each point is a GPS-tagged measurement. Point colour identifies PCI / PSC when detected; otherwise it uses the selected RF quality band.
    - The route joins measurement points in timestamp order when timestamps are available.
    - The heatmap visualises the selected RF quality score. It is not a calibrated propagation model or guaranteed coverage prediction.

    **5. Understand the quality labels**
    - The current indicative thresholds are: RSRP `-80 / -90 / -100 dBm`; RSRQ `-10 / -15 / -20 dB`; SINR `20 / 13 / 0 dB`; RSSI `-65 / -75 / -85 dBm`.
    - These are screening thresholds for visual analysis, not universal 3GPP acceptance limits. Apply your project's agreed acceptance criteria before declaring a location pass or fail.

    **6. Use the additional engineering tabs**
    - **5G NR:** displays SS-RSRP, SS-RSRQ, SS-SINR, CSI, MCS, CQI, RI, modulation, bandwidth, SSB / beam and carrier-aggregation fields only when they exist in the source file.
    - **QoS:** summarises throughput, ping / latency, jitter and packet loss when those measurements are explicitly present. Ping alone cannot be used to calculate jitter or packet loss.
    - **Neighbour / PCI:** screens for PCI reuse patterns. A PCI seen with multiple Cell IDs is an indicator for investigation, not proof of a collision.
    - **Session Compare:** compares RF averages from a second uploaded session with the active filtered session; it does not merge the sessions.
    - **Data Quality:** reports GPS and field completeness so missing or invalid records can be identified before interpreting results.

    **7. Export results**
    - CSV contains the filtered measurement records.
    - Excel contains filtered measurements, KPI summary, detected cell summary, RF quality split, data quality and traffic KPI sheets when data is available.
    - The report is an engineering analysis aid. It is not a calibrated RF acceptance or propagation report.
    """)
    st.markdown("#### Gyokov / G-Net field mapping")
    st.dataframe(pd.DataFrame([
        {"Standard dashboard field": "RSRP", "Recognised source names": "RSRP, Level"},
        {"Standard dashboard field": "RSSI", "Recognised source names": "RSSI, LTERSSI"},
        {"Standard dashboard field": "RSRQ", "Recognised source names": "RSRQ, Qual"},
        {"Standard dashboard field": "SINR", "Recognised source names": "SINR, SNR"},
        {"Standard dashboard field": "PCI / PSC", "Recognised source names": "PCI, PSC, Physical Cell ID"},
        {"Standard dashboard field": "Cell ID", "Recognised source names": "Cell ID, CellID, NR Cell ID, NCI, ECI, XCI, CGI"},
        {"Standard dashboard field": "Coordinates", "Recognised source names": "Latitude / Lat and Longitude / Lon / Long / Lng"},
    ]), hide_index=True, use_container_width=True)
    st.caption("A field is only calculated when a matching source column and usable values are present. Missing fields are not fabricated.")


st.markdown("---")
st.caption(
    "5G Private Network RF Mapper | Dark Engineering Edition | Local file processing | "
    "No data is uploaded by this script to an external analytics service."
)
