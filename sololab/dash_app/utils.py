"""Small shared helpers used across pages: uploaded-file handling, instrument
status badge text, and a generic editable-list modal (reused for STIX energy
ranges, RPW frequencies and EPD channels in pages/plot_prefs.py).
"""
import base64
import contextlib
import glob
import os
import re
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import dash_bootstrap_components as dbc
import diskcache
import numpy as np
import pandas as pd
from dash import Input, Output, State, callback, dash_table, html
from dash.exceptions import PreventUpdate

from sololab.rpw_read import RPW_CDAWEB_L3_TYPES
from sololab.values import std_date_fmt

# All datetime text inputs in the Dash app (bkg start/end, combined-plot
# date range) use this plain, unambiguous format.
DT_INPUT_FMT = "%Y-%m-%d %H:%M:%S"


# Downloads running at once, over all users of this process: enough to stop
# instruments waiting for each other, few enough to go easy on SOAR.
MAX_DOWNLOADS = 4
download_slots = threading.BoundedSemaphore(MAX_DOWNLOADS)


def run_parallel(fn, items):
    """[fn(x) for x in items] in threads, in the same order. An item that fails
    gives its exception instead of a result, so it doesn't drop the others.
    Only for waiting on servers: hold `download_slots` around the download
    itself, never around a nested run_parallel (that could deadlock)."""
    def call(x):
        try:
            return fn(x)
        except Exception as exc:  # noqa: BLE001 - handed to the caller
            return exc

    with ThreadPoolExecutor(MAX_DOWNLOADS) as pool:
        return list(pool.map(call, items))


def parse_dt_input(value):
    """DT_INPUT_FMT string -> datetime, or None if value is falsy."""
    if not value:
        return None
    return datetime.strptime(value.strip(), DT_INPUT_FMT)


def _to_pydatetime(value):
    """datetime | numpy.datetime64 | pandas.Timestamp -> datetime.datetime.
    rpw_read.py's PSD dicts store `time` as numpy.datetime64 (via
    _coerce_time_data), while stix_read.py's counts dicts store plain
    datetime.datetime objects - callers here deal with both."""
    return pd.Timestamp(value).to_pydatetime()


def format_dt_input(value):
    """datetime | numpy.datetime64 -> DT_INPUT_FMT string, or "" if None."""
    if value is None:
        return ""
    return _to_pydatetime(value).strftime(DT_INPUT_FMT)


def to_stix_date_str(value):
    """datetime -> sololab.values.std_date_fmt string. stix_read.py parses
    date/bkg-range strings with a strict `datetime.strptime(x, std_date_fmt)`
    (unlike rpw_read.py's more permissive _parse_date), so STIX call sites
    must format explicitly to this exact format."""
    return _to_pydatetime(value).strftime(std_date_fmt)

INSTRUMENT_LABELS = {
    "stix": "STIX",
    "rpw_hfr": "RPW-HFR",
    "rpw_tnr": "RPW-TNR",
    "epd": "EPD",
}


# Upload handling -----------------------------------------------------------------


def decode_upload(contents):
    """dcc.Upload's `contents` data-URI string -> raw bytes."""
    _, content_string = contents.split(",", 1)
    return base64.b64decode(content_string)


@contextlib.contextmanager
def tempfile_from_bytes(data, filename):
    """Write bytes to a temp file preserving the ORIGINAL filename (not just
    its extension): stix_read.stix_create_counts and rpw_read.rpw_get_data
    both parse metadata (level, instrument, spectrogram-vs-imaging) out of
    os.path.basename(pathfile), e.g. "solo_L1_stix-sci-xray-spec_...fits" or
    "solo_L2_rpw-hfr-surv_...cdf" - a randomized tempfile.mkstemp() name
    would break that parsing, so each upload gets its own temp directory
    instead and keeps its real basename. The directory is removed on exit
    (success or exception) so a long-running server doesn't leak one temp
    dir per Preview/Load click."""
    tmp_dir = tempfile.mkdtemp()
    path = os.path.join(tmp_dir, filename or "upload.dat")
    with open(path, "wb") as f:
        f.write(data)
    try:
        yield path
    finally:
        shutil.rmtree(os.path.dirname(path), ignore_errors=True)


# Status badges ---------------------------------------------------------------------


def status_badge_content(key, info):
    """(label, dbc.Badge color, hover-tooltip text) for one instrument, given
    its instrument-status-store entry. The badge itself shows only the
    instrument name + red/green; load details (time range, STIX file type, EPD params) are
    surfaced as a hover tooltip instead of inline text."""
    label = INSTRUMENT_LABELS[key]
    if not info or not info.get("loaded"):
        return label, "danger", "No data loaded"
    if key == "epd":
        # every loaded sensor; EPT/HET with their viewing (STEP has one telescope)
        sensors = info.get("sensors") or {info.get("sensor") or "ept": {"viewing": info.get("viewing", "sun")}}
        names = ", ".join(s.upper() + ("" if s == "step" else f" ({v.get('viewing', 'sun')})") for s, v in sensors.items())
        tooltip = f"Loaded | {info.get('date')} | {names} | {info.get('particle')} | {info.get('resample')}"
    else:
        file_type = f"{info['file_type']} | " if info.get("file_type") else ""  # STIX only: PIXL / SPEC
        tooltip = f"Loaded | {file_type}{info.get('min_time')} to {info.get('max_time')}"
    return label, "success", tooltip


# Generic editable-list modal -------------------------------------------------------


def make_list_editor_modal(id_prefix, title, columns):
    """Editable-list modal reused for STIX energy ranges ([int,int] pairs),
    RPW frequencies ([float]) and EPD channels ([int]).

    columns: list of {"name": str, "id": str, "type": "numeric"}.
    The caller is responsible for: (1) opening the modal (is_open=True) in
    response to its own "Select..." button, (2) populating the table's
    initial `data` from the relevant plot-prefs list when opened, and
    (3) validating + writing the table's `data` back into plot-prefs-store
    when the modal closes (ranges/values differ per list, so that logic
    isn't generic).
    """
    return dbc.Modal(
        [
            dbc.ModalHeader(dbc.ModalTitle(title)),
            dbc.ModalBody(
                [
                    dash_table.DataTable(
                        id=f"{id_prefix}-table",
                        columns=[
                            {**c, "deletable": False, "renamable": False}
                            for c in columns
                        ],
                        data=[],
                        editable=True,
                        row_deletable=True,
                        style_cell={"textAlign": "center"},
                        style_table={"marginBottom": "0.5rem"},
                    ),
                    dbc.Button(
                        "Add row",
                        id=f"{id_prefix}-add-row-btn",
                        size="sm",
                        color="secondary",
                        outline=True,
                    ),
                    html.Div(id=f"{id_prefix}-error", className="text-danger small mt-2"),
                ]
            ),
            dbc.ModalFooter(dbc.Button("Done", id=f"{id_prefix}-done-btn", color="primary")),
        ],
        id=f"{id_prefix}-modal",
        is_open=False,
        size="md",
    )


def register_list_editor_add_row_callback(id_prefix, empty_row):
    """Wires the generic "Add row" button. Persisting validated rows back to
    plot-prefs-store is done separately by each caller (see plot_prefs.py)."""

    @callback(
        Output(f"{id_prefix}-table", "data", allow_duplicate=True),
        Input(f"{id_prefix}-add-row-btn", "n_clicks"),
        State(f"{id_prefix}-table", "data"),
        prevent_initial_call=True,
    )
    def _add_row(n_clicks, rows):
        if not n_clicks:
            raise PreventUpdate
        rows = rows or []
        return rows + [dict(empty_row)]


# Panel-order rows (Combined Plot + Auto Plot) --------------------------------------


def order_rows(display, labels, id_type):
    """One row per instrument code in `display`, with up/down buttons
    (pattern-matching ids {"type": id_type, "code", "dir"}) to move it in the
    panel stack. Top of this list = top panel of the figure."""
    rows = []
    for i, code in enumerate(display):
        rows.append(
            dbc.Row(
                [
                    dbc.Col(labels[code], width=6),
                    dbc.Col(
                        dbc.ButtonGroup(
                            [
                                dbc.Button("^", id={"type": id_type, "code": code, "dir": "up"}, size="sm", outline=True, color="secondary", disabled=i == 0),
                                dbc.Button("v", id={"type": id_type, "code": code, "dir": "down"}, size="sm", outline=True, color="secondary", disabled=i == len(display) - 1),
                            ]
                        ),
                        width=6,
                    ),
                ],
                className="mb-1 align-items-center",
            )
        )
    return rows


# Data sources (download-icon button + pop-up) -----------------------------------
#
# Each load path stores session_store[f"sources_{code}"] = [{"label", "url"}]
# (code in stix/hfr/tnr/epd); url is None for uploaded files with no known origin.

SOURCE_LABELS = {"stix": "STIX", "hfr": "RPW-HFR", "tnr": "RPW-TNR", "epd": "EPD"}
SOURCE_STATUS_KEYS = {"stix": "stix", "hfr": "rpw_hfr", "tnr": "rpw_tnr", "epd": "epd"}
STIX_DOWNLOAD_URL = "https://datacenter.stix.i4ds.net/download/fits/"
SOAR_DOWNLOAD_URL = "https://soar.esac.esa.int/soar-sl-tap/data?retrieval_type=LAST_PRODUCT&product_type=SCIENCE&data_item_id="


def _span(t0, t1):
    return f"{t0:%Y-%m-%d %H:%M} - {t1:%H:%M}" if t0.date() == t1.date() else f"{t0:%Y-%m-%d %H:%M} - {t1:%Y-%m-%d %H:%M}"


def stix_source(filename, file_id=None):
    m = re.search(r"solo_(L\w+?)_stix-sci-xray-([a-z]+)\w*?_(\d{8}T\d{6})-(\d{8}T\d{6})", filename or "")
    url = f"{STIX_DOWNLOAD_URL}{file_id}" if file_id is not None else None
    if not m:
        return {"label": f"STIX - {filename}", "url": url}
    level, kind, t0, t1 = m.groups()
    t0, t1 = (datetime.strptime(t, "%Y%m%dT%H%M%S") for t in (t0, t1))
    kind = "spectrogram" if kind.startswith("spec") else "pixel data"
    return {"label": f"STIX {level} {kind}, {_span(t0, t1)}", "url": url}


def stix_file_type(sources):
    """"PIXL" / "SPEC" for the status badge's tooltip, from stix_source() entries; None if unknown."""
    label = sources[0]["label"] if sources else ""
    return "PIXL" if "pixel data" in label else "SPEC" if "spectrogram" in label else None


def rpw_source(filename):
    m = re.search(r"solo_l3_rpw-(hfr|tnr)-surv-flux_(\d{8})_v\d+\.cdf", filename or "")
    if not m:
        return {"label": f"RPW - {filename}", "url": None}
    data_type, day = m.group(1), datetime.strptime(m.group(2), "%Y%m%d")
    return {
        "label": f"RPW-{data_type.upper()} L3, {day:%Y-%m-%d}",
        "url": f"{SOAR_DOWNLOAD_URL}solo_L3_rpw-{RPW_CDAWEB_L3_TYPES[data_type]}_{day:%Y%m%d}",
    }


EPD_CDAWEB_L2_URL = "https://cdaweb.gsfc.nasa.gov/pub/data/solar-orbiter/epd/science/l2"


def _epd_days(first_day, last_day):
    return pd.date_range(pd.Timestamp(first_day).normalize(), pd.Timestamp(last_day).normalize(), freq="D")


def _epd_product(sensor, viewing, day):
    """SOAR product name, e.g. "het-sun-rates"; STEP switched to "main" after 2021-10-22."""
    if sensor == "step":
        return "step-main" if day > pd.Timestamp("2021-10-22") else "step-rates"
    return f"{sensor}-{viewing}-rates"


def epd_sources(first_day, last_day, viewing="sun", sensor="ept"):
    return [
        {
            "label": f"EPD-{sensor.upper()} L2{'' if sensor == 'step' else f' ({viewing})'}, {d:%Y-%m-%d}",
            "url": f"{SOAR_DOWNLOAD_URL}solo_L2_epd-{_epd_product(sensor, viewing, d)}_{d:%Y%m%d}",
        }
        for d in _epd_days(first_day, last_day)
    ]


def _epd_cdaweb_fill_cache(sensor, viewing, days, cache_dir):
    """Fallback when SOAR is unreachable: CDAWeb mirrors the same EPD L2 CDFs
    (lower-case names); save them under SOAR's names so epd_load finds them."""
    import urllib.request

    folder = os.path.join(cache_dir, "l2", "epd", sensor)
    os.makedirs(folder, exist_ok=True)
    for day in days:
        prod = _epd_product(sensor, viewing, day)
        if glob.glob(os.path.join(folder, f"solo_L2_epd-{prod}_{day:%Y%m%d}_V*.cdf")):
            continue
        url = f"{EPD_CDAWEB_L2_URL}/{sensor}/{prod.split('-', 1)[1]}/{day:%Y}/"
        with urllib.request.urlopen(url, timeout=60) as resp:
            names = sorted(set(re.findall(rf"solo_l2_epd-{prod}_{day:%Y%m%d}_v\d+\.cdf", resp.read().decode())))
        if not names:
            continue
        dest = os.path.join(folder, re.sub(r"_v(\d+)\.cdf$", r"_V\1.cdf", names[-1].replace("solo_l2", "solo_L2")))
        with urllib.request.urlopen(url + names[-1], timeout=600) as resp, open(dest + ".part", "wb") as f:
            shutil.copyfileobj(resp, f)
        os.replace(dest + ".part", dest)


STEP_CACHE_SECONDS = 7 * 86400  # a hit doesn't ask SOAR for a newer file version; this bounds how long


def _step_cache_key(first_day, last_day, cache_dir):
    """Identifies the STEP files behind these days (name + size) and the code
    that reads them. None if a day has no file: it may be published later, so
    that result must not be kept."""
    import solo_epd_loader

    files = []
    for day in _epd_days(first_day, last_day):
        name = f"solo_L2_epd-{_epd_product('step', None, day)}_{day:%Y%m%d}_V*.cdf"
        hits = sorted(glob.glob(os.path.join(cache_dir, "l2", "epd", "step", name)))
        if not hits:
            return None
        files.append((os.path.basename(hits[-1]), os.path.getsize(hits[-1])))
    # the leading number: raise it when _read_epd's STEP output changes
    return (1, getattr(solo_epd_loader, "__version__", ""), pd.__version__, *files)


def load_epd(sensor, viewing, first_day, last_day, cache_dir):
    """_read_epd, keeping STEP's result on disk: reading one STEP day takes ~8 s
    (EPT/HET: under 1 s), nearly all of it cdflib unpacking the file twice."""
    if sensor != "step":
        return _read_epd(sensor, viewing, first_day, last_day, cache_dir)
    # diskcache drops the least recently stored results above its default 1 GB
    with diskcache.Cache(os.path.join(cache_dir, "step_processed")) as cache:
        key = _step_cache_key(first_day, last_day, cache_dir)
        out = cache.get(key) if key else None
        if out is None:
            out = _read_epd(sensor, viewing, first_day, last_day, cache_dir)
            key = _step_cache_key(first_day, last_day, cache_dir)  # the files are there now
            if key:
                cache.set(key, out, expire=STEP_CACHE_SECONDS)
    return out


def _read_epd(sensor, viewing, first_day, last_day, cache_dir):
    """solo_epd_loader for any supported sensor -> (df_ions, df_electrons, energies),
    always in EPT's shape: ("Ion_Flux", "Ion_Flux_<i>") / ("Electron_Flux", ...)
    columns and Ion_/Electron_Bins_* energies. HET's protons ("H_*") and STEP's
    Magnet (ions) / calc_electrons (electrons) averages are renamed onto those,
    so every plotting/background function stays sensor-agnostic."""
    from solo_epd_loader import calc_electrons, epd_load

    days = _epd_days(first_day, last_day)
    kw = dict(sensor=sensor, level="l2", startdate=int(f"{days[0]:%Y%m%d}"), enddate=int(f"{days[-1]:%Y%m%d}"), path=cache_dir)
    if sensor == "step":
        kw["only_averages"] = True
    else:
        kw["viewing"] = viewing
    with download_slots:  # epd_load downloads and reads in one call
        try:
            out = epd_load(autodownload=True, **kw)
        except OSError:  # SOAR unreachable (URLError / connection reset are OSErrors)
            _epd_cdaweb_fill_cache(sensor, viewing, days, cache_dir)
            out = epd_load(autodownload=False, **kw)

    where = f"{days[0]:%Y-%m-%d}" + (f" to {days[-1]:%Y-%m-%d}" if len(days) > 1 else "")
    if sensor == "step":
        df, meta = out
        if len(df) == 0:
            raise FileNotFoundError(f"No EPD-STEP data for {where}.")
        df = calc_electrons(df, meta, only_averages=True)

        def block(src, dst, n):
            cols = df[[f"{src}_Flux_{i}" for i in range(n)]]
            return pd.concat({f"{dst}_Flux": cols.set_axis([f"{dst}_Flux_{i}" for i in range(n)], axis=1)}, axis=1)

        energies = {f"Ion_{k}": meta[k] for k in ("Bins_Text", "Bins_Low_Energy", "Bins_Width")}
        if "Electron_Bins_Text" in meta:
            energies.update({k: meta[k] for k in ("Electron_Bins_Text", "Electron_Bins_Low_Energy", "Electron_Bins_Width")})
        else:  # step-rates (before 2021-10-22): Electron_Avg_Bins_*, text in keV -> MeV like every other sensor
            low, width = np.ravel(meta["Electron_Avg_Bins_Low_Energy"]), np.ravel(meta["Electron_Avg_Bins_Width"])
            energies.update({
                "Electron_Bins_Low_Energy": low, "Electron_Bins_Width": width,
                "Electron_Bins_Text": [f"{lo:.4f} - {lo + w:.4f} MeV" for lo, w in zip(low, width)],
            })
        return (
            block("Magnet_Avg", "Ion", len(meta["Bins_Low_Energy"])),
            block("Electron_Avg", "Electron", len(energies["Electron_Bins_Low_Energy"])),
            energies,
        )
    df_p, df_e, energies = out
    # epd_load returns ([], [], []) instead of raising when no file exists
    if isinstance(df_p, list) or isinstance(df_e, list):
        raise FileNotFoundError(f"No EPD-{sensor.upper()} data for {where} (viewing='{viewing}').")
    if sensor == "het":
        df_p = df_p.rename(columns=lambda c: re.sub(r"^H_", "Ion_", c))
        energies = {re.sub(r"^H_", "Ion_", k): v for k, v in energies.items()}
    return df_p, df_e, energies


def step_electron_note(df_electrons, suggest_ept=True):
    """STEP has no electron channels of its own: calc_electrons derives them
    (Integral - Magnet) and masks every ion-contaminated sample, so outside
    strong electron events most of the series is NaN. Say so instead of
    showing a near-empty plot with no explanation."""
    finite = float(np.isfinite(df_electrons["Electron_Flux"].to_numpy()).mean())
    return (
        f"EPD-STEP electrons are derived (Integral - Magnet) and masked where ion-contaminated: "
        f"only {finite:.1%} of samples are valid here." + (" Use EPT for 30-470 keV electrons." if suggest_ept else "")
    )


def title_with_sources(title, prefix):
    """Page title + small download-icon button opening the data-sources pop-up.
    Pair with register_sources_modal(prefix)."""
    return html.Div(
        [
            html.H3(title, className="mb-0"),
            dbc.Button(
                html.I(className="bi bi-download"), id=f"{prefix}-src-btn", size="sm",
                color="secondary", outline=True, title="Download the data used",
            ),
            dbc.Modal(
                [dbc.ModalHeader(dbc.ModalTitle("Data sources")), dbc.ModalBody(id=f"{prefix}-src-body")],
                id=f"{prefix}-src-modal", is_open=False,
            ),
        ],
        className="d-flex align-items-center gap-2 mt-3",
    )


def epd_plot_data(sid, epd_prefs):
    """Loaded EPD sensors picked in Plot Preferences, for the plot pages:
    (epd_meta, {sensor: (final df, energies)}, {sensor: light-curve channels}).
    No pick = every loaded sensor. Pre-multi-sensor prefs keep a plain channel
    list, which applies to the first sensor."""
    from sololab.dash_app import plotting
    from sololab.dash_app.constants import epd_key
    from sololab.dash_app.session_store import session_store

    meta = session_store.get(sid, "epd_meta") or {}
    if not meta:
        return meta, {}, {}
    particle = meta.get("particle", "Electron")
    loaded = list(meta.get("sensors") or [meta.get("sensor", "ept")])
    picked = [s for s in loaded if s in (epd_prefs.get("sensors") or loaded)] or loaded
    final = "electrons_final" if particle == "Electron" else "protons_final"
    data = {s: (session_store.get(sid, epd_key(s, final)), session_store.get(sid, epd_key(s, "energies"))) for s in picked}
    chosen = epd_prefs.get("selected_channels") or {}
    if isinstance(chosen, list):
        chosen = {loaded[0]: chosen}
    channels = {}
    for s, (_, energies) in data.items():
        n = len(energies[f"{particle}_Bins_Low_Energy"])
        channels[s] = [c for c in chosen.get(s) or [] if c < n] or plotting.epd_default_channels(energies, particle)
    return meta, data, channels


def sources_list(sid, status):
    from sololab.dash_app.session_store import session_store

    items = []
    for code, label in SOURCE_LABELS.items():
        if not (status or {}).get(SOURCE_STATUS_KEYS[code], {}).get("loaded"):
            continue
        srcs = session_store.get(sid, f"sources_{code}") or []
        if not srcs:
            items.append(html.Li(f"{label}: source not recorded (loaded before this feature)", className="text-muted"))
        for src in srcs:
            items.append(html.Li(html.A(src["label"], href=src["url"], target="_blank") if src.get("url") else src["label"]))
    if not items:
        return html.Div("No data loaded yet.", className="text-muted")
    return [html.Div("Files behind the currently loaded data:", className="small text-muted mb-2"), html.Ul(items, className="mb-0")]


def register_sources_modal(prefix):
    @callback(
        Output(f"{prefix}-src-modal", "is_open"),
        Output(f"{prefix}-src-body", "children"),
        Input(f"{prefix}-src-btn", "n_clicks"),
        State("session-id", "data"),
        State("instrument-status-store", "data"),
        prevent_initial_call=True,
    )
    def _open_sources(n_clicks, sid, status):
        if not n_clicks:
            raise PreventUpdate
        return True, sources_list(sid, status)
