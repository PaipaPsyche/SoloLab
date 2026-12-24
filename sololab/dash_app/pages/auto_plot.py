"""Auto Plot - pick a start date/time + window length and the instruments,
and this page fetches whatever is needed to cover the WHOLE window
(reusing already-loaded data when it covers the window, otherwise
downloading every file/day that overlaps it and joining them), stores the
result as the loaded data for each instrument, and renders a stacked
quicklook via plotting.quicklook_plot_plotly.

Downloads land in shared server-side caches (public science data, same
reasoning as EPD_CACHE_DIR) so re-running a nearby window doesn't
re-download.
"""
import glob
import logging
import os
import re
import warnings
from datetime import date, datetime, timedelta

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
from dash import ALL, Input, Output, State, callback, dcc, html
from dash.exceptions import PreventUpdate

from sololab import rpw_read, stix_read
from sololab.dash_app import plotting
from sololab.dash_app.constants import (
    EPD_CACHE_DIR, EPD_OVERLAP_OPTIONS, EPD_PARTICLE_OPTIONS, EPD_PLOT_TYPE_OPTIONS, EPD_RESAMPLE_OPTIONS, EPD_SENSOR_HELP, EPD_SENSOR_OPTIONS, EPD_VIEWING_OPTIONS, epd_key, rpw_key,
)
from sololab.dash_app.session_store import session_store
from sololab.dash_app.utils import download_slots, epd_sources, format_dt_input, load_epd, order_rows, register_sources_modal, rpw_source, run_parallel, stix_source, step_electron_note, title_with_sources

logger = logging.getLogger(__name__)

dash.register_page(__name__, path="/auto-plot", name="Auto Plot")

# ponytail: unbounded public-data caches, like EPD_CACHE_DIR; add an LRU sweep if disk becomes an issue
_CACHE_ROOT = os.environ.get("SOLOLAB_AUTOPLOT_CACHE_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), ".autoplot_cache"))
STIX_CACHE_DIR = os.path.join(_CACHE_ROOT, "stix")
RPW_CACHE_DIR = os.path.join(_CACHE_ROOT, "rpw")

LABELS = {"stix": "STIX", "hfr": "RPW-HFR", "tnr": "RPW-TNR", "epd": "EPD"}
DEFAULT_ORDER = ["epd", "tnr", "hfr", "stix"]  # top to bottom
STIX_RANGES = {"6-10": [6, 10], "12-25": [12, 25], "32-50": [32, 50], "55-80": [55, 80]}
STIX_RANGES_DEFAULT = ["6-10", "12-25"]
TNR_MIN_KHZ = 50
EPD_RESAMPLE_DEFAULT = "5min"  # 1min is spiky for quiet-day EPT counts
MAX_WINDOW_MIN = 7 * 24 * 60
AUTO_BKG_WINDOW = "5min"  # default / EPD minimum
STIX_BKG_WINDOW = "1min"  # STIX is fast (0.5-20 s bins): short quiet gaps are enough
RPW_BKG_WINDOW = "15min"  # wider: RPW bursts/drifts outlast 5 min, which biased the bkg high
RPW_BKG_BAND_KHZ = (300, 3000)  # the RPW bkg window is the quietest one in this band (HFR + TNR)
STIX_PIXEL_MAX_WINDOW = timedelta(hours=2)  # up to this long, prefer pixel files over spectrograms
EPD_BKG_MIN_POINTS = 5  # EPD window = max(5 min, 5 resampled points)


def layout(**kwargs):
    return dbc.Container(
        [
            title_with_sources("Auto Plot", "ap"),
            html.P(
                "Pick a start date/time, a window length and the instruments, then press AUTO PLOT: "
                "the data covering the whole window is downloaded (joining files or days when needed) "
                "and plotted as one stacked figure. Advanced settings hold the panel order, "
                "per-instrument options and automatic background subtraction.",
                className="text-muted",
            ),
            dbc.Alert(id="ap-alert", is_open=False, dismissable=True, className="mt-2"),
            dbc.Row(
                [
                    dbc.Col(dbc.Card(dbc.CardBody(_controls())), xl=3, md=4),
                    dbc.Col(dcc.Loading(dcc.Graph(id="ap-graph"), type="circle"), xl=9, md=8),
                ]
            ),
            dcc.Store(id="ap-order", storage_type="session", data=DEFAULT_ORDER),
            dbc.Modal(
                [dbc.ModalHeader(dbc.ModalTitle(id="ap-bkg-title")), dbc.ModalBody(dcc.Graph(id="ap-bkg-graph"))],
                id="ap-bkg-modal", is_open=False, size="lg",
            ),
        ],
        className="pb-5",
    )


def _controls():
    keep = dict(persistence=True, persistence_type="session")
    return [
        html.Label("Start date (UTC)"),
        dcc.DatePickerSingle(
            id="ap-date", date=(date.today() - timedelta(days=7)).isoformat(),
            display_format="YYYY-MM-DD", className="d-block mb-2", **keep,
        ),
        html.Label("Start time [HH:MM:SS]"),
        dbc.Input(id="ap-time", type="time", step=1, value="00:00:00", className="mb-2", **keep),
        html.Label("Window [minutes]"),
        dbc.Input(id="ap-window", type="number", min=1, max=MAX_WINDOW_MIN, step=1, value=60, className="mb-2", **keep),
        html.Label("Instruments"),
        dbc.Checklist(
            id="ap-instruments",
            options=[{"label": LABELS[c], "value": c} for c in ["stix", "hfr", "tnr", "epd"]],
            value=["stix", "hfr", "tnr", "epd"],
            inline=True, className="mb-3", **keep,
        ),
        dbc.Button("AUTO PLOT", id="ap-plot-btn", className="w-100 btn-autoplot"),
        html.Div(id="ap-notes", className="small text-muted mt-2"),
        html.Hr(),
        dbc.Button("Advanced settings ▾", id="ap-adv-toggle", color="link", className="p-0"),
        dbc.Collapse(
            [
                dbc.Checkbox(id="ap-auto-bkg", label="Auto-bkg", value=False, className="mt-2", **keep),
                html.Div(
                    "The background of each channel is its median in one quiet time window. "
                    "RPW: one 15 min window shared by HFR and TNR, the quietest in 0.3-3 MHz. "
                    "STIX (1 min) and EPD (5 min or 5 resampled points, per sensor): the window where "
                    "all channels together are closest to their lowest level.",
                    className="small text-muted",
                ),
                html.Div(
                    [
                        dbc.Button("Auto-bkg plots ▾", id="ap-bkg-toggle", color="link", className="p-0 mt-2"),
                        dbc.Collapse(html.Div(id="ap-bkg-buttons", className="d-grid gap-1 mt-1"), id="ap-bkg-panel", is_open=False),
                    ],
                    id="ap-bkg-section",
                    style={"display": "none"},
                ),
                html.H6("Panel order (top to bottom)", className="mt-3"),
                html.Div(id="ap-order-rows"),
                html.H6("STIX", className="mt-3"),
                html.Div("Energy ranges [keV] (nearest bin edges are used)", className="small text-muted"),
                html.Div("Windows up to 2 h use pixel files when they cover the whole window, otherwise spectrogram files.", className="small text-muted"),
                dbc.Checklist(id="ap-stix-ranges", options=list(STIX_RANGES), value=STIX_RANGES_DEFAULT, inline=True, **keep),
                html.Label("Smoothing points", className="mt-1"),
                dbc.Input(id="ap-stix-smooth", type="number", min=1, max=200, step=1, value=1, size="sm", **keep),
                html.H6("RPW", className="mt-3"),
                dbc.Checkbox(id="ap-tnr-extend", label=f"Extend TNR below {TNR_MIN_KHZ} kHz", value=True, **keep),
                dbc.Checkbox(id="ap-rpw-invert", label="Reverse spectrogram frequency axis", value=True, **keep),
                html.H6("EPD", className="mt-3"),
                html.Label("Sensors"),
                dbc.Checklist(id="ap-epd-sensors", options=EPD_SENSOR_OPTIONS, value=["step", "ept", "het"], inline=True, **keep),
                dbc.Row(
                    [
                        dbc.Col(
                            [html.Label(f"{s.upper()} viewing"), dbc.Select(id=f"ap-epd-viewing-{s}", options=EPD_VIEWING_OPTIONS, value="sun", size="sm", **keep)],
                            id=f"ap-epd-viewing-{s}-col",
                        )
                        for s in ("ept", "het")  # STEP has a single telescope
                    ],
                    className="g-2",
                ),
                dbc.Row(
                    [
                        dbc.Col([html.Label("Particle"), dbc.Select(id="ap-epd-particle", options=EPD_PARTICLE_OPTIONS, value="Electron", size="sm", **keep)]),
                        dbc.Col([html.Label("Resample"), dbc.Select(id="ap-epd-resample", options=EPD_RESAMPLE_OPTIONS, value=EPD_RESAMPLE_DEFAULT, size="sm", **keep)]),
                    ],
                    className="g-2",
                ),
                html.Label("Plot type", className="mt-1"),
                dbc.Select(id="ap-epd-plot-type", options=EPD_PLOT_TYPE_OPTIONS, value="spectrogram", size="sm", **keep),
                html.Div(
                    dbc.Checkbox(id="ap-epd-inverse-speed", label="Inverse speed (c/v on the y axis)", value=True, **keep),
                    id="ap-epd-inverse-speed-row",
                    style={"display": "none"},
                    className="mt-1",
                ),
                html.Div(
                    [
                        html.Label("Overlapping energy ranges", className="mt-1"),
                        dbc.Select(id="ap-epd-overlap", options=EPD_OVERLAP_OPTIONS, value="step", size="sm", **keep),
                    ],
                    id="ap-epd-overlap-row",
                    style={"display": "none"},
                ),
                html.Div(
                    "Time profiles: 3 channels evenly spaced in the lower-energy half of the bins, 2 in the upper half, "
                    "one panel per sensor. Spectrogram: every channel, all sensors in one panel. "
                    f"{EPD_SENSOR_HELP}",
                    className="small text-muted mt-1",
                ),
            ],
            id="ap-adv",
            is_open=False,
        ),
    ]


register_sources_modal("ap")


@callback(Output("ap-adv", "is_open"), Input("ap-adv-toggle", "n_clicks"), State("ap-adv", "is_open"), prevent_initial_call=True)
def toggle_advanced(_n, is_open):
    return not is_open


@callback(Output("ap-order-rows", "children"), Input("ap-order", "data"), Input("ap-instruments", "value"))
def render_order(order, selected):
    return order_rows([c for c in order or DEFAULT_ORDER if c in (selected or [])], LABELS, "ap-order-move")


def move_in_order(order, selected, code, direction):
    """Swap `code` with its visible (selected) neighbour, keeping unselected
    instruments where they were in the full order."""
    visible = [c for c in order if c in selected]
    i = visible.index(code)
    j = i - 1 if direction == "up" else i + 1
    if not 0 <= j < len(visible):
        return order
    visible[i], visible[j] = visible[j], visible[i]
    it = iter(visible)
    return [next(it) if c in selected else c for c in order]


@callback(
    Output("ap-order", "data"),
    Input({"type": "ap-order-move", "code": ALL, "dir": ALL}, "n_clicks"),
    State("ap-order", "data"),
    State("ap-instruments", "value"),
    prevent_initial_call=True,
)
def move_panel(n_clicks_list, order, selected):
    trig = dash.callback_context.triggered_id
    if not any(n_clicks_list) or not trig:
        raise PreventUpdate
    return move_in_order(order or DEFAULT_ORDER, selected or [], trig["code"], trig["dir"])


# --- data fetching --------------------------------------------------------------------


def _ts(x):
    return pd.Timestamp(x).to_pydatetime()


def _covers(times, start, end, tol=timedelta(minutes=2)):
    times = pd.to_datetime(np.asarray(times))
    return len(times) > 0 and times.min() <= start + tol and times.max() >= end - tol


def latest_versions(results):
    """The Data Center lists every processing version (_V02_, _V04_...) and
    repeated requests of the same observation - keep one file per time
    range, the highest version."""
    best = {}
    for r in results:
        key = tuple(r.get("observation_time_range") or [r.get("file_id")])
        m = re.search(r"_V(\d+)", r.get("url", ""))
        ver = int(m.group(1)) if m else 0
        if key not in best or ver > best[key][0]:
            best[key] = (ver, r)
    return [r for _, r in best.values()]


def _full_detector(r):
    """False for pixel requests read out from only some detectors (e.g. the
    background detector alone), whose count rate is not the full-Sun one."""
    return bin(int(r.get("detector_mask") or "0", 16)).count("1") >= 30


def pick_pixel_files(results, start, end, kev, tol=timedelta(seconds=30)):
    """Fewest pixel files that together cover [start, end] without gaps
    (> tol), or [] if they can't. Only files with the full detector set and
    an energy range containing kev = (low, high) count. When several files
    reach the end of the window, the one with the finest time bins wins."""
    files = []
    for r in results:
        e_low, e_high = (float(x) for x in r["energy_range_keV"])
        if _full_detector(r) and e_low <= kev[0] and e_high >= kev[1]:
            files.append((*(datetime.fromisoformat(x) for x in r["observation_time_range"]), float(r["time_bin"] or 0), r))
    picked, cursor = [], start
    while True:
        here = [f for f in files if f[0] <= cursor + tol and f[1] > cursor]
        if not here:
            return []
        done = [f for f in here if f[1] >= end - tol]
        best = min(done, key=lambda f: f[2]) if done else max(here, key=lambda f: f[1])
        picked.append(best[3])
        if done:
            return picked
        cursor = best[1]


def align_energy_bins(counts):
    """Cut every counts dict down to the energy bins common to all, so that
    stix_combine_counts (which joins by channel position) can't put one
    file's 5-6 keV under another's 4-5 keV. Unchanged if nothing is common."""
    def edges(c):
        return [(float(e["e_low"]), float(np.nan_to_num(float(e["e_high"]), nan=np.inf))) for e in c["energy_bins"]]

    all_edges = [edges(c) for c in counts]
    common = set.intersection(*(set(e) for e in all_edges))
    if not common or all(e == all_edges[0] for e in all_edges):
        return counts
    out = []
    for c, e in zip(counts, all_edges):
        i = [k for k, x in enumerate(e) if x in common]
        out.append({**c, "energy_bins": c["energy_bins"][i], "mean_energy": np.asarray(c["mean_energy"])[i], "counts_per_sec": np.asarray(c["counts_per_sec"])[:, i]})
    return out


def _stix_join(files):
    """Download + read these Data Center files -> (joined counts, sources)."""
    def download(r):
        with download_slots:
            return stix_read.stix_download_file(r["file_id"], STIX_CACHE_DIR)

    counts, sources = [], []
    for r, path in zip(files, run_parallel(download, files)):
        if isinstance(path, Exception):
            raise path
        counts.append(stix_read.stix_create_counts(path))
        sources.append(stix_source(os.path.basename(path), r["file_id"]))
    joined = counts[0] if len(counts) == 1 else stix_read.stix_combine_counts(align_energy_bins(counts), force=True)
    joined["time"] = np.asarray(joined["time"])
    return joined, sources


def _stix_query(start, end, product):
    fmt = "%Y-%m-%dT%H:%M:%S"
    return latest_versions(stix_read.stix_query_science_files(start.strftime(fmt), end.strftime(fmt), product))


def _stix_pixel_fetch(start, end, kev):
    """(counts, sources) from pixel files if they fill the whole window, else
    None - never an error, spectrogram files are the fallback."""
    if end - start > STIX_PIXEL_MAX_WINDOW:
        return None
    try:
        files = pick_pixel_files(_stix_query(start, end, "xray-cpd"), start, end, kev)
        if not files:
            return None
        counts, sources = _stix_join(files)
    except Exception:  # noqa: BLE001
        logger.exception("STIX pixel files failed, using spectrogram files")
        return None
    # the listed time ranges can be wrong: check the data itself
    t = np.sort(counts["time"][_in_window(counts["time"], start, end)])
    if not _covers(t, start, end) or (len(t) > 1 and np.diff(t).max() > timedelta(minutes=2)):
        return None
    return counts, sources


def _stix_spec_fetch(start, end):
    """(counts, sources, product) from spectrogram files; pixel files covering
    part of the window if there are none."""
    files, product = _stix_query(start, end, "xray-spec"), "spec"
    if not files:
        files, product = [r for r in _stix_query(start, end, "xray-cpd") if _full_detector(r)], "pixel"
    if not files:
        raise FileNotFoundError("no STIX files on the Data Center for this window")
    return (*_stix_join(files), product)


def _rpw_day_path(day, data_type):
    folder = os.path.join(RPW_CACHE_DIR, data_type)
    hits = glob.glob(os.path.join(folder, f"*{data_type}*{day:%Y%m%d}*.cdf"))
    if hits:
        return hits[0]
    with download_slots:
        return rpw_read.rpw_download_file(day, data_type, folder)


def join_psds(psds):
    """Concatenate daily PSDs along time, on the frequencies common to all."""
    if len(psds) == 1:
        return psds[0]
    common = sorted(set.intersection(*(set(np.asarray(p["frequency"]).tolist()) for p in psds)))
    blocks = []
    for p in psds:
        f = np.asarray(p["frequency"]).tolist()
        blocks.append(np.asarray(p["v"])[[f.index(x) for x in common], :])
    t = np.concatenate([np.asarray(p["time"], dtype="datetime64[us]") for p in psds])
    v = np.concatenate(blocks, axis=1)
    t, idx = np.unique(t, return_index=True)  # sorted + drops overlap duplicates
    return {**psds[0], "time": t, "frequency": np.array(common), "v": v[:, idx], "bkg": None, "bkg_std": None}


def _rpw_fetch(start, end, data_type):
    last = (end - timedelta(microseconds=1)).date()
    days = [start.date() + timedelta(days=k) for k in range((last - start.date()).days + 1)]
    psds, missing, sources = [], [], []
    for day, path in zip(days, run_parallel(lambda day: _rpw_day_path(day, data_type), days)):
        if isinstance(path, FileNotFoundError):
            missing.append(f"{day}")
            continue
        if isinstance(path, Exception):
            raise path
        psds.append(rpw_read.rpw_create_PSD(rpw_read.rpw_get_data(path), which_freqs="non_zero"))
        sources.append(rpw_source(os.path.basename(path)))
    if not psds:
        raise FileNotFoundError(f"no RPW-{data_type.upper()} L3 files on SOAR or CDAWeb for {', '.join(missing)}")
    return join_psds(psds), sources


def epd_channels(n):
    """3 channels evenly spaced in the lower half of n bins, 2 in the upper half."""
    h = n // 2
    # sorted set: HET has only 4 electron bins, where the picks would repeat
    return sorted({int(h * (j + 0.5) / 3) for j in range(3)} | {h + int((n - h) * (j + 0.5) / 2) for j in range(2)})


@callback(
    Output("ap-epd-inverse-speed-row", "style"),
    Output("ap-epd-viewing-ept-col", "style"),
    Output("ap-epd-viewing-het-col", "style"),
    Output("ap-epd-overlap-row", "style"),
    Input("ap-epd-plot-type", "value"),
    Input("ap-epd-sensors", "value"),
)
def toggle_epd_controls(plot_type, sensors):
    sensors = sensors or []
    show = {"display": "block"}
    hide = {"display": "none"}
    spec = plot_type == "spectrogram"
    return (
        show if spec else hide, show if "ept" in sensors else hide, show if "het" in sensors else hide,
        show if spec and len(sensors) > 1 else hide,
    )


def _get_or_fetch(code, sid, status, start, end, stix_kev=(6, 25)):
    """Returns (data, status_entry_or_None). Reuses loaded session data when it
    already covers [start, end]; otherwise downloads and stores the result as
    the instrument's loaded data (status entry returned so the caller can
    update instrument-status-store). stix_kev: (low, high) the STIX data must
    reach for pixel files to be used."""
    if code == "stix":
        cur = session_store.get(sid, "stix_counts_final") if status.get("stix", {}).get("loaded") else None
        # which files this page fetched; None = loaded by the user in Import STIX, always kept
        product = (session_store.get(sid, "stix_meta") or {}).get("auto_product")
        reusable = cur is not None and _covers(cur["time"], start, end)
        if reusable and product == "pixel":  # a pixel file may stop below a newly ticked energy range
            reusable = np.nan_to_num(float(cur["energy_bins"]["e_high"][-1]), nan=np.inf) >= stix_kev[1]
        if reusable and product != "spec":
            return cur, None
        pixel = _stix_pixel_fetch(start, end, stix_kev)
        if pixel:
            (counts, sources), product = pixel, "pixel"
        elif reusable:
            return cur, None
        else:
            counts, sources, product = _stix_spec_fetch(start, end)
        session_store.set(sid, "stix_counts_final", counts)
        session_store.set(sid, "sources_stix", sources)
        session_store.set(sid, "stix_meta", {"auto_product": product, "bkg_file_enabled": False, "bkg_time_enabled": False, "bkg_poll_function": "mean"})
        return counts, {
            "loaded": True, "min_time": format_dt_input(min(counts["time"])),
            "max_time": format_dt_input(max(counts["time"])), "bkg_enabled": False,
            "file_type": "PIXL" if product == "pixel" else "SPEC",
        }
    if code in ("hfr", "tnr"):
        key = rpw_key(code, "psd_final")
        cur = session_store.get(sid, key) if status.get(f"rpw_{code}", {}).get("loaded") else None
        if cur is not None and _covers(cur["time"], start, end):
            return cur, None
        psd, sources = _rpw_fetch(start, end, code)
        session_store.set(sid, key, psd)
        session_store.set(sid, f"sources_{code}", sources)
        session_store.set(sid, rpw_key(code, "meta"), {"bkg_option": 0, "bkg_poll_function": "median"})
        return psd, {
            "loaded": True, "min_time": format_dt_input(min(psd["time"])),
            "max_time": format_dt_input(max(psd["time"])), "bkg_enabled": False,
        }
    raise ValueError(f"unknown instrument {code}")


def _epd_get_or_fetch(sid, status, start, end, particle, viewings):
    """viewings: {sensor: viewing} for every selected EPD sensor (STEP: "sun",
    it has one telescope). Returns ({sensor: (df, energies)}, status entry or
    None, [errors]). Like _get_or_fetch, reuses a sensor's loaded data when
    it covers the window with the same particle and viewing; one sensor
    failing doesn't drop the others."""
    final = "electrons_final" if particle == "Electron" else "protons_final"
    meta = session_store.get(sid, "epd_meta") or {}
    loaded = meta.get("sensors", {}) if status.get("epd", {}).get("loaded") and meta.get("particle") == particle else {}
    last = end - timedelta(microseconds=1)
    reused = {}
    for s, v in viewings.items():
        cur = session_store.get(sid, epd_key(s, final)) if loaded.get(s, {}).get("viewing", "sun") == v and s in loaded else None
        if cur is not None and _covers(cur.index, start, end):
            reused[s] = (cur, session_store.get(sid, epd_key(s, "energies")))
    need = [s for s in viewings if s not in reused]
    results = dict(zip(need, run_parallel(lambda s: load_epd(s, viewings[s], start, last, EPD_CACHE_DIR), need)))
    out, errors, fetched = {}, [], False
    for s in viewings:
        if s in reused:
            out[s] = reused[s]
            continue
        if isinstance(results[s], Exception):
            logger.error("Auto plot EPD-%s fetch failed", s, exc_info=results[s])
            errors.append(f"EPD-{s.upper()}: {results[s]}")
            continue
        df_p, df_e, energies = results[s]
        for name, val in (("protons_df", df_p), ("electrons_df", df_e), ("energies", energies)):
            session_store.set(sid, epd_key(s, name), val)
        session_store.set(sid, epd_key(s, final), df_e if particle == "Electron" else df_p)
        out[s] = (df_e if particle == "Electron" else df_p, energies)
        fetched = True
    if not out:
        raise FileNotFoundError(" | ".join(errors))
    if not fetched and set(out) == set(loaded):
        return out, None, errors
    first = next(iter(out))
    info = {"sensor": first, "viewing": viewings[first], "sensors": {s: {"viewing": viewings[s]} for s in out}}
    session_store.set(sid, "sources_epd", [src for s in out for src in epd_sources(start, last, viewings[s], s)])
    day = f"{start:%Y-%m-%d}"
    session_store.set(sid, "epd_meta", {"date": day, "particle": particle, "resample": EPD_RESAMPLE_DEFAULT, "bkg_enabled": False, "bkg_poll_function": "mean", **info})
    return out, {"loaded": True, "date": day, "particle": particle, "resample": EPD_RESAMPLE_DEFAULT, "bkg_enabled": False, **info}, errors


def auto_bkg(times, values, window=AUTO_BKG_WINDOW):
    """values: (time, channel). Moving median of every channel over `window`;
    the ONE window whose vector of channel medians has the smallest L2 norm
    is the background for all channels (plus each channel's std in it).
    Each channel is first expressed relative to its own quietest level,
    (median - min) / min, so bright channels don't decide alone: with a
    plain norm, STIX 4-6 keV picked a window where 6-10 keV was still 21
    cts/s above its quiet level and the curves' zeros didn't line up.
    Only full windows count, so a lone early sample can't win."""
    df = pd.DataFrame(np.asarray(values, dtype=float), index=pd.DatetimeIndex(pd.to_datetime(np.asarray(times)))).sort_index()
    full = df.index >= df.index[0] + pd.Timedelta(window)
    if not full.any():  # window shorter than 5 min - fall back to the whole window
        return np.nan_to_num(df.median().to_numpy()), np.nan_to_num(df.std().to_numpy())
    roll = df.rolling(window)
    med = roll.median().to_numpy()[full]
    std = roll.std().to_numpy()[full]
    lo = np.nanmin(np.where(np.isnan(med), np.inf, med), axis=0)
    with warnings.catch_warnings():  # all-zero channels -> "All-NaN slice"; handled just below
        warnings.simplefilter("ignore", RuntimeWarning)
        typical = np.nanmedian(np.where(med > 0, med, np.nan), axis=0)
    scale = np.where(lo > 0, lo, np.where(typical > 0, typical, 1.0))  # channels that touch 0
    with np.errstate(invalid="ignore"):
        norm = np.sqrt(np.nansum(((med - lo) / scale) ** 2, axis=1))
    norm[np.all(np.isnan(med), axis=1)] = np.inf
    i = int(np.argmin(norm))
    return np.nan_to_num(med[i]), np.nan_to_num(std[i])


def rpw_bkg_window(psds, start, end):
    """(t0, t1): the one RPW_BKG_WINDOW-long window used as background for
    every HFR and TNR channel - the quietest in RPW_BKG_BAND_KHZ. Quiet =
    lowest mean, over the band's channels of all receivers, of
    log10(moving median / that channel's lowest median): the log keeps one
    bright channel from deciding alone. Windows where a receiver has a data
    gap don't count. The whole plot window if none qualifies."""
    window = pd.Timedelta(RPW_BKG_WINDOW)
    grid = pd.date_range(pd.Timestamp(start) + window, end, freq="1min")
    total, n_channels = np.zeros(len(grid)), 0
    for psd in psds:
        f, m = np.asarray(psd["frequency"]), _in_window(psd["time"], start, end)
        band = (f >= RPW_BKG_BAND_KHZ[0]) & (f <= RPW_BKG_BAND_KHZ[1])
        if not len(grid) or not m.any() or not band.any():
            continue
        v = np.asarray(psd["v"], dtype=float)[band][:, m].T
        roll = pd.DataFrame(v, index=pd.DatetimeIndex(np.asarray(psd["time"])[m])).sort_index().rolling(window)
        at = np.clip(roll.median().index.searchsorted(grid, side="right") - 1, 0, None)
        med, count = roll.median().to_numpy()[at], roll.count().max(axis=1).to_numpy()[at]
        lo = np.where(med > 0, med, np.inf).min(axis=0)  # L3 flux is 0 where the signal is below the instrument bkg
        used = np.isfinite(lo)
        score = np.log10(np.fmax(med[:, used], lo[used]) / lo[used]).sum(axis=1)
        score[count < 0.5 * np.median(count)] = np.inf
        total, n_channels = total + score, n_channels + used.sum()
    if not n_channels or not np.isfinite(total).any():
        return pd.Timestamp(start), pd.Timestamp(end)
    t1 = grid[int(np.argmin(total))]
    return t1 - window, t1


def _in_window(times, start, end):
    t = pd.to_datetime(np.asarray(times))
    return np.asarray((t >= start) & (t <= end))


def _apply_auto_bkg(code, d, start, end, particle, resample=None, rpw_window=None):
    """Returns (background-subtracted copy for plotting, bkg payload for the
    bkg figure). The stored/loaded data is never modified. rpw_window: from
    rpw_bkg_window, the same for HFR and TNR."""
    if code == "stix":
        cps = np.asarray(d["counts_per_sec"], dtype=float)
        m = _in_window(d["time"], start, end)
        bkg, std = auto_bkg(np.asarray(d["time"])[m], cps[m], STIX_BKG_WINDOW)
        payload = {"mean_energy": d["mean_energy"], "background": bkg, "background_std": std}
        # no per-channel clip: clipping before the energy bands are summed biases
        # wide bands upward; the plot floors the summed curve at 1 instead
        return {**d, "counts_per_sec": cps - bkg}, payload
    if code in ("hfr", "tnr"):
        v = np.asarray(d["v"], dtype=float)
        quiet = v[:, _in_window(d["time"], *rpw_window)]
        if not quiet.shape[1]:
            raise ValueError(f"no RPW-{code.upper()} data in the auto-bkg window")
        bkg, std = np.nan_to_num(np.nanmedian(quiet, axis=1)), np.nan_to_num(np.nanstd(quiet, axis=1))
        floor = np.nanmin(v[v > 0]) if np.any(v > 0) else 0  # keep the log colour scale valid
        payload = {
            "frequency": d["frequency"], "bkg": bkg[:, None], "bkg_std": std,
            "polling_function": f"median {rpw_window[0]:%H:%M}-{rpw_window[1]:%H:%M}", "type": d.get("type", code), "level": d.get("level", "L3"),
        }
        return {**d, "v": np.clip(v - bkg[:, None], floor, None)}, payload
    df, energies = d
    key = f"{particle}_Flux"
    flux = df[key].loc[_in_window(df.index, start, end)]
    freq = plotting._epd_resample_freq(resample)
    window = pd.Timedelta(AUTO_BKG_WINDOW)
    if freq:  # bkg from the same resampled series that gets plotted
        flux = flux.resample(freq).mean()
        window = max(window, EPD_BKG_MIN_POINTS * pd.Timedelta(pd.tseries.frequencies.to_offset(freq)))
    bkg, std = auto_bkg(flux.index, flux.to_numpy(), window)
    out = df.copy()
    # no clip here: resample(raw - bkg) == resample(raw) - bkg only without it;
    # epd_flux_figure floors the plotted values at 0.1 after resampling
    out[key] = df[key].to_numpy() - bkg
    return (out, energies), {"bkg": bkg, "bkg_std": std, "energies": energies, "particle": particle}


def _gap_note(label, times, start, end):
    t = pd.to_datetime(np.asarray(times))
    t = t[(t >= start) & (t <= end)]
    if len(t) == 0:
        return f"{label}: no data inside the window."
    if not _covers(t, start, end):
        return f"{label}: data only covers {t.min():%H:%M:%S} - {t.max():%H:%M:%S}."
    return None


@callback(
    Output("ap-graph", "figure"),
    Output("ap-notes", "children"),
    Output("ap-alert", "children"),
    Output("ap-alert", "color"),
    Output("ap-alert", "is_open"),
    Output("instrument-status-store", "data", allow_duplicate=True),
    Output("ap-bkg-section", "style"),
    Output("ap-bkg-buttons", "children"),
    Input("ap-plot-btn", "n_clicks"),
    State("ap-date", "date"),
    State("ap-time", "value"),
    State("ap-window", "value"),
    State("ap-instruments", "value"),
    State("ap-order", "data"),
    State("ap-stix-ranges", "value"),
    State("ap-stix-smooth", "value"),
    State("ap-tnr-extend", "value"),
    State("ap-rpw-invert", "value"),
    State("ap-epd-particle", "value"),
    State("ap-epd-resample", "value"),
    State("ap-epd-sensors", "value"),
    State("ap-epd-viewing-ept", "value"),
    State("ap-epd-viewing-het", "value"),
    State("ap-epd-overlap", "value"),
    State("ap-epd-plot-type", "value"),
    State("ap-epd-inverse-speed", "value"),
    State("ap-auto-bkg", "value"),
    State("session-id", "data"),
    State("instrument-status-store", "data"),
    prevent_initial_call=True,
)
def auto_plot(n_clicks, date_str, time_str, window, selected, order, stix_ranges, stix_smooth, tnr_extend, rpw_invert, epd_particle, epd_resample,
              epd_sensors, epd_viewing_ept, epd_viewing_het, epd_overlap, epd_plot_type, epd_inverse_speed, use_auto_bkg, sid, status):
    if not n_clicks:
        raise PreventUpdate
    nu = dash.no_update

    def fail(msg, color="warning"):
        return nu, nu, msg, color, True, nu, nu, nu

    if not selected:
        return fail("Select at least one instrument.")
    if "epd" in selected and not epd_sensors:
        return fail("Select at least one EPD sensor (Advanced settings).")
    if "stix" in selected and not stix_ranges:
        return fail("Select at least one STIX energy range (Advanced settings).")
    try:
        t = (time_str or "00:00:00").strip()
        start = datetime.strptime(f"{date_str} {t if t.count(':') == 2 else t + ':00'}", "%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return fail("Enter a valid start date and time (HH:MM:SS).")
    if not window or int(window) < 1 or int(window) > MAX_WINDOW_MIN:
        return fail(f"Window must be between 1 and {MAX_WINDOW_MIN} minutes.")
    end = start + timedelta(minutes=int(window))
    epd_particle = epd_particle or "Electron"
    epd_resample = epd_resample or EPD_RESAMPLE_DEFAULT
    # in EPD_SENSOR_OPTIONS order (STEP, EPT, HET), whatever order they were ticked in - the first is epd_meta["sensor"]
    viewing = {"step": "sun", "ept": epd_viewing_ept or "sun", "het": epd_viewing_het or "sun"}
    epd_viewings = {o["value"]: viewing[o["value"]] for o in EPD_SENSOR_OPTIONS if o["value"] in (epd_sensors or [])}

    status = dict(status or {})
    status_changed = False
    data, notes, errors = {}, [], []
    bands = [STIX_RANGES[k] for k in STIX_RANGES if k in (stix_ranges or [])]
    kev = (min(b[0] for b in bands), max(b[1] for b in bands)) if bands else (6, 25)

    def fetch(code):
        if code == "epd":
            return _epd_get_or_fetch(sid, status, start, end, epd_particle, epd_viewings)
        return (*_get_or_fetch(code, sid, status, start, end, kev), [])

    for code, res in zip(selected, run_parallel(fetch, selected)):
        if isinstance(res, Exception):  # one instrument failing shouldn't block the others
            logger.error("Auto plot fetch failed for %s", code, exc_info=res)
            errors.append(f"{LABELS[code]}: {res}")
            continue
        d, entry, epd_errors = res
        errors += epd_errors
        data[code] = d
        if entry:
            status["stix" if code == "stix" else "epd" if code == "epd" else f"rpw_{code}"] = entry
            status_changed = True
        if code == "epd":
            for s, (df, _) in d.items():
                notes.append(_gap_note(f"EPD-{s.upper()}", df.index, start, end))
            if "step" in d and epd_particle == "Electron":
                df = d["step"][0]
                notes.append(step_electron_note(df.loc[_in_window(df.index, start, end)], suggest_ept="ept" not in d))
        else:
            notes.append(_gap_note(LABELS[code], data[code]["time"], start, end))
        if code == "stix":
            product = (session_store.get(sid, "stix_meta") or {}).get("auto_product")
            if product:
                notes.append(f"STIX: from {'pixel' if product == 'pixel' else 'spectrogram'} files.")
    notes = [n for n in notes if n]

    display = [c for c in (order or DEFAULT_ORDER) if c in data]
    status_out = status if status_changed else nu
    if not display:
        return nu, nu, "Nothing to plot. " + " | ".join(errors), "danger", True, status_out, nu, nu

    tnr = data.get("tnr")
    if tnr is not None and not tnr_extend:
        f = np.asarray(tnr["frequency"])
        keep = f >= TNR_MIN_KHZ
        tnr = {**tnr, "frequency": f[keep], "v": np.asarray(tnr["v"])[keep]}
    if tnr is not None:
        data["tnr"] = tnr

    bkg_style, bkg_buttons = {"display": "none"}, []
    rpw_window = None
    if use_auto_bkg:
        rpw = [data[c] for c in ("hfr", "tnr") if c in display]
        rpw_window = rpw_bkg_window(rpw, start, end) if rpw else None
        for code in display:
            if code == "epd":  # per sensor: {sensor: payload}
                payload = {}
                for s, d in data["epd"].items():
                    data["epd"][s], payload[s] = _apply_auto_bkg(code, d, start, end, epd_particle, epd_resample)
            else:
                data[code], payload = _apply_auto_bkg(code, data[code], start, end, epd_particle, epd_resample, rpw_window)
            session_store.set(sid, f"ap_bkg_{code}", payload)
        groups = [("stix", "STIX"), ("rpw", "RPW (HFR + TNR)"), ("epd", "EPD")]
        avail = {"rpw" if c in ("hfr", "tnr") else c for c in display}
        bkg_buttons = [
            dbc.Button(f"Plot {label} background", id={"type": "ap-bkg-btn", "inst": g}, size="sm", color="secondary", outline=True)
            for g, label in groups if g in avail
        ]
        session_store.set(sid, "ap_bkg_rpw_codes", [c for c in display if c in ("hfr", "tnr")])
        bkg_style = {"display": "block"}

    epd = data.get("epd") or {}
    try:
        fig = plotting.quicklook_plot_plotly(
            stix_counts=data.get("stix"),
            hfr_psd=data.get("hfr"),
            tnr_psd=data.get("tnr"),
            epd_sensors=epd or None,
            display=display,
            date_range=(start, end),
            exact_date_range=True,
            stix_energy_bins=[STIX_RANGES[k] for k in STIX_RANGES if k in stix_ranges],
            stix_mode="curve",
            stix_smoothing_points=int(stix_smooth or 1),
            stix_curves_ylogscale=True,
            rpw_mode="spec",
            rpw_overlap="hfr",
            rpw_invert_yaxis=bool(rpw_invert),
            epd_channels={s: epd_channels(len(en[f"{epd_particle}_Bins_Text"])) for s, (_, en) in epd.items()},
            epd_particle=epd_particle,
            epd_resample=epd_resample,
            epd_zero_as_gap=True,
            epd_mode="spec" if epd_plot_type == "spectrogram" else "curve",
            epd_inverse_speed=bool(epd_inverse_speed),
            epd_overlap=epd_overlap or "step",
            fontsize=11,
            linewidth=1.5,
            height_per_panel=200,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Auto plot render failed")
        return nu, nu, str(exc), "danger", True, status_out, nu, nu

    if use_auto_bkg:
        notes = notes + ["Auto-bkg subtracted." + (f" RPW background: {rpw_window[0]:%Y-%m-%d %H:%M} - {rpw_window[1]:%H:%M}." if rpw_window else "")]
    notes = [html.Div(n) for n in notes]
    if errors:
        return fig, notes, "Skipped - " + " | ".join(errors), "warning", True, status_out, bkg_style, bkg_buttons
    return fig, notes, "", "success", False, status_out, bkg_style, bkg_buttons


@callback(Output("ap-bkg-panel", "is_open"), Input("ap-bkg-toggle", "n_clicks"), State("ap-bkg-panel", "is_open"), prevent_initial_call=True)
def toggle_bkg_panel(_n, is_open):
    return not is_open


@callback(
    Output("ap-bkg-graph", "figure"),
    Output("ap-bkg-title", "children"),
    Output("ap-bkg-modal", "is_open"),
    Input({"type": "ap-bkg-btn", "inst": ALL}, "n_clicks"),
    State("session-id", "data"),
    prevent_initial_call=True,
)
def plot_auto_bkg(n_clicks_list, sid):
    trig = dash.callback_context.triggered_id
    if not any(n_clicks_list or []) or not trig:
        raise PreventUpdate
    inst = trig["inst"]
    if inst == "stix":
        return plotting.stix_bkg_figure(session_store.get(sid, "ap_bkg_stix")), "STIX auto-background", True
    if inst == "epd":
        fig = None
        for s, b in session_store.get(sid, "ap_bkg_epd").items():  # one curve per sensor, one figure
            f = plotting.epd_bkg_figure(b["bkg"], b["bkg_std"], b["energies"], b["particle"])
            f.update_traces(name=f"EPD-{s.upper()}", showlegend=True)
            fig = f if fig is None else fig.add_traces(f.data)
        return fig, "EPD auto-background", True
    codes = session_store.get(sid, "ap_bkg_rpw_codes") or []
    hfr = session_store.get(sid, "ap_bkg_hfr") if "hfr" in codes else None
    tnr = session_store.get(sid, "ap_bkg_tnr") if "tnr" in codes else None
    return plotting.rpw_bkg_combined_figure(hfr, tnr), "RPW auto-background", True


if __name__ == "__main__":
    assert epd_channels(34) == [2, 8, 14, 21, 29]
    assert epd_channels(4) == [0, 1, 2, 3]
    # 1 MeV electron: gamma = 2.957, c/v = 1.063 (classical sqrt(m/2E) would give 0.51); 1 MeV proton: c/v = 21.7
    assert np.allclose(plotting.epd_inverse_speed([1.0, 1.0], "Electron"), 1.0630, atol=1e-3)
    assert np.isclose(plotting.epd_inverse_speed(1.0, "Ion"), 21.68, atol=0.01)
    assert move_in_order(["epd", "tnr", "hfr", "stix"], ["epd", "hfr", "stix"], "hfr", "up") == ["hfr", "tnr", "epd", "stix"]
    a = {"time": np.array(["2024-01-01T00:00", "2024-01-01T00:01"], dtype="datetime64[us]"), "frequency": np.array([2.0, 1.0]), "v": np.array([[1, 2], [3, 4]])}
    b = {"time": np.array(["2024-01-01T00:01", "2024-01-01T00:02"], dtype="datetime64[us]"), "frequency": np.array([1.0, 2.0, 3.0]), "v": np.array([[5, 6], [7, 8], [0, 0]])}
    tt = pd.date_range("2024-01-01", periods=20, freq="1min")
    vals = np.column_stack([np.r_[np.full(10, 100.0), np.full(10, 120.0)], np.r_[np.full(10, 50.0), np.full(10, 2.0)]])
    bk, _ = auto_bkg(tt, vals)
    # one shared window, chosen relative to each channel's quiet level: (120, 2) is
    # 20% above A's quietest and B at its quietest; a plain norm would pick (100, 50)
    assert bk.tolist() == [120.0, 2.0], bk
    rs = [{"observation_time_range": ["a", "b"], "url": "x_V02_1.fits"}, {"observation_time_range": ["a", "b"], "url": "x_V04_2.fits"}, {"observation_time_range": ["c", "d"], "url": "y_V01_3.fits"}]
    assert [r["url"] for r in latest_versions(rs)] == ["x_V04_2.fits", "y_V01_3.fits"]
    # RPW bkg: 1 MHz is quiet in minutes 40-60, 10 MHz (outside the band) in 0-20 -> the band decides
    rt, rs0 = pd.date_range("2024-01-01", periods=61, freq="1min"), datetime(2024, 1, 1)
    inband = np.where(np.arange(61) < 40, 50.0, 1.0)
    psd = {"time": rt.to_numpy(), "frequency": np.array([1000.0, 10000.0]), "v": np.vstack([inband, 1e3 * inband[::-1]])}
    w0, w1 = rpw_bkg_window([psd], rs0, rs0 + timedelta(hours=1))
    assert w0.minute >= 32 and w1 - w0 == pd.Timedelta(RPW_BKG_WINDOW), (w0, w1)
    assert rpw_bkg_window([psd], rs0, rs0 + timedelta(minutes=10)) == (rs0, rs0 + timedelta(minutes=10))

    def px(t0, t1, e=(4.0, "Infinity"), mask="0xFFFFFFFF", tb="1"):
        return {"observation_time_range": [f"2024-01-01T{t0}:00.000", f"2024-01-01T{t1}:00.000"], "energy_range_keV": list(e), "detector_mask": mask, "time_bin": tb}

    day, kev = [datetime(2024, 1, 1, 10), datetime(2024, 1, 1, 11)], (6, 25)
    p1, p2, fine = px("09:50", "10:35"), px("10:30", "11:10", tb="20"), px("10:30", "11:05")
    assert pick_pixel_files([p2, fine, p1], *day, kev) == [p1, fine]
    assert pick_pixel_files([p1, px("10:40", "11:10")], *day, kev) == []  # 5 min gap
    assert pick_pixel_files([p1, px("10:30", "11:10", e=(4.0, 16.0))], *day, kev) == []  # energies too low
    assert pick_pixel_files([p1, px("10:30", "11:10", mask="0x200")], *day, kev) == []  # one detector
    # run_parallel: keeps order, a failure stays in its place, nested use respects the download cap
    import threading
    import time

    active, peak, lock = [0], [0], threading.Lock()

    def leaf(x):
        with download_slots:
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.02 * (5 - x))
            with lock:
                active[0] -= 1
        if x == 2:
            raise FileNotFoundError("two")
        return x

    for r in run_parallel(lambda _: run_parallel(leaf, range(5)), range(4)):
        assert r[:2] + r[3:] == [0, 1, 3, 4] and isinstance(r[2], FileNotFoundError), r
    assert peak[0] == 4, peak
    # STEP cache: read once, again for a new file version, never kept while a day is missing
    import tempfile

    from sololab.dash_app import utils

    reads, d1, d2 = [], datetime(2024, 1, 1), datetime(2024, 1, 2)
    utils._read_epd = lambda *a: reads.append(a) or len(reads)
    with tempfile.TemporaryDirectory() as tmp:
        step_dir = os.path.join(tmp, "l2", "epd", "step")
        os.makedirs(step_dir)
        for version, expected in (("V01", 1), ("V02", 2)):
            open(os.path.join(step_dir, f"solo_L2_epd-step-main_20240101_{version}.cdf"), "w").close()
            assert [load_epd("step", "sun", d1, d1, tmp) for _ in range(2)] == [expected] * 2
        assert [load_epd("step", "sun", d1, d2, tmp) for _ in range(2)] == [3, 4]
    j = join_psds([a, b])
    assert j["frequency"].tolist() == [1.0, 2.0] and j["v"].tolist() == [[3, 4, 6], [1, 2, 8]], j
    print("ok")
