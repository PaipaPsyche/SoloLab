"""Import EPD (EPT / HET / STEP) data - port of ImportEpdDialog in sololab_app.py.

Unlike STIX/RPW, this isn't a local-file upload: solo_epd_loader.epd_load
(via utils.load_epd, which normalises every sensor to EPT's column names)
downloads (and caches) the requested day's CDF from the SOAR archive itself
when autodownload=True. The desktop dialog let the user pick a local
download folder; that has no web equivalent (the server, not the user's
machine, does the download), so this page drops that field and always uses
a fixed, shared server-side cache directory (EPD_CACHE_DIR) - the data is
public per-day science data, so sharing the cache across sessions/users is
fine and avoids re-downloading the same day repeatedly.
"""
import logging
from datetime import date, datetime

import dash
import dash_bootstrap_components as dbc
import numpy as np
from dash import Input, Output, State, callback, dcc, html
from dash.exceptions import PreventUpdate

from sololab.dash_app import plotting
from sololab.dash_app.constants import (
    EPD_CACHE_DIR,
    EPD_PARTICLE_OPTIONS,
    EPD_POLL_DEFAULT,
    EPD_POLL_OPTIONS,
    EPD_PREVIEW_CHANNELS,
    EPD_RESAMPLE_DEFAULT,
    EPD_RESAMPLE_OPTIONS,
    EPD_SENSOR_HELP,
    EPD_SENSOR_OPTIONS,
    EPD_VIEWING_OPTIONS,
    epd_key,
)
from sololab.dash_app.session_store import session_store
from sololab.dash_app.utils import epd_sources, format_dt_input, load_epd, parse_dt_input, step_electron_note
from sololab.values import get_poll_func

logger = logging.getLogger(__name__)

dash.register_page(__name__, path="/import/epd", name="Import EPD")


def _epd_bkg_subtract(df, particle, bkg_start, bkg_end, poll_function):
    """Time-range background subtraction for EPD flux, per energy channel -
    same logic as STIX/RPW: poll each channel's flux over [bkg_start,
    bkg_end], subtract it from every row, and keep the poll result + std
    per channel so the background can be plotted (mirrors
    stix_read.stix_remove_bkg_counts / rpw_read.rpw_create_PSD's bkg
    tracking). Floored at 0 like the other two instruments (flux can't be
    negative) - matters most with a poll function like "max", which can
    subtract a value bigger than nearly every other point in a spiky
    timeseries; plotting.epd_flux_figure's own 0.1 floor is separate, only
    needed because 0 itself can't be placed on the always-log Y-axis."""
    flux_key = f"{particle}_Flux"
    flux = df[flux_key]
    mask = (df.index >= bkg_start) & (df.index <= bkg_end)
    window = flux.loc[mask].values
    func = get_poll_func(poll_function)
    bkg = func(window, axis=0)
    bkg_std = np.std(window, axis=0)
    df_out = df.copy()
    df_out[flux_key] = np.clip(flux.values - bkg, 0, None)
    return df_out, bkg, bkg_std


def layout(**kwargs):
    # a function (not a static module-level value) so date.today() is
    # re-evaluated on every page visit instead of being frozen at server
    # start / first import.
    return _layout()


def _layout():
    return dbc.Container(
    [
        html.H3("Import EPD data", className="mt-3"),
        dbc.Alert(id="epd-alert", is_open=False, dismissable=True, className="mt-2"),
        dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Label("Observation date"),
                                dcc.DatePickerSingle(
                                    id="epd-date",
                                    date=date.today().isoformat(),
                                    display_format="YYYY-MM-DD",
                                    className="d-block mb-2",
                                ),
                                html.Label("Sensors"),
                                dbc.Checklist(id="epd-sensors", options=EPD_SENSOR_OPTIONS, value=["step"], inline=True),
                                html.Div(EPD_SENSOR_HELP, className="small text-muted mb-2"),
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            [
                                                html.Label(f"{s.upper()} viewing"),
                                                dcc.Dropdown(id=f"epd-viewing-{s}", options=EPD_VIEWING_OPTIONS, value="sun", clearable=False),
                                            ],
                                            id=f"epd-viewing-{s}-col",
                                        )
                                        for s in ("ept", "het")  # STEP has a single telescope
                                    ],
                                    className="g-2 mb-2",
                                ),
                                html.Label("Particle type"),
                                dcc.Dropdown(
                                    id="epd-particle",
                                    options=EPD_PARTICLE_OPTIONS,
                                    value="Electron",
                                    clearable=False,
                                    className="mb-2",
                                ),
                                html.Label("Resample"),
                                dcc.Dropdown(
                                    id="epd-resample",
                                    options=EPD_RESAMPLE_OPTIONS,
                                    value=EPD_RESAMPLE_DEFAULT,
                                    clearable=False,
                                    className="mb-2",
                                ),
                                html.Hr(),
                                dbc.Spinner(
                                    dbc.Button(
                                        "Download EPD Data", id="epd-download-btn", color="primary", className="w-100"
                                    ),
                                    color="primary",
                                ),
                                html.Hr(),
                                dbc.ButtonGroup(
                                    [dbc.Button("Plot Preview", id="epd-preview-btn", disabled=True, color="secondary")],
                                    className="w-100 mb-2",
                                ),
                                html.Div(
                                    [
                                        html.H5("Background"),
                                        dbc.Checkbox(
                                            id="epd-bkg-time-enabled",
                                            label="Subtract background from a time range",
                                            value=False,
                                        ),
                                        html.Div(
                                            [
                                                dbc.Row(
                                                    [
                                                        dbc.Col(dbc.Input(id="epd-bkg-start", type="text", placeholder="YYYY-MM-DD HH:MM:SS")),
                                                        dbc.Col(dbc.Input(id="epd-bkg-end", type="text", placeholder="YYYY-MM-DD HH:MM:SS")),
                                                    ]
                                                )
                                            ],
                                            id="epd-bkg-time-row",
                                            style={"display": "none"},
                                            className="mb-2 mt-1",
                                        ),
                                        html.Label(
                                            [
                                                "Background polling function ",
                                                html.Span("ⓘ", id="epd-bkg-poll-info", style={"cursor": "help", "color": "#6c757d"}),
                                            ]
                                        ),
                                        dbc.Tooltip(
                                            "\"max\"/\"min\" are unreliable for spiky count data - a single outlier "
                                            "in the background window becomes the whole subtracted background. "
                                            "\"mean\" or \"median\" are more robust.",
                                            target="epd-bkg-poll-info",
                                            placement="right",
                                        ),
                                        dcc.Dropdown(
                                            id="epd-bkg-poll",
                                            options=EPD_POLL_OPTIONS,
                                            value=EPD_POLL_DEFAULT,
                                            clearable=False,
                                        ),
                                    ],
                                    id="epd-bkg-section",
                                    style={"display": "none"},
                                ),
                                html.Hr(),
                                dbc.ButtonGroup(
                                    [
                                        dbc.Button(
                                            "Preview with Background Subtraction",
                                            id="epd-preview-bkg-btn",
                                            disabled=True,
                                            color="secondary",
                                        ),
                                        dbc.Button("Plot Background", id="epd-plot-bkg-btn", disabled=True, color="secondary"),
                                    ],
                                    vertical=True,
                                    className="w-100 mb-2",
                                ),
                                dbc.Button("LOAD", id="epd-load-btn", disabled=True, color="success", className="w-100"),
                            ]
                        )
                    ),
                    md=4,
                ),
                dbc.Col(dbc.Spinner(dcc.Graph(id="epd-preview-graph"), color="secondary"), md=8),
            ]
        ),
        dbc.Modal(
            [
                dbc.ModalHeader(dbc.ModalTitle("EPD Background")),
                dbc.ModalBody(dbc.Spinner(dcc.Graph(id="epd-bkg-graph"), color="secondary")),
            ],
            id="epd-bkg-modal",
            is_open=False,
            size="lg",
        ),
    ],
    className="pb-5",
)



@callback(
    Output("epd-preview-btn", "disabled"),
    Output("epd-preview-bkg-btn", "disabled"),
    Output("epd-load-btn", "disabled"),
    Output("epd-alert", "children"),
    Output("epd-alert", "color"),
    Output("epd-alert", "is_open"),
    Input("epd-download-btn", "n_clicks"),
    State("epd-date", "date"),
    State("epd-sensors", "value"),
    State("epd-viewing-ept", "value"),
    State("epd-viewing-het", "value"),
    State("session-id", "data"),
    prevent_initial_call=True,
)
def epd_download(n_clicks, date_str, sensors, viewing_ept, viewing_het, sid):
    if not n_clicks:
        raise PreventUpdate
    viewing = {"step": "sun", "ept": viewing_ept or "sun", "het": viewing_het or "sun"}
    # STEP, EPT, HET order whatever order they were ticked in; the first is epd_meta["sensor"]
    wanted = [o["value"] for o in EPD_SENSOR_OPTIONS if o["value"] in (sensors or [])]
    if not wanted:
        return True, True, True, "Select at least one sensor.", "warning", True
    got, notes, errors = {}, [], []
    for s in wanted:
        try:
            df_protons, df_electrons, energies = load_epd(s, viewing[s], date_str, date_str, EPD_CACHE_DIR)
        except Exception as exc:  # noqa: BLE001 - one sensor failing shouldn't drop the others
            logger.exception("EPD-%s download failed", s)
            errors.append(f"EPD-{s.upper()}: {exc}")
            continue
        session_store.set(sid, epd_key(s, "protons_df"), df_protons)
        session_store.set(sid, epd_key(s, "electrons_df"), df_electrons)
        session_store.set(sid, epd_key(s, "energies"), energies)
        got[s] = {"viewing": viewing[s]}
        if s == "step":
            notes.append(step_electron_note(df_electrons, suggest_ept="ept" not in wanted))
    if not got:
        return True, True, True, " | ".join(errors), "danger", True
    # what was downloaded, so LOAD/preview label it right even if the controls change afterwards
    first = next(iter(got))
    session_store.set(sid, "epd_download_info", {"sensor": first, "viewing": got[first]["viewing"], "sensors": got})
    msg = " ".join([f"{', '.join('EPD-' + s.upper() for s in got)} data downloaded for {date_str}.", *notes, *(["Failed - " + " | ".join(errors)] if errors else [])])
    return False, False, False, msg, "warning" if notes or errors else "success", True


@callback(
    Output("epd-viewing-ept-col", "style"),
    Output("epd-viewing-het-col", "style"),
    Input("epd-sensors", "value"),
)
def toggle_epd_viewing(sensors):
    return tuple({"display": "block"} if s in (sensors or []) else {"display": "none"} for s in ("ept", "het"))


def _downloaded(sid):
    """{sensor: {"viewing": ...}} of the last download (a pre-multi-sensor
    session only has "sensor"/"viewing")."""
    info = session_store.get(sid, "epd_download_info") or {}
    return info.get("sensors") or ({info["sensor"]: {"viewing": info.get("viewing", "sun")}} if info.get("sensor") else {})


def _raw(sid, particle):
    """{sensor: (downloaded df of this particle, energies)}."""
    name = "electrons_df" if particle == "Electron" else "protons_df"
    return {s: (session_store.get(sid, epd_key(s, name)), session_store.get(sid, epd_key(s, "energies"))) for s in _downloaded(sid)}


def _preview_channels(energies, particle):
    """EPD_PREVIEW_CHANNELS that exist in this sensor; all of them for a sensor
    with only a few bins (HET electrons: 4)."""
    n = len(energies[f"{particle}_Bins_Low_Energy"])
    ch = [c for c in EPD_PREVIEW_CHANNELS if c < n]
    return ch if len(ch) >= 3 else list(range(n))


def _preview_figure(data, particle, resample, date_range):
    """One sensor: the flux time-profile figure as before. Several: one
    time-profile panel per sensor (same figure Auto Plot draws)."""
    if len(data) == 1:
        (s, (df, energies)), = data.items()
        return plotting.epd_flux_figure(
            df, energies, particle=particle, channels=EPD_PREVIEW_CHANNELS, date_range=date_range, resample=resample, sensor=s,
        )
    return plotting.quicklook_plot_plotly(
        epd_sensors=data, display=("epd",), date_range=date_range, exact_date_range=True, epd_mode="curve",
        epd_particle=particle, epd_resample=resample, epd_channels={s: _preview_channels(en, particle) for s, (_, en) in data.items()},
        fontsize=11, height_per_panel=260,
    )


def _bkg_figure(sid, particle):
    """One background curve per downloaded sensor, in one figure."""
    fig = None
    for s in _downloaded(sid):
        bkg = session_store.get(sid, epd_key(s, "background"))
        if bkg is None:
            continue
        f = plotting.epd_bkg_figure(bkg, session_store.get(sid, epd_key(s, "background_std")), session_store.get(sid, epd_key(s, "energies")), particle)
        f.update_traces(name=f"EPD-{s.upper()}", showlegend=True)
        fig = f if fig is None else fig.add_traces(f.data)
    return fig


@callback(
    Output("epd-bkg-time-row", "style"),
    Input("epd-bkg-time-enabled", "value"),
)
def toggle_epd_bkg_time_row(enabled):
    return {"display": "block"} if enabled else {"display": "none"}


@callback(
    Output("epd-preview-graph", "figure"),
    Output("epd-bkg-start", "value"),
    Output("epd-bkg-end", "value"),
    Output("epd-bkg-section", "style"),
    Output("epd-alert", "children", allow_duplicate=True),
    Output("epd-alert", "color", allow_duplicate=True),
    Output("epd-alert", "is_open", allow_duplicate=True),
    Input("epd-preview-btn", "n_clicks"),
    State("epd-particle", "value"),
    State("epd-resample", "value"),
    State("epd-date", "date"),
    State("session-id", "data"),
    prevent_initial_call=True,
)
def epd_preview(n_clicks, particle, resample, date_str, sid):
    if not n_clicks:
        raise PreventUpdate
    try:
        day = datetime.strptime(date_str, "%Y-%m-%d")
        date_range = (day.replace(hour=0, minute=0, second=0), day.replace(hour=23, minute=59, second=59))
        fig = _preview_figure(_raw(sid, particle), particle, resample, date_range)
        return fig, format_dt_input(date_range[0]), format_dt_input(date_range[1]), {"display": "block"}, "", "success", False
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unhandled error in callback")
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update, str(exc), "danger", True


@callback(
    Output("epd-preview-graph", "figure", allow_duplicate=True),
    Output("epd-plot-bkg-btn", "disabled"),
    Output("epd-alert", "children", allow_duplicate=True),
    Output("epd-alert", "color", allow_duplicate=True),
    Output("epd-alert", "is_open", allow_duplicate=True),
    Input("epd-preview-bkg-btn", "n_clicks"),
    State("epd-particle", "value"),
    State("epd-resample", "value"),
    State("epd-bkg-start", "value"),
    State("epd-bkg-end", "value"),
    State("epd-bkg-poll", "value"),
    State("session-id", "data"),
    prevent_initial_call=True,
)
def epd_preview_with_bkg(n_clicks, particle, resample, bkg_start, bkg_end, poll, sid):
    if not n_clicks:
        raise PreventUpdate
    try:
        start, end = parse_dt_input(bkg_start), parse_dt_input(bkg_end)
        subtracted = {}
        for s, (df, energies) in _raw(sid, particle).items():  # one window for all sensors, each its own background
            df_sub, bkg, bkg_std = _epd_bkg_subtract(df, particle, start, end, poll)
            session_store.set(sid, epd_key(s, "background"), bkg)
            session_store.set(sid, epd_key(s, "background_std"), bkg_std)
            subtracted[s] = (df_sub, energies)
        t = [d.index for d, _ in subtracted.values()]
        fig = _preview_figure(subtracted, particle, resample, (min(x.min() for x in t), max(x.max() for x in t)))
        where = {} if len(subtracted) == 1 else dict(row="all", col=1)
        fig.add_vline(x=start, line_color="red", **where)
        fig.add_vline(x=end, line_color="red", **where)
        return fig, False, "", "success", False
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unhandled error in callback")
        return dash.no_update, dash.no_update, str(exc), "danger", True


@callback(
    Output("epd-bkg-graph", "figure"),
    Output("epd-bkg-modal", "is_open"),
    Input("epd-plot-bkg-btn", "n_clicks"),
    State("epd-particle", "value"),
    State("session-id", "data"),
    prevent_initial_call=True,
)
def epd_plot_background(n_clicks, particle, sid):
    if not n_clicks:
        raise PreventUpdate
    return _bkg_figure(sid, particle), True


@callback(
    Output("instrument-status-store", "data", allow_duplicate=True),
    Output("epd-alert", "children", allow_duplicate=True),
    Output("epd-alert", "color", allow_duplicate=True),
    Output("epd-alert", "is_open", allow_duplicate=True),
    Input("epd-load-btn", "n_clicks"),
    State("epd-date", "date"),
    State("epd-particle", "value"),
    State("epd-resample", "value"),
    State("epd-bkg-time-enabled", "value"),
    State("epd-bkg-start", "value"),
    State("epd-bkg-end", "value"),
    State("epd-bkg-poll", "value"),
    State("session-id", "data"),
    State("instrument-status-store", "data"),
    prevent_initial_call=True,
)
def epd_load_click(n_clicks, date_str, particle, resample, bkg_enabled, bkg_start, bkg_end, poll, sid, status):
    if not n_clicks:
        raise PreventUpdate
    sensors = _downloaded(sid)
    if not sensors or not all(session_store.has(sid, epd_key(s, "energies")) for s in sensors):
        return dash.no_update, "Download EPD data first.", "danger", True

    final = "electrons_final" if particle == "Electron" else "protons_final"
    for s, (df, _) in _raw(sid, particle).items():
        if bkg_enabled:
            start, end = parse_dt_input(bkg_start), parse_dt_input(bkg_end)
            df, bkg, bkg_std = _epd_bkg_subtract(df, particle, start, end, poll)
            session_store.set(sid, epd_key(s, "background"), bkg)
            session_store.set(sid, epd_key(s, "background_std"), bkg_std)
        session_store.set(sid, epd_key(s, final), df)
    first = next(iter(sensors))
    info = {"sensor": first, "viewing": sensors[first]["viewing"], "sensors": sensors}
    session_store.set(sid, "sources_epd", [src for s, v in sensors.items() for src in epd_sources(date_str, date_str, v["viewing"], s)])
    session_store.set(
        sid, "epd_meta",
        {"date": date_str, "particle": particle, "resample": resample, "bkg_enabled": bool(bkg_enabled), "bkg_poll_function": poll, **info},
    )
    status = dict(status or {})
    status["epd"] = {
        "loaded": True, "date": date_str, "particle": particle, "resample": resample, "bkg_enabled": bool(bkg_enabled), **info,
    }
    return status, f"EPD data loaded ({', '.join(s.upper() for s in sensors)}).", "success", True
