"""Plotly equivalents of sololab/quicklooks.py's matplotlib plotting
functions. Nothing here imports sololab.quicklooks or matplotlib at
runtime - only numpy/plotly/sololab.values, so the Dash server never needs
a display backend.

Each function is documented with the matplotlib function it replaces, for
side-by-side comparison against quicklooks.py while porting behaviour.
Deliberate visual simplifications vs. the original are noted inline (see
also the "Simplificaciones visuales" section of the migration plan).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sololab import values
from sololab.stix_read import stix_attenuator_periods

# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def smooth(y, pts):
    """Port of quicklooks.smooth: simple moving-average via convolution."""
    y = np.asarray(y)
    if not pts or pts <= 1 or y.size == 0:
        return y
    ones = np.ones(pts) / pts
    return np.convolve(y, ones, mode="same")


def log_symmetric_error_y(y, std, scale=1.0, max_decades=4):
    """error_y dict whose whiskers render as equal-length on a log-scale
    axis. A plain +-std bar is symmetric in linear space but looks stretched
    toward low values once log-transformed (log(y+std)-log(y) is smaller
    than log(y)-log(y-std)), because a fixed additive step is a bigger
    fraction of y going down than going up. Making the error symmetric in
    log10-space instead (same +-factor on y) and converting back fixes that,
    and as a side effect the lower whisker can never reach/cross zero, so no
    separate floor/clip is needed. `scale` shrinks the underlying std before
    conversion (e.g. 0.5 for a half-std band).

    `max_decades` caps how many orders of magnitude the whiskers can span
    around y. Needed for background estimators like median/min/a low
    percentile, which often land on (or very near) 0 for spiky count/flux
    data whose std is still large - dividing that std by a near-zero y
    blows the ratio up to the thousands, and 10**thousands renders as a
    whisker reaching 10^200+ that stretches the whole axis and flattens the
    real curve. mean/max rarely land near 0 for the same data, so their
    (much smaller) ratio is well under this cap and unaffected."""
    y = np.asarray(y, dtype=float)
    std = np.asarray(std, dtype=float) * scale
    log_half_width = np.zeros_like(y)
    valid = (y > 0) & np.isfinite(std)
    log_half_width[valid] = std[valid] / (y[valid] * np.log(10))
    log_half_width = np.clip(log_half_width, 0, max_decades)
    factor = np.power(10.0, log_half_width)
    upper = y * (factor - 1)
    lower = y - y / factor
    return dict(type="data", array=upper, arrayminus=lower, visible=True)


def _as_datetime_array(time_data):
    return np.asarray(time_data)


def _invert_yaxis(fig, secondary_y=False, row=None, col=None):
    """Invert a y-axis whether or not it already has an explicit range set
    (from a frequency_range/energy_range constraint) - reversing the range
    list directly when there is one keeps the constraint, autorange
    "reversed" handles the auto-scaled case."""
    kwargs = dict(secondary_y=secondary_y)
    if row is not None:
        kwargs.update(row=row, col=col)
    target = fig.select_yaxes(secondary_y=secondary_y, row=row, col=col)
    current_range = next((ax.range for ax in target), None)
    if current_range:
        fig.update_yaxes(range=list(reversed(current_range)), **kwargs)
    else:
        fig.update_yaxes(autorange="reversed", **kwargs)


def _filter_time_range(time_arr, date_range):
    """date_range: (start, end), or None. Returns a boolean mask over
    time_arr. time_arr may hold numpy.datetime64 (RPW PSDs) or plain
    datetime.datetime (STIX counts) - everything is normalized through
    numpy.datetime64[us] so the comparison never mixes the two types
    (a naive Python `datetime <= np.datetime64` comparison can be brittle
    across numpy versions)."""
    if date_range is None:
        return np.ones(len(time_arr), dtype=bool)
    start = np.datetime64(date_range[0])
    end = np.datetime64(date_range[1])
    t = np.asarray(time_arr, dtype="datetime64[us]")
    return (t >= start) & (t <= end)


# ---------------------------------------------------------------------------
# STIX  (port of stix_plot_spectrogram / stix_plot_counts / stix_plot_bkg /
# stix_plot_overlay in quicklooks.py)
# ---------------------------------------------------------------------------

_HIGHLIGHT_COLORS = ["orange", "cyan", "magenta", "yellow", "lime"]

# Per-energy-band colors, lowest band first. Shared by the STIX lightcurve
# traces and the STIX imaging contours so the same energy range has the same
# color in both plots.
_ENERGY_BAND_COLORS = ["red", "blue", "green", "orange", "cyan", "magenta"]


def _add_attenuator_marks(fig, counts, style, **where):
    """Marks STIX attenuator-in periods: style="curve" shades them light
    transparent yellow (lightcurves), style="spec" draws thin black dashed
    lines at each start and end (spectrograms). `where` is passed on to
    add_vrect/add_vline (row/col for subplot figures)."""
    for t0, t1 in stix_attenuator_periods(counts):
        if style == "curve":
            fig.add_vrect(x0=t0, x1=t1, fillcolor="yellow", opacity=0.25, line_width=0, layer="below", **where)
        else:
            for t in (t0, t1):
                fig.add_vline(x=t, line=dict(color="black", width=1, dash="dash"), **where)


def _add_interval_highlights(fig, highlight_intervals, data_time=None):
    """Draws a fig.add_vrect per (start, end) interval, color-cycled and
    labeled #0/#1/... so multiple intervals (e.g. Sequence mode's tiles)
    stay individually recognizable rather than blending into one shaded
    region. No-op if highlight_intervals is falsy - existing callers that
    never pass it see identical output to before this was added.

    data_time, if given, pins the x-axis range to the actual data's time
    span regardless of how far a highlight extends. Without this, a
    highlight interval that extends past the loaded file's (often very
    short, ~seconds-to-minutes) time window - e.g. a mistyped time range,
    or Sequence mode's last tile deliberately extending past the selected
    end (see stix_imaging.tile_time_range) - makes Plotly auto-range the
    x-axis to fit the highlight, squeezing the real data into an
    invisible sliver at one edge: the plot LOOKS blank even though the
    data is there. Confirmed this reproduces without this clamp."""
    if not highlight_intervals:
        return fig
    for i, (start, end) in enumerate(highlight_intervals):
        fig.add_vrect(
            x0=start, x1=end,
            fillcolor=_HIGHLIGHT_COLORS[i % len(_HIGHLIGHT_COLORS)],
            opacity=0.25, line_width=1,
            annotation_text=f"#{i}", annotation_position="top left",
        )
    if data_time is not None and len(data_time):
        fig.update_xaxes(range=[np.min(data_time), np.max(data_time)])
    return fig


def stix_spectrogram_figure(
    counts,
    energy_range=None,
    date_range=None,
    logscale=True,
    ylogscale=False,
    colorscale="Jet",
    height=420,
    highlight_intervals=None,
):
    """Port of stix_plot_spectrogram. counts_per_sec (T, E) -> heatmap
    (E rows, T cols), log10 in Z computed manually (Plotly has no log
    color-axis).

    highlight_intervals: optional list of (start, end) time pairs, shaded
    as vrects - used by the STIX Imaging panel to show the selected
    imaging interval(s)/sequence tiles on top of the lightcurve context."""
    time = counts["time"]
    cts_per_sec = np.asarray(counts["counts_per_sec"])
    min_channels = cts_per_sec.shape[-1]
    mean_e = np.asarray(counts["mean_energy"][:min_channels])

    if logscale:
        z = np.zeros_like(cts_per_sec, dtype=float)
        mask = cts_per_sec > 0
        z[mask] = np.log10(cts_per_sec[mask])
    else:
        z = cts_per_sec
    z = np.nan_to_num(z, nan=0.0)

    fig = go.Figure(
        go.Heatmap(
            x=time,
            y=mean_e,
            z=z.T,
            colorscale=colorscale,
            zmin=0,
            colorbar=dict(
                title="Log10 Counts/s" if logscale else "Counts/s",
            ),
        )
    )
    fig.update_yaxes(title="STIX Energy bins<br>[keV]", type="log" if ylogscale else "linear")
    if energy_range:
        fig.update_yaxes(range=energy_range if not ylogscale else np.log10(energy_range))
    if date_range:
        fig.update_xaxes(range=list(date_range))
    fig.update_layout(height=height, margin=dict(l=60, r=20, t=30, b=40))
    _add_attenuator_marks(fig, counts, "spec")
    _add_interval_highlights(fig, highlight_intervals, data_time=None if date_range else time)
    return fig


def stix_counts_traces(
    counts,
    integrate_bins=None,
    e_range=None,
    date_range=None,
    smoothing_pts=1,
    lw=1.5,
    floor_at_one=False,
):
    """Port of stix_plot_counts (trace-building part only). Returns a list
    of go.Scatter, one per integration bin (or one per energy channel if
    integrate_bins is None).

    floor_at_one: clip each trace's count rate to a minimum of 1 before
    plotting. True zero-count bins otherwise get silently dropped by Plotly
    on a log Y-axis (log(0) is undefined), leaving gaps in the curve. Pass
    this only when the caller's Y-axis is actually log-scaled - on a linear
    axis, zero is a meaningful, correctly-rendered value."""
    color_list = _ENERGY_BAND_COLORS

    time = np.asarray(counts["time"])
    cts_per_sec = np.asarray(counts["counts_per_sec"])
    min_channels = cts_per_sec.shape[-1]
    energies = counts["energy_bins"][:min_channels]
    mean_e = np.asarray(counts["mean_energy"][:min_channels])

    cts_data = np.nan_to_num(cts_per_sec, nan=0.0)

    if e_range is not None:
        e_idx = np.logical_and(mean_e >= e_range[0], mean_e <= e_range[1])
        cts_data = cts_data[:, e_idx]
        energies = energies[e_idx]
        mean_e = mean_e[e_idx]

    if date_range is not None:
        mask = _filter_time_range(time, date_range)
        cts_data = cts_data[mask, :]
        time = time[mask]

    plot_groups = []
    if integrate_bins:
        # Lowest energy first, so colours follow _ENERGY_BAND_COLORS by energy
        # (lowest red, then blue, ...) whatever order the user typed them in.
        for e_low, e_high in sorted(integrate_bins):
            e_idx = np.logical_and(mean_e >= e_low, mean_e <= e_high)
            if not np.any(e_idx):
                continue
            energies_g = energies[e_idx]
            cts_sec_g = np.sum(cts_data[:, e_idx], axis=1)
            energy_g = [energies_g[0]["e_low"], energies_g[-1]["e_high"]]
            plot_groups.append([cts_sec_g, energy_g])
    else:
        for e in range(len(energies)):
            plot_groups.append(
                [cts_data[:, e], [energies[e]["e_low"], energies[e]["e_high"]]]
            )

    traces = []
    for g, (counts_plot, e_bounds) in enumerate(plot_groups):
        # STIX's topmost energy channel is open-ended (e_high == inf) - int()
        # on that raises OverflowError, so label it "X+ keV" instead of a
        # range. Only reachable via the ungrouped (integrate_bins=None)
        # path, which is why this wasn't hit until a caller stopped always
        # passing integrate_bins.
        if np.isinf(e_bounds[1]):
            label = f"{int(e_bounds[0])}+ keV"
        else:
            label = f"{int(e_bounds[0])}-{int(e_bounds[1])} keV"
        y_values = np.clip(counts_plot, 1.0, None) if floor_at_one else counts_plot
        traces.append(
            go.Scatter(
                x=time,
                y=smooth(y_values, smoothing_pts),
                mode="lines",
                name=label,
                line=dict(width=lw, color=color_list[g % len(color_list)]),
            )
        )
    return traces


def stix_counts_figure(
    counts,
    integrate_bins=None,
    e_range=None,
    date_range=None,
    smoothing_pts=1,
    ylogscale=True,
    lw=1.5,
    height=420,
):
    """Port of stix_plot_counts wrapped as a standalone figure (used by
    Plot Preferences' "time profiles" preview)."""
    traces = stix_counts_traces(
        counts,
        integrate_bins=integrate_bins,
        e_range=e_range,
        date_range=date_range,
        smoothing_pts=smoothing_pts,
        lw=lw,
        floor_at_one=ylogscale,
    )
    fig = go.Figure(traces)
    fig.update_yaxes(
        title="STIX Count Rate<br>[cts/sec]",
        type="log" if ylogscale else "linear",
        rangemode="tozero" if not ylogscale else None,
    )
    fig.update_layout(height=height, margin=dict(l=60, r=20, t=30, b=40))
    _add_attenuator_marks(fig, counts, "curve")
    return fig


def stix_overlay_figure(
    counts,
    energy_range=None,
    date_range=None,
    stix_energy_bins=None,
    stix_smoothing_points=5,
    stix_spec_zlogscale=True,
    stix_spec_ylogscale=False,
    stix_curves_ylogscale=True,
    linewidth=2,
    colorscale="Jet",
    height=460,
    highlight_intervals=None,
):
    """Port of stix_plot_overlay: spectrogram heatmap + integrated count-rate
    curves on a secondary y-axis."""
    spec_fig = stix_spectrogram_figure(
        counts,
        energy_range=energy_range,
        date_range=date_range,
        logscale=stix_spec_zlogscale,
        ylogscale=stix_spec_ylogscale,
        colorscale=colorscale,
    )
    traces = stix_counts_traces(
        counts,
        integrate_bins=stix_energy_bins,
        date_range=date_range,
        smoothing_pts=stix_smoothing_points,
        lw=linewidth,
        floor_at_one=stix_curves_ylogscale,
    )

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(spec_fig.data[0], secondary_y=False)
    for tr in traces:
        fig.add_trace(tr, secondary_y=True)
    fig.update_yaxes(
        title="STIX Energy bins<br>[keV]",
        type="log" if stix_spec_ylogscale else "linear",
        secondary_y=False,
    )
    fig.update_yaxes(
        title="STIX Count Rate<br>[cts/sec]",
        type="log" if stix_curves_ylogscale else "linear",
        secondary_y=True,
    )
    if date_range:
        fig.update_xaxes(range=list(date_range))
    fig.update_layout(height=height, margin=dict(l=60, r=60, t=30, b=40))
    _add_attenuator_marks(fig, counts, "spec")
    _add_interval_highlights(fig, highlight_intervals, data_time=None if date_range else counts["time"])
    return fig


def stix_bkg_figure(counts, height=380):
    """Port of stix_plot_bkg: bkg counts/energy vs mean energy, log-log,
    with calibration lines at 31/81 keV. Error bars show the std of the
    polled background interval per energy channel, when available (only
    set for a time-range background, not a background-file subtraction -
    see stix_read.stix_remove_bkg_counts)."""
    if "background" not in counts:
        fig = go.Figure()
        fig.add_annotation(text="This dataset has no subtracted background.", showarrow=False)
        return fig

    energies = np.asarray(counts["mean_energy"])
    bkg_counts = np.asarray(counts["background"])
    min_channels = min(len(energies), len(bkg_counts))
    energies = energies[:min_channels]
    bkg_counts = bkg_counts[:min_channels]
    bkg_std = counts.get("background_std")
    y = bkg_counts / energies
    error_y = None
    if bkg_std is not None:
        bkg_std = np.asarray(bkg_std)[:min_channels]
        error_y = log_symmetric_error_y(y, bkg_std / energies)

    fig = go.Figure(
        go.Scatter(
            x=energies,
            y=y,
            mode="lines+markers",
            name="Background",
            error_y=error_y,
        )
    )
    fig.update_xaxes(title="Energy [keV]", type="log")
    fig.update_yaxes(title="Background Count Rate<br>[cts/sec/keV]", type="log")
    if energies[-1] >= 31:
        fig.add_vline(x=31, line_dash="dash", line_color="red")
    if energies[-1] >= 81:
        fig.add_vline(x=81, line_dash="dash", line_color="red")
    fig.update_layout(height=height, margin=dict(l=60, r=20, t=30, b=40))
    return fig


_DEFAULT_CONTOUR_LEVELS = (0.5, 0.75, 0.9)

_CONTOUR_COLORS = _ENERGY_BAND_COLORS


def _stix_image_traces(results, mode="heatmap", legend=True, levels=_DEFAULT_CONTOUR_LEVELS):
    """results: list of stix_imaging.reconstruct_stix_image's return dicts,
    one per energy range, same time window/algorithm. mode="heatmap" only
    makes sense for a single range (caller/UI must guarantee len==1 before
    reaching here - not re-validated). mode="contour" draws one discrete
    level trace per entry in `levels` (fractions of each result's own peak,
    default 50/75/90%) per range, one color per range, one legend entry per
    range (Plotly's start/end/size only supports evenly-spaced ladders, so
    unevenly-spaced levels need one trace per level)."""
    if mode == "heatmap":
        result = results[0]
        return [
            go.Heatmap(
                x=result["x_arcsec"], y=result["y_arcsec"], z=result["image"],
                colorscale="Viridis", colorbar=dict(title="Reconstructed intensity"),
            )
        ]
    levels = levels or _DEFAULT_CONTOUR_LEVELS
    traces = []
    # Lowest energy first: lowest range is always red, next blue, ... (same
    # colour per band as the lightcurve, see stix_counts_traces).
    for i, result in enumerate(sorted(results, key=lambda r: tuple(r["energy_range"]))):
        x, y, z = result["x_arcsec"], result["y_arcsec"], result["image"]
        peak = np.nanmax(z)
        e_lo, e_hi = result["energy_range"]
        color = _CONTOUR_COLORS[i % len(_CONTOUR_COLORS)]
        for j, frac in enumerate(levels):
            traces.append(
                go.Contour(
                    x=x, y=y, z=z,
                    contours=dict(start=frac * peak, end=frac * peak, size=1, coloring="lines"),
                    line=dict(color=color, width=2),
                    # Explicit solid colorscale, not just line.color - forces
                    # every level of this range's contour to the SAME flat
                    # color regardless of any shared default colorscale, so
                    # different energy ranges are visually distinguishable by
                    # color alone rather than by a shared gradient.
                    colorscale=[[0, color], [1, color]],
                    showscale=False,
                    name=f"{e_lo:.0f}-{e_hi:.0f} keV",
                    legendgroup=f"range{i}",
                    showlegend=legend and j == 0,
                )
            )
    return traces


def stix_flare_location_figure(info, height=480):
    """info: stix_imaging.flare_location_on_disk's return dict. Orange solar
    limb as seen from Solar Orbiter, red X at the flare position."""
    fig = go.Figure(
        [
            go.Scatter(
                x=info["limb_x"], y=info["limb_y"], mode="lines",
                line=dict(color="orange", width=3), name="Solar limb (from Solar Orbiter)",
            ),
            go.Scatter(
                x=[info["flare_x"]], y=[info["flare_y"]], mode="markers",
                marker=dict(symbol="x", color="red", size=14, line=dict(width=3)),
                name=f"Flare ({info['flare_x']:.0f}\", {info['flare_y']:.0f}\")",
            ),
        ]
    )
    fig.update_xaxes(title="Helioprojective Tx [arcsec]", scaleanchor="y", scaleratio=1)
    fig.update_yaxes(title="Helioprojective Ty [arcsec]")
    fig.update_layout(
        title=f"Flare location — Solar Orbiter at {info['distance_au']:.3f} AU, {info['obstime'].iso[:19]}",
        height=height, margin=dict(l=60, r=20, t=50, b=40),
    )
    return fig


def stix_imaging_figure(results, mode="heatmap", height=500, levels=_DEFAULT_CONTOUR_LEVELS):
    """results: list of stix_imaging.reconstruct_stix_image's return dicts
    (one per energy range, same time window/algorithm). mode="heatmap" is
    the default meshgrid view, only valid for a single range; "contour"
    draws each range as discrete-level contour lines instead (see `levels`),
    one color per range. Axes are in the native STIXImaging frame
    (boresight-relative arcsec, not rotated to solar north - see
    stix_imaging.py)."""
    fig = go.Figure(_stix_image_traces(results, mode, levels=levels))
    fig.update_xaxes(title="STIX Tx [arcsec]", scaleanchor="y", scaleratio=1)
    fig.update_yaxes(title="STIX Ty [arcsec]")
    algorithm = results[0]["algorithm"]
    ranges = ", ".join(f"{lo:.0f}-{hi:.0f}" for lo, hi in (r["energy_range"] for r in results))
    fig.update_layout(
        title=f"{algorithm} — {ranges} keV",
        height=height,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


def _eui_background_trace(overlay):
    z = overlay["eui_log"]
    zmin, zmax = np.nanpercentile(z, [2, 99.5])
    return go.Heatmap(
        x=overlay["x_arcsec"], y=overlay["y_arcsec"], z=z,
        colorscale="gray", zmin=zmin, zmax=zmax, showscale=False, name=overlay["eui_label"],
    )


def stix_eui_overlay_figure(overlay, height=500, levels=_DEFAULT_CONTOUR_LEVELS):
    """overlay: stix_imaging.eui_overlay's return dict for one interval
    (overlay["stix"] = one list of results). EUI as a grey log background,
    STIX as contours (always contours: a heatmap would hide EUI), both in
    Helioprojective arcsec as seen from Solar Orbiter."""
    fig = go.Figure([_eui_background_trace(overlay), *_stix_image_traces(overlay["stix"], "contour", levels=levels)])
    fig.update_xaxes(title="Helioprojective Tx [arcsec]", scaleanchor="y", scaleratio=1, constrain="domain")
    fig.update_yaxes(title="Helioprojective Ty [arcsec]", constrain="domain")
    first = overlay["stix"][0]
    t0, t1 = first["time_range"]
    ranges = ", ".join(f"{lo:.0f}-{hi:.0f}" for lo, hi in (r["energy_range"] for r in overlay["stix"]))
    fig.update_layout(
        title=f"STIX {first['algorithm']} {ranges} keV ({t0.iso[11:19]}-{t1.iso[11:19]}) on {overlay['eui_label']}",
        height=height, margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


def stix_imaging_mosaic_figure(
    results_per_tile, mode="contour", cols=3, height_per_row=300, levels=_DEFAULT_CONTOUR_LEVELS, eui_overlay=None,
):
    """results_per_tile: list[list[dict]], one inner list per Sequence-mode
    tile (same shape each result dict as stix_imaging_figure's). Lays every
    tile out as a `cols`-wide grid of subplots; only the first tile's traces
    keep their legend entries so the legend doesn't repeat per cell.
    eui_overlay: stix_imaging.eui_overlay's Sequence return dict - then
    results_per_tile should be its "stix" and every cell gets the same EUI
    background (contours forced)."""
    import math

    n = len(results_per_tile)
    rows = math.ceil(n / cols)
    titles = []
    for tile_results in results_per_tile:
        t0, t1 = tile_results[0]["time_range"]
        titles.append(f"{str(t0)[-8:]}–{str(t1)[-8:]}")
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles)
    for i, tile_results in enumerate(results_per_tile):
        row, col = i // cols + 1, i % cols + 1
        if eui_overlay is not None:
            fig.add_trace(_eui_background_trace(eui_overlay), row=row, col=col)
        cell_mode = "contour" if eui_overlay is not None else mode
        for trace in _stix_image_traces(tile_results, cell_mode, legend=(i == 0), levels=levels):
            fig.add_trace(trace, row=row, col=col)
    if eui_overlay is not None:
        fig.update_layout(title=f"STIX on {eui_overlay['eui_label']}")
    fig.update_layout(height=height_per_row * rows, margin=dict(l=40, r=20, t=40, b=40))
    return fig


# ---------------------------------------------------------------------------
# RPW (HFR/TNR)  (port of rpw_plot_psd / rpw_plot_curves / rpw_plot_overlay /
# rpw_plot_bkg in quicklooks.py)
# ---------------------------------------------------------------------------


def _rpw_y_ticks(psd_type, f):
    """Port of rpw_plot_psd's per-instrument y-tick selection + dynamic-
    precision kHz->MHz formatter."""
    display = values.display_freqs_tnr if psd_type == "tnr" else values.display_freqs
    ticks = [x for x in display if f[-1] >= x >= f[0]]
    if not ticks:
        return [], []
    text = []
    for y in ticks:
        prec = int(max(-np.log10(y / 1000.0), 2 if psd_type == "tnr" else 1))
        text.append(f"{y / 1000.0:.{prec}f}")
    return ticks, text


def rpw_psd_figure(
    psd,
    frequency_range=None,
    date_range=None,
    vmin=None,
    vmax=None,
    rpw_cbar_units="wmhz",
    colorscale="Jet",
    show_colorbar=True,
    height=420,
):
    """Port of rpw_plot_psd. RPW spectrograms are ALWAYS log-scaled on the Y
    axis in the original (quicklooks.py calls ax.set_yscale('log')
    unconditionally, independent of any "log Y" preference) - replicated
    here as an unconditional log axis, not a toggle."""
    t, f, z = psd["time"], np.asarray(psd["frequency"]), np.asarray(psd["v"])
    multi = 1e-22 if rpw_cbar_units == "wmhz" else 1
    z = z * multi
    z = np.log10(z, out=np.full_like(z, np.nan), where=z > 0)
    zmin = np.log10(vmin) if vmin else None
    zmax = np.log10(vmax) if vmax else None

    if psd["level"] == "L2":
        cbar_title = "Log10 PSD [V^2/Hz]"
    else:
        cbar_title = "Log10 Flux [SFU]" if rpw_cbar_units == "SFU" else "Log10 Flux [W/m^2/Hz]"

    fig = go.Figure(
        go.Heatmap(
            x=t,
            y=f,
            z=z,
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            showscale=show_colorbar,
            colorbar=dict(title=cbar_title) if show_colorbar else None,
        )
    )
    ticks, ticktext = _rpw_y_ticks(psd["type"], f)
    label = "RPW - TNR Frequency<br>[MHz]" if psd["type"] == "tnr" else "RPW - HFR Frequency<br>[MHz]"
    fig.update_yaxes(type="log", title=label, tickvals=ticks, ticktext=ticktext)
    if frequency_range:
        fig.update_yaxes(range=[np.log10(max(frequency_range[0], f.min())), np.log10(min(frequency_range[1], f.max()))])
    if date_range:
        fig.update_xaxes(range=list(date_range))
    fig.update_layout(height=height, margin=dict(l=70, r=20, t=30, b=40))
    return fig


def rpw_curve_traces(
    psd,
    freqs,
    date_range=None,
    smoothing_pts=None,
    bias_multiplier=None,
    lcolor=None,
    lw=1.5,
):
    """Port of rpw_plot_curves (trace-building part). Returns a list of
    go.Scatter, nearest-frequency lookup per requested freq, optional
    moving-average smoothing and "waterfall" bias-stacking (each curve
    multiplied by bias_multiplier**(n-g) and offset visually so overlapping
    curves stay legible)."""
    color_list = ["red", "dodgerblue", "limegreen", "orange", "cyan", "magenta", "black"]
    t, f, z = np.asarray(psd["time"]), np.asarray(psd["frequency"]), np.asarray(psd["v"])

    freqs = np.asarray(freqs, dtype=float)
    freqs = freqs[(freqs >= f.min()) & (freqs <= f.max())]
    if len(freqs) == 0:
        return []

    mask = _filter_time_range(t, date_range)
    plot_time = t[mask]
    plot_z = z[:, mask]

    if not lcolor:
        lcolor = color_list[: len(freqs)]

    traces = []
    n = len(freqs)
    for g, sel_freq in enumerate(freqs):
        idx_close = int(np.argmin(np.abs(f - sel_freq)))
        close_freq = f[idx_close]
        y = plot_z[idx_close, :]
        if smoothing_pts:
            y = smooth(y, smoothing_pts)
        label = f"{int(close_freq)} kHz"
        color = lcolor[g % len(lcolor)]
        if bias_multiplier:
            y = y * (bias_multiplier ** (n - g))
        traces.append(go.Scatter(x=plot_time, y=y, mode="lines", name=label, line=dict(width=lw, color=color)))
    return traces


def rpw_curve_figure(
    psd,
    freqs,
    date_range=None,
    smoothing_pts=None,
    ylogscale=True,
    lw=1.5,
    height=420,
):
    """Port of rpw_plot_curves wrapped as a standalone figure (Plot
    Preferences' "time profiles" preview, and the import dialogs' fixed-
    frequency preview)."""
    traces = rpw_curve_traces(psd, freqs, date_range=date_range, smoothing_pts=smoothing_pts, lw=lw)
    fig = go.Figure(traces)
    fig.update_yaxes(type="log" if ylogscale else "linear", title="Intensity")
    fig.update_layout(height=height, margin=dict(l=60, r=20, t=30, b=40))
    return fig


def rpw_overlay_figure(
    psd,
    freqs,
    frequency_range=None,
    date_range=None,
    rpw_units="wmhz",
    invert_y=True,
    smoothing_pts=5,
    linewidth=2,
    colorscale="Jet",
    height=460,
):
    """Port of rpw_plot_overlay: spectrogram heatmap + frequency curves on a
    secondary y-axis."""
    spec_fig = rpw_psd_figure(
        psd,
        frequency_range=frequency_range,
        date_range=date_range,
        rpw_cbar_units=rpw_units,
        colorscale=colorscale,
    )
    traces = rpw_curve_traces(psd, freqs, date_range=date_range, smoothing_pts=smoothing_pts, lw=linewidth)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(spec_fig.data[0], secondary_y=False)
    for tr in traces:
        fig.add_trace(tr, secondary_y=True)
    fig.layout.yaxis = spec_fig.layout.yaxis
    if invert_y:
        _invert_yaxis(fig, secondary_y=False)
    fig.update_yaxes(title="Intensity", secondary_y=True)
    if date_range:
        fig.update_xaxes(range=list(date_range))
    fig.update_layout(height=height, margin=dict(l=70, r=60, t=30, b=40))
    return fig


def rpw_bkg_figure(psd, height=380):
    """Port of rpw_plot_bkg: used-background profile + per-frequency maxima
    of the data, log-log. Error bars on the background trace show the std
    of the raw values polled in the background interval, when available
    (absent on PSDs created before "bkg_std" was tracked)."""
    frequency = np.asarray(psd["frequency"])
    bkg = np.asarray(psd["bkg"])[:, 0]
    bkg_std = psd.get("bkg_std")
    v = np.asarray(psd["v"])
    maxs = np.array([np.max(v[i, :]) for i in range(len(frequency))])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=frequency,
            y=bkg,
            mode="markers+lines",
            name=f"Used Background ({psd.get('polling_function')})",
            line=dict(color="red"),
            error_y=log_symmetric_error_y(bkg, bkg_std) if bkg_std is not None else None,
        )
    )
    fig.add_trace(
        go.Scatter(x=frequency, y=maxs, mode="lines", name="Max. values in data", line=dict(color="black", dash="dot"))
    )
    fig.update_xaxes(title="Frequency [kHz]", type="log")
    fig.update_yaxes(title="Background Flux<br>[SFU]" if psd["level"] == "L3" else "Background PSD<br>[V^2/Hz]", type="log")
    fig.update_layout(
        title=f"Background {psd['type'].upper()} {psd['level'].upper()} (used {psd.get('polling_function')})",
        height=height,
        margin=dict(l=60, r=20, t=40, b=40),
    )
    return fig


def rpw_bkg_combined_figure(hfr_psd, tnr_psd, height=380):
    """Overlay HFR and TNR's used-background profiles on one log-log
    figure. Unlike rpw_join_psds (which stitches multiple same-type PSD
    time segments together into one continuous spectrogram), this doesn't
    need the two to share a frequency axis - it's simply both instruments'
    bkg-vs-frequency traces on shared axes, since HFR and TNR cover
    different (slightly overlapping) frequency bands and are never meant to
    be merged into one array."""
    fig = go.Figure()
    for psd, color in ((hfr_psd, "red"), (tnr_psd, "blue")):
        if psd is None:  # only one of HFR/TNR available
            continue
        frequency = np.asarray(psd["frequency"])
        bkg = np.asarray(psd["bkg"])[:, 0]
        bkg_std = psd.get("bkg_std")
        error_y = log_symmetric_error_y(bkg, bkg_std) if bkg_std is not None else None
        fig.add_trace(
            go.Scatter(
                x=frequency,
                y=bkg,
                mode="markers+lines",
                name=f"{psd['type'].upper()} Background<br>({psd.get('polling_function')})",
                line=dict(color=color),
                error_y=error_y,
            )
        )
    fig.update_xaxes(title="Frequency [kHz]", type="log")
    fig.update_yaxes(title="Background Flux<br>[SFU]" if (hfr_psd or tnr_psd)["level"] == "L3" else "Background PSD<br>[V^2/Hz]", type="log")
    fig.update_layout(title="Combined RPW-HFR + RPW-TNR Background", height=height, margin=dict(l=60, r=20, t=40, b=40))
    return fig


# ---------------------------------------------------------------------------
# EPD (EPT)  (port of plot_ept_data in quicklooks.py)
# ---------------------------------------------------------------------------


def epd_bin_text(energies_ept, particle, channel):
    """energies_ept[f"{particle}_Bins_Text"][channel] -> the "<min> - <max>
    MeV" label string for one channel. Defensive against a
    solo_epd_loader shape difference observed between versions: some
    versions wrap the string in a 1-element array (need a trailing [0]),
    the version this app was tested against (0.4.4) returns the string
    directly."""
    value = energies_ept[f"{particle}_Bins_Text"][channel]
    if isinstance(value, str):
        return value
    return value[0]


def _epd_resample_freq(resample):
    """UI-facing resample label (e.g. "30sec") -> a pandas offset alias
    ("30s"). Values already in pandas format (e.g. "1min") pass through
    unchanged. None/empty disables resampling."""
    if not resample:
        return None
    if resample.endswith("sec"):
        return resample[:-3] + "s"
    return resample


def epd_flux_figure(
    epd_df,
    energies_ept,
    particle="Electron",
    channels=(2, 6, 14, 18, 26),
    date_range=None,
    round_epd_label=True,
    resample=None,
    height=420,
    zero_as_gap=False,
    sensor="ept",
):
    """Port of plot_ept_data, now with real resampling: `resample` (e.g.
    "1min", "30sec") bins the flux series via pandas `.resample(freq).mean()`
    before plotting, instead of the original's fixed 600-point moving
    average (which ignored the "Resample" UI control entirely - see
    Backend Fixes item 14). The jet_r 7-color cycle used by matplotlib's
    set_prop_cycle isn't replicated; Plotly's default qualitative palette is
    used instead (a deliberate visual simplification).

    zero_as_gap: leave values <= 0 out (gaps) instead of flooring them at
    0.1, drawing small markers so isolated non-zero samples stay visible."""
    df = epd_df
    if date_range is not None:
        start, end = date_range
        mask = (df.index > start) & (df.index <= end)
        df = df.loc[mask]

    freq = _epd_resample_freq(resample)
    # channel picks made for another sensor (e.g. EPT's [2, 6, 14, 18, 26] on
    # HET's 4 electron bins) may not exist - drop them, or plot all if none do
    n_channels = len(energies_ept[f"{particle}_Bins_Low_Energy"])
    channels = [c for c in channels if c < n_channels] or list(range(n_channels))

    traces = []
    for channel in channels:
        leg_elems = epd_bin_text(energies_ept, particle, channel).split()
        to_round = 0 if round_epd_label else 2
        ktype = int if round_epd_label else float
        low = ktype(round(float(leg_elems[0]) * 1000, to_round))
        high = ktype(round(float(leg_elems[2]) * 1000, to_round))
        label = f"{low} - {high} keV"

        y = df[f"{particle}_Flux"][f"{particle}_Flux_{channel}"]
        if freq:
            y = y.resample(freq).mean()
        # EPD's Y-axis is always log (see update_yaxes below) - floor at 0.1
        # so a true zero/negative value (routine after background
        # subtraction) doesn't silently drop the point instead of plotting it.
        if zero_as_gap:
            # "> 0" alone keeps float32 leftovers of a bkg subtraction (~1e-6),
            # which stretch the log axis down to 1u; treat < 1e-6 x channel max as 0
            y = y.where(y > 1e-6 * y.abs().max())
            traces.append(go.Scatter(x=y.index, y=y, mode="lines+markers", marker=dict(size=3), name=label))
            continue
        y = y.clip(lower=0.1)
        traces.append(go.Scatter(x=y.index, y=y, mode="lines", name=label))

    fig = go.Figure(traces)
    fig.update_yaxes(
        title=f"EPD - {sensor.upper()} {particle} flux<br>[(cm^2 sr s MeV)^-1]",
        type="log",
    )
    fig.update_layout(
        height=height,
        margin=dict(l=70, r=20, t=30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    return fig


# Rest energies m c^2 [MeV] for the inverse-speed axis. "Ion" channels of
# EPT/HET/STEP are proton-calibrated, so they are converted as protons.
EPD_REST_ENERGY_MEV = {"Electron": 0.51099895, "Ion": 938.27208816}


def epd_inverse_speed(kinetic_mev, particle):
    """c/v = 1/beta from kinetic energy, relativistically: gamma = 1 + E_k/(m c^2),
    beta = sqrt(1 - 1/gamma^2). The classical v = sqrt(2E/m) is badly off for
    EPD electrons (beta ~0.3-1)."""
    gamma = 1 + np.asarray(kinetic_mev, dtype=float) / EPD_REST_ENERGY_MEV[particle]
    return 1 / np.sqrt(1 - 1 / gamma**2)


def _epd_channel_edges(low, width):
    """n+1 heatmap cell bounds: the outer edges of the first/last channel and,
    between neighbours, the midpoint of one channel's top and the next one's
    bottom - the shared edge for contiguous bins (HET), the overlap centre for
    EPT's overlapping ones."""
    high = low + width
    return np.concatenate([[low[0]], (high[:-1] + low[1:]) / 2, [high[-1]]])


def epd_spectrogram_figure(
    epd_df, energies_ept, particle="Electron", date_range=None, resample=None, logscale=True, height=420,
    inverse_speed=False, sensor="ept",
):
    """EPD flux spectrogram - same idea as rpw_psd_figure/stix_spectrogram_figure:
    a time x energy-channel heatmap colored by flux, instead of one line per
    channel. Always every energy channel - the user's channel selection is
    only for the flux time profiles (epd_flux_figure). Cells span each
    channel's energy bin (see _epd_channel_edges).

    inverse_speed: y = c/v (1/beta) of the bin edges instead of energy,
    following the velocity-dispersion-analysis convention used for EPD
    electrons and ions (e.g. the CoSEE-Cat electron catalogue, arXiv:2509.03250,
    and EPD VDA figures in A&A 2025, aa52511-24 Fig. 10): time on x, linear c/v
    on y - first arrivals then lie on the straight line t = t0 + (L/c)(c/v) -
    and each channel normalised to its own maximum so the dispersion ridge is
    visible across channels whose fluxes differ by decades."""
    channels = list(range(len(energies_ept[f"{particle}_Bins_Low_Energy"])))
    x, y, z, cbar = _epd_spec_grid(epd_df, energies_ept, particle, channels, date_range, resample, logscale, inverse_speed)
    fig = go.Figure(go.Heatmap(x=x, y=y, z=z, colorscale="Jet", colorbar=dict(title=cbar)))
    if inverse_speed:
        _epd_cv_axes(fig, f"EPD - {sensor.upper()} {particle}<br>c/v", particle, [min(y), max(y)], x[0])
    else:
        fig.update_yaxes(title=f"EPD - {sensor.upper()} {particle}<br>Energy [MeV]", type="log")
    fig.update_layout(height=height, margin=dict(l=70, r=20, t=30, b=40))
    return fig


def _epd_spec_grid(epd_df, energies_ept, particle, channels, date_range, resample, logscale, inverse_speed):
    """(x, y, z, colorbar title) of one sensor's spectrogram heatmap over the
    given channels - shared by epd_spectrogram_figure and
    epd_combined_spectrogram_figure."""
    df = epd_df
    if date_range is not None:
        start, end = date_range
        df = df.loc[(df.index > start) & (df.index <= end)]

    flux = df[f"{particle}_Flux"][[f"{particle}_Flux_{c}" for c in channels]]

    freq = _epd_resample_freq(resample)
    if freq:
        flux = flux.resample(freq).mean()

    low = np.asarray(energies_ept[f"{particle}_Bins_Low_Energy"], dtype=float)[channels]
    width = np.asarray(energies_ept[f"{particle}_Bins_Width"], dtype=float)[channels]
    edges = _epd_channel_edges(low, width)

    z = flux.values.T.astype(float)  # (n_channels, n_time)
    cbar = "Flux [(cm^2 sr s MeV)^-1]"
    if inverse_speed:
        with np.errstate(divide="ignore", invalid="ignore"):
            peak = np.nanmax(np.where(np.isfinite(z), z, -np.inf), axis=1, keepdims=True)
            z = np.where(peak > 0, z / peak, np.nan)
        cbar = "Flux /<br>channel max"
        # c/v falls with energy: flip so y (and the rows) increase upward
        y, z = epd_inverse_speed(edges, particle)[::-1], z[::-1]
    else:
        y = edges
    if logscale:
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(z > 0, np.log10(z), np.nan)
        cbar = f"Log10 {cbar.split(' [')[0]}"
    return flux.index, y, z, cbar


# Which sensor keeps an energy range two sensors share, by overlap choice
# (first wins). "both" keeps every channel and draws in this order too, so
# the first sensor ends up on top.
EPD_OVERLAP_PRIORITY = {"step": ("step", "ept", "het"), "ept": ("ept", "step", "het"), "both": ("step", "ept", "het")}


def epd_overlap_channels(bins, overlap="step"):
    """{sensor: (low, width) arrays, MeV} -> {sensor: kept channel indices}.
    Going through the sensors in EPD_OVERLAP_PRIORITY order, a channel is
    dropped when its (geometric) centre falls inside an energy range a
    higher-priority sensor already covers with the channels it kept."""
    taken, kept = [], {}
    for s in [s for s in EPD_OVERLAP_PRIORITY[overlap] if s in bins]:
        low, width = (np.asarray(a, dtype=float) for a in bins[s])
        centre = np.sqrt(low * (low + width))
        keep = [c for c in range(len(low)) if overlap == "both" or not any(a <= centre[c] <= b for a, b in taken)]
        if keep:
            taken.append((low[keep].min(), (low + width)[keep].max()))
        kept[s] = keep
    return kept


def epd_kev_ticks(particle, cv_range, min_gap=0.05):
    """tickvals (c/v) and ticktext (keV) for the energy twin axis of a c/v
    spectrogram: 1-2-5 steps per decade inside cv_range, skipping any that
    would sit closer than min_gap (fraction of the range) to the previous
    one - c/v crowds towards 1 at high energy."""
    kev = np.array([m * 10.0**k for k in range(-1, 6) for m in (1, 2, 5)])
    cv = epd_inverse_speed(kev / 1000, particle)
    lo, hi = cv_range
    vals, text = [], []
    for c, e in zip(cv, kev):
        if lo <= c <= hi and (not vals or vals[-1] - c >= min_gap * (hi - lo)):
            vals.append(float(c))
            text.append(f"{e:g}")
    return vals, text


def _epd_cv_axes(fig, title, particle, cv_range, x0):
    """Linear c/v y-axis plus a right-hand twin axis (yaxis2) labelling the
    same heights in keV and locked to it on zoom; the colour bar moves right
    to make room for it."""
    tickvals, ticktext = epd_kev_ticks(particle, cv_range)
    fig.update_yaxes(title=title, type="linear", range=cv_range)
    fig.update_layout(yaxis2=dict(
        overlaying="y", side="right", matches="y", tickvals=tickvals, ticktext=ticktext,
        title="Energy [keV]", showgrid=False,
    ))
    fig.update_traces(colorbar=dict(x=1.0, xanchor="left", xpad=80), selector=dict(type="heatmap"))
    # Plotly hides an axis with no data: an invisible point puts yaxis2 on screen
    fig.add_trace(go.Scatter(x=[x0, x0], y=cv_range, yaxis="y2", mode="markers", marker=dict(opacity=0),
                             hoverinfo="skip", showlegend=False))


def epd_combined_spectrogram_figure(
    sensors, particle="Electron", date_range=None, resample=None, logscale=True, height=420,
    inverse_speed=False, overlap="step",
):
    """Several EPD sensors (STEP/EPT/HET) as one spectrogram panel: one
    heatmap per sensor on a shared energy (or c/v) axis and colour scale.
    sensors: {sensor: (df, energies)} in EPT's shape (see utils.load_epd).
    overlap: who keeps a shared energy range - see epd_overlap_channels.
    Channels with no data in the window (e.g. STEP electrons calc_electrons
    masked out) don't claim their range, so the other sensor fills it.
    In c/v mode the right-hand twin axis (yaxis2) labels the same heights
    in keV. A single sensor is plotted exactly as epd_spectrogram_figure."""
    if len(sensors) == 1:
        (s, (df, en)), = sensors.items()
        return epd_spectrogram_figure(df, en, particle, date_range, resample, logscale, height, inverse_speed, s)

    valid, bins = {}, {}
    for s, (df, en) in sensors.items():
        flux = df[f"{particle}_Flux"]
        if date_range is not None:
            flux = flux.loc[(flux.index > date_range[0]) & (flux.index <= date_range[1])]
        valid[s] = np.flatnonzero((flux.to_numpy() > 0).any(axis=0)).tolist()
        bins[s] = tuple(np.asarray(en[f"{particle}_Bins_{k}"], dtype=float)[valid[s]] for k in ("Low_Energy", "Width"))
    kept = {s: [valid[s][i] for i in idx] for s, idx in epd_overlap_channels(bins, overlap).items()}
    grids = []
    for s in reversed(list(kept)):  # lowest priority first, so the preferred sensor is drawn on top
        if kept[s]:
            df, en = sensors[s]
            grids.append((s, _epd_spec_grid(df, en, particle, kept[s], date_range, resample, logscale, inverse_speed)))
    if not grids:
        raise ValueError(f"No EPD {particle} data from {', '.join(s.upper() for s in sensors)} in this time window.")
    finite = np.concatenate([g[2][np.isfinite(g[2])] for _, g in grids])
    zmin, zmax = (finite.min(), finite.max()) if finite.size else (None, None)

    fig = go.Figure()
    for i, (s, (x, y, z, cbar)) in enumerate(grids):
        fig.add_trace(go.Heatmap(
            x=x, y=y, z=z, colorscale="Jet", zmin=zmin, zmax=zmax, name=s.upper(),
            showscale=i == len(grids) - 1, colorbar=dict(title=cbar),
        ))
    names = "+".join(s.upper() for s in EPD_OVERLAP_PRIORITY["both"] if s in sensors)
    if inverse_speed:
        ys = np.concatenate([np.asarray(g[1], dtype=float) for _, g in grids])
        _epd_cv_axes(fig, f"EPD - {names} {particle}<br>c/v", particle, [ys.min(), ys.max()], grids[-1][1][0][0])
    else:
        fig.update_yaxes(title=f"EPD - {names} {particle}<br>Energy [MeV]", type="log")
    fig.update_layout(height=height, margin=dict(l=70, r=20, t=30, b=40))
    return fig


def epd_bkg_figure(bkg, bkg_std, energies_ept, particle, height=380):
    """Background flux vs energy, with error bars from the std of the
    polled bkg interval - EPD counterpart to
    stix_bkg_figure/rpw_bkg_figure. Always plots every available energy
    bin (bkg/bkg_std already cover all of them, same order as the
    *_Flux_<n> columns) rather than only the ones chosen for the light-
    curve plot - the background estimate itself is computed over all
    channels (see import_epd.py's _epd_bkg_subtract), so the plot should
    show all of it too.

    Y-axis is log, matching stix_bkg_figure/rpw_bkg_figure. With `median`
    as the poll function (the app-wide default) EPD background is
    frequently exactly 0 for a channel - real per-channel structure often
    still shows up in the std even when the median itself is degenerate -
    which a log axis can't place at all, so the *displayed* value only is
    floored at 0.1 (same floor as epd_flux_figure's light curve) purely so
    the point still renders; the underlying bkg/bkg_std data isn't
    modified.

    Error bars use half the std (a full +-1 std band was visually too wide
    against the background values themselves), converted to a log-symmetric
    band (see log_symmetric_error_y) so both whiskers render the same visual
    length on the log axis and the downward one can never reach/cross 0."""
    bkg = np.asarray(bkg)
    n = len(bkg)
    low = np.asarray(energies_ept[f"{particle}_Bins_Low_Energy"])[:n]
    width = np.asarray(energies_ept[f"{particle}_Bins_Width"])[:n]
    mid_energy = low + width / 2
    y_display = np.clip(bkg, 0.1, None)
    error_y = None
    if bkg_std is not None:
        error_y = log_symmetric_error_y(y_display, np.asarray(bkg_std)[:n], scale=0.5)

    fig = go.Figure(
        go.Scatter(x=mid_energy, y=y_display, mode="markers+lines", name="Background", error_y=error_y)
    )
    fig.update_xaxes(title=f"{particle} Energy [MeV]", type="log")
    fig.update_yaxes(title=f"{particle} Background Flux<br>[(cm^2 sr s MeV)^-1]", type="log")
    fig.update_layout(height=height, margin=dict(l=70, r=20, t=30, b=40))
    return fig


# ---------------------------------------------------------------------------
# Combined plot  (port of quicklook_plot in quicklooks.py)
# ---------------------------------------------------------------------------


def resolve_frequency_ranges(display, hfr_psd, tnr_psd, rpw_frequency_range, rpw_overlap):
    """Port of the hfr_freq_range/tnr_freq_range cross-clipping block in
    quicklook_plot (quicklooks.py ~806-856). Order matters: HFR's range is
    resolved first (using TNR's UNCLIPPED native range for the "tnr"-overlap
    case), then TNR's range is resolved using HFR's now-adjusted range for
    the "hfr"-overlap case - replicated exactly, including that asymmetry."""
    hfr_range = None
    tnr_range = None
    both = "tnr" in display and "hfr" in display
    if both:
        hfr_range = [hfr_psd["frequency"][0], hfr_psd["frequency"][-1]]
        tnr_range = [tnr_psd["frequency"][0], tnr_psd["frequency"][-1]]
    if "hfr" in display:
        hfr_range = [hfr_psd["frequency"][0], hfr_psd["frequency"][-1]]
        if rpw_frequency_range:
            hfr_range = [max(hfr_range[0], rpw_frequency_range[0]), min(hfr_range[-1], rpw_frequency_range[-1])]
        if rpw_overlap == "tnr" and "tnr" in display:
            hfr_range[0] = max(hfr_range[0], tnr_range[1])
    if "tnr" in display:
        tnr_range = [tnr_psd["frequency"][0], tnr_psd["frequency"][-1]]
        if rpw_frequency_range:
            tnr_range = [max(tnr_range[0], rpw_frequency_range[0]), min(tnr_range[-1], rpw_frequency_range[-1])]
        if rpw_overlap == "hfr" and "hfr" in display:
            tnr_range[1] = min(hfr_range[0], tnr_range[1])
    return {"hfr": hfr_range, "tnr": tnr_range}


def resolve_common_time_range(time_arrays, date_range=None, exact=False):
    """Port of the d_range/label_obstime block in quicklook_plot. time_arrays
    is a dict of instrument name -> time array (datetime64 or datetime).
    Returns (start, end, label) as (datetime, datetime, str)."""
    mins, maxs = [], []
    for arr in time_arrays.values():
        arr = np.asarray(arr, dtype="datetime64[us]")
        mins.append(arr.min())
        maxs.append(arr.max())
    if date_range:
        mins.append(np.datetime64(date_range[0]))
        maxs.append(np.datetime64(date_range[1]))
    start = pd.Timestamp(max(mins)).to_pydatetime()
    end = pd.Timestamp(min(maxs)).to_pydatetime()
    if exact and date_range:
        # plot exactly the requested window even where an instrument has gaps
        start, end = date_range

    elapsed = (end - start).total_seconds()
    if elapsed > 36000:
        label_elapsed = f"{round(elapsed / 3600)} hrs"
    elif elapsed > 180:
        label_elapsed = f"{round(elapsed / 60)} min"
    else:
        label_elapsed = f"{round(elapsed)} sec"
    label = f"Obs. time [@ SolO]: {start.strftime(values.std_date_fmt)} ({label_elapsed})"
    return start, end, label


def resolve_combined_panels(display, rpw_mode, stix_mode, hfr_frequencies, tnr_frequencies, epd_mode="curve", epd_sensors=()):
    """Port of the plots_todo loop in quicklook_plot (quicklooks.py
    ~889-906) - one panel id per row of the combined figure, in the order
    instruments were selected.

    Deviation from the original (bug fix, not a faithful port): the
    original's curve-mode branch appends BOTH tnr_frequencies AND
    hfr_frequencies panels every time `disp` is 'tnr' OR 'hfr', so
    selecting both HFR and TNR together with mode="curve" silently
    duplicates every curve panel. Here each instrument's curve panels are
    only emitted once, when disp matches that instrument.

    epd_sensors: with 2+ sensors, time profiles get one panel per sensor
    ("epd_curve_<sensor>"); the spectrogram stays one combined panel."""
    plots_todo = []
    for disp in display:
        if disp in ("tnr", "hfr"):
            if rpw_mode in ("spec", "overlay"):
                plots_todo.append(f"{disp}_{rpw_mode}_0")
            elif rpw_mode == "curve":
                freqs = tnr_frequencies if disp == "tnr" else hfr_frequencies
                for freq in freqs:
                    plots_todo.append(f"{disp}_curve_{freq}")
        if disp == "stix":
            if stix_mode in ("spec", "overlay"):
                plots_todo.append(f"stix_{stix_mode}_0")
            elif stix_mode == "curve":
                plots_todo.append("stix_curve_0")
        if disp == "epd":
            if epd_mode == "spec":
                plots_todo.append("epd_spec_0")
            elif len(epd_sensors) > 1:
                plots_todo += [f"epd_curve_{s}" for s in EPD_OVERLAP_PRIORITY["both"] if s in epd_sensors]
            else:
                plots_todo.append("epd_curve_0")
    return plots_todo


def _row_y_domain(fig, trace):
    """A subplot row's y-domain, read back from the axis Plotly itself
    assigned when the trace was added via add_trace(row=..., col=...) -
    rather than re-deriving Plotly's row/secondary_y axis-numbering scheme."""
    axis_id = trace.yaxis or "y"
    axis_name = "yaxis" + axis_id[1:]
    return fig.layout[axis_name].domain


def _colorbar_domain(fig, trace):
    """(y, len, yanchor) so a heatmap's colorbar lines up with its own
    subplot row's y-domain, instead of Plotly's default (which positions
    every colorbar the same way regardless of row - in a combined figure
    with multiple spectrogram panels, that clusters all their titles at the
    same spot near the top)."""
    lo, hi = _row_y_domain(fig, trace)
    return dict(y=(lo + hi) / 2, len=hi - lo, yanchor="middle")


def _assign_row_legend(fig, traces, legend_index):
    """Give one panel's curve traces their own legend box, positioned
    beside that panel's own row - Plotly's default puts every trace's
    legend entry into one shared box regardless of row, which clusters
    unreadably when more than one panel has its own multi-trace legend
    (e.g. STIX and EPD light curves in the same combined figure).
    legend_index: 1-based, bumped by the caller once per panel that adds
    legend-worthy traces (Plotly names them "legend", "legend2", ...)."""
    if not traces:
        return
    legend_name = "legend" if legend_index == 1 else f"legend{legend_index}"
    for tr in traces:
        tr.update(legend=legend_name)
    lo, hi = _row_y_domain(fig, traces[0])
    fig.layout[legend_name] = dict(y=(lo + hi) / 2, yanchor="middle", x=1.02, xanchor="left")


def _copy_yaxis(fig, src_yaxis, row, secondary_y=False):
    kwargs = {}
    if src_yaxis.type:
        kwargs["type"] = src_yaxis.type
    if src_yaxis.title and src_yaxis.title.text:
        kwargs["title_text"] = src_yaxis.title.text
    if src_yaxis.tickvals:
        kwargs["tickvals"] = src_yaxis.tickvals
    if src_yaxis.ticktext:
        kwargs["ticktext"] = src_yaxis.ticktext
    if src_yaxis.range:
        kwargs["range"] = src_yaxis.range
    if kwargs:
        fig.update_yaxes(row=row, col=1, secondary_y=secondary_y, **kwargs)


def quicklook_plot_plotly(
    stix_counts=None,
    hfr_psd=None,
    tnr_psd=None,
    epd_data=None,
    epd_energies=None,
    display=("hfr", "stix"),
    date_range=None,
    stix_energy_range=(4, 28),
    stix_energy_bins=([4, 12], [16, 28]),
    stix_mode="curve",
    stix_smoothing_points=5,
    stix_curves_ylogscale=True,
    stix_spec_ylogscale=False,
    stix_spec_zlogscale=True,
    rpw_frequency_range=None,
    hfr_frequencies=(),
    tnr_frequencies=(),
    rpw_mode="spec",
    rpw_overlap="hfr",
    rpw_units="wmhz",
    rpw_invert_yaxis=True,
    rpw_smoothing_points=5,
    epd_channels=(0, 2, 6),
    epd_particle="Electron",
    epd_round_label=True,
    epd_resample=None,
    epd_zero_as_gap=False,
    epd_mode="curve",
    epd_inverse_speed=False,
    epd_sensor="ept",
    epd_sensors=None,
    epd_overlap="step",
    fontsize=13,
    linewidth=2,
    height_per_panel=140,
    exact_date_range=False,
):
    """Port of quicklook_plot. Builds one go.Figure with N stacked,
    x-shared subplots (one row per panel in resolve_combined_panels),
    mixing go.Heatmap (spectrograms) and go.Scatter (curves) traces,
    matching the original's per-panel dispatch (hfr/tnr spec|overlay|curve,
    stix spec|overlay|curve, epd curve).

    epd_sensors: {sensor: (df, energies)} - with 2+ sensors the EPD
    spectrogram panel combines them (epd_combined_spectrogram_figure,
    epd_overlap); time profiles get one panel per sensor. epd_channels may
    then be {sensor: channels}."""
    if epd_sensors and epd_data is None:
        epd_sensor = next(s for s in EPD_OVERLAP_PRIORITY["both"] if s in epd_sensors)
        epd_data, epd_energies = epd_sensors[epd_sensor]
    missing = []
    if "hfr" in display and hfr_psd is None:
        missing.append("RPW-HFR")
    if "tnr" in display and tnr_psd is None:
        missing.append("RPW-TNR")
    if "stix" in display and stix_counts is None:
        missing.append("STIX")
    if "epd" in display and (epd_data is None or epd_energies is None):
        missing.append("EPD")
    if missing:
        raise ValueError("Missing data for: " + ", ".join(missing))

    freq_ranges = resolve_frequency_ranges(display, hfr_psd, tnr_psd, rpw_frequency_range, rpw_overlap)

    time_arrays = {}
    if "hfr" in display:
        time_arrays["hfr"] = hfr_psd["time"]
    if "tnr" in display:
        time_arrays["tnr"] = tnr_psd["time"]
    if "stix" in display:
        time_arrays["stix"] = stix_counts["time"]
    if "epd" in display:
        time_arrays["epd"] = (
            np.concatenate([d.index.to_numpy() for d, _ in epd_sensors.values()]) if epd_sensors else epd_data.index.to_numpy()
        )
    start, end, label_obstime = resolve_common_time_range(time_arrays, date_range, exact=exact_date_range)
    if start >= end:
        # the selected instruments' time ranges don't overlap (or the
        # "Restrict date range" window misses one of them) - every panel
        # would silently filter down to zero rows and render blank, so
        # fail loudly here instead.
        raise ValueError(
            "Selected instruments/date range have no overlapping time - nothing to plot. "
            f"Common window would be {start} to {end}."
        )
    d_range = (start, end)

    plots_todo = resolve_combined_panels(display, rpw_mode, stix_mode, hfr_frequencies, tnr_frequencies, epd_mode, list(epd_sensors or ()))
    if not plots_todo:
        raise ValueError("Nothing to plot for the current display/mode selection.")
    n_plots = len(plots_todo)

    common_vmin = common_vmax = None
    if "tnr" in display and "hfr" in display:
        multi = 1 if rpw_units == "SFU" else 1e-22
        # only positive, finite values are valid on the log color scale
        # rpw_psd_figure applies (same guard it uses internally via
        # `where=z > 0`) - a stray non-positive/fill value here would
        # otherwise make vmin negative, log10(vmin) NaN, and corrupt the
        # whole combined figure's JSON payload (blanking every panel, not
        # just RPW's).
        pos_vals = [v[np.isfinite(v) & (v > 0)] for v in (tnr_psd["v"], hfr_psd["v"])]
        if all(p.size for p in pos_vals):
            common_vmin = min(p.min() for p in pos_vals) * multi
            common_vmax = max(p.max() for p in pos_vals) * multi

    fig = make_subplots(
        rows=n_plots,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=min(0.1 / n_plots, 0.015),
        specs=[[{"secondary_y": True}] for _ in range(n_plots)],
    )

    rpw_colorbar_shown = False
    legend_count = 0
    for i, panel in enumerate(plots_todo):
        row = i + 1
        origin, ptype, detail = panel.split("_", 2)

        if origin in ("hfr", "tnr"):
            psd = hfr_psd if origin == "hfr" else tnr_psd
            frange = freq_ranges[origin]
            freqs = hfr_frequencies if origin == "hfr" else tnr_frequencies
            if ptype in ("spec", "overlay"):
                show_cbar = not rpw_colorbar_shown
                rpw_colorbar_shown = True
                spec_fig = rpw_psd_figure(
                    psd,
                    frequency_range=frange,
                    date_range=d_range,
                    vmin=common_vmin,
                    vmax=common_vmax,
                    rpw_cbar_units=rpw_units,
                    show_colorbar=show_cbar,
                )
                fig.add_trace(spec_fig.data[0], row=row, col=1, secondary_y=False)
                _copy_yaxis(fig, spec_fig.layout.yaxis, row)
                if show_cbar:
                    fig.data[-1].colorbar.update(**_colorbar_domain(fig, fig.data[-1]))
                if rpw_invert_yaxis:
                    _invert_yaxis(fig, secondary_y=False, row=row, col=1)
                if ptype == "overlay":
                    start_idx = len(fig.data)
                    for tr in rpw_curve_traces(psd, freqs, smoothing_pts=rpw_smoothing_points, lw=linewidth):
                        fig.add_trace(tr, row=row, col=1, secondary_y=True)
                    legend_count += 1
                    _assign_row_legend(fig, fig.data[start_idx:], legend_count)
            elif ptype == "curve":
                freq_val = float(detail)
                start_idx = len(fig.data)
                for tr in rpw_curve_traces(psd, [freq_val], smoothing_pts=rpw_smoothing_points, lcolor=["black"], lw=linewidth):
                    fig.add_trace(tr, row=row, col=1, secondary_y=False)
                legend_count += 1
                _assign_row_legend(fig, fig.data[start_idx:], legend_count)

        elif origin == "stix":
            if ptype in ("spec", "overlay"):
                spec_fig = stix_spectrogram_figure(
                    stix_counts,
                    energy_range=stix_energy_range,
                    date_range=d_range,
                    logscale=stix_spec_zlogscale,
                    ylogscale=stix_spec_ylogscale,
                )
                fig.add_trace(spec_fig.data[0], row=row, col=1, secondary_y=False)
                _copy_yaxis(fig, spec_fig.layout.yaxis, row)
                fig.data[-1].colorbar.update(**_colorbar_domain(fig, fig.data[-1]))
                _add_attenuator_marks(fig, stix_counts, "spec", row=row, col=1)
                if ptype == "overlay":
                    start_idx = len(fig.data)
                    for tr in stix_counts_traces(
                        stix_counts,
                        integrate_bins=stix_energy_bins,
                        smoothing_pts=stix_smoothing_points,
                        lw=linewidth,
                        floor_at_one=stix_curves_ylogscale,
                    ):
                        fig.add_trace(tr, row=row, col=1, secondary_y=True)
                    fig.update_yaxes(
                        type="log" if stix_curves_ylogscale else "linear", row=row, col=1, secondary_y=True
                    )
                    legend_count += 1
                    _assign_row_legend(fig, fig.data[start_idx:], legend_count)
            elif ptype == "curve":
                start_idx = len(fig.data)
                for tr in stix_counts_traces(
                    stix_counts,
                    integrate_bins=stix_energy_bins,
                    date_range=d_range,
                    smoothing_pts=stix_smoothing_points,
                    lw=linewidth,
                    floor_at_one=stix_curves_ylogscale,
                ):
                    fig.add_trace(tr, row=row, col=1, secondary_y=False)
                fig.update_yaxes(type="log" if stix_curves_ylogscale else "linear", row=row, col=1, secondary_y=False)
                _add_attenuator_marks(fig, stix_counts, "curve", row=row, col=1)
                legend_count += 1
                _assign_row_legend(fig, fig.data[start_idx:], legend_count)

        elif origin == "epd" and ptype == "spec":
            # all channels: a spectrogram of the 5 line-plot picks is mostly gaps
            spec_fig = epd_combined_spectrogram_figure(
                epd_sensors if epd_sensors and len(epd_sensors) > 1 else {epd_sensor: (epd_data, epd_energies)}, particle=epd_particle, date_range=d_range, resample=epd_resample,
                inverse_speed=epd_inverse_speed, overlap=epd_overlap,
            )
            for tr in spec_fig.data:
                twin = tr.yaxis == "y2"
                fig.add_trace(tr, row=row, col=1, secondary_y=twin)
                if not twin and tr.showscale:
                    fig.data[-1].colorbar.update(**_colorbar_domain(fig, fig.data[-1]))
            _copy_yaxis(fig, spec_fig.layout.yaxis, row)
            if epd_inverse_speed:  # keV twin axis, locked to the c/v axis
                _copy_yaxis(fig, spec_fig.layout.yaxis2, row, secondary_y=True)
                fig.update_yaxes(row=row, col=1, secondary_y=True, matches=fig.data[-2].yaxis, showgrid=False)
        elif origin == "epd":
            s = detail if detail in (epd_sensors or {}) else epd_sensor
            df, en = epd_sensors[s] if detail in (epd_sensors or {}) else (epd_data, epd_energies)
            epd_fig = epd_flux_figure(
                df,
                en,
                particle=epd_particle,
                channels=epd_channels[s] if isinstance(epd_channels, dict) else epd_channels,
                date_range=d_range,
                round_epd_label=epd_round_label,
                resample=epd_resample,
                zero_as_gap=epd_zero_as_gap,
                sensor=s,
            )
            start_idx = len(fig.data)
            for tr in epd_fig.data:
                fig.add_trace(tr, row=row, col=1, secondary_y=False)
            _copy_yaxis(fig, epd_fig.layout.yaxis, row)
            legend_count += 1
            _assign_row_legend(fig, fig.data[start_idx:], legend_count)

    fig.update_xaxes(range=[start, end], showgrid=True)
    fig.update_xaxes(title_text=label_obstime, row=n_plots, col=1)
    fig.update_layout(
        height=max(320, height_per_panel * n_plots),
        font=dict(size=fontsize),
        showlegend=True,
        margin=dict(l=70, r=60, t=30, b=60),
    )
    return fig


def epd_default_channels(energies, particle, preferred=(2, 6, 14, 18, 26)):
    """The preferred light-curve channels that exist in this sensor; every
    channel of a sensor with only a few bins (HET electrons: 4)."""
    n = len(energies[f"{particle}_Bins_Low_Energy"])
    ch = [c for c in preferred if c < n]
    return ch if len(ch) >= 3 else list(range(n))


def epd_preview_figure(sensors, particle, resample, date_range, channels=None, spectrogram=False, inverse_speed=False, overlap="step"):
    """Single-page EPD figure for one or more sensors ({sensor: (df, energies)}):
    the spectrogram (combined when 2+ sensors), or time profiles - one sensor
    is the plain flux figure, several get one panel each. channels:
    {sensor: [bins]}, missing sensors get epd_default_channels."""
    if spectrogram:
        return epd_combined_spectrogram_figure(
            sensors, particle=particle, date_range=date_range, resample=resample, inverse_speed=inverse_speed, overlap=overlap,
        )
    ch = {s: (channels or {}).get(s) or epd_default_channels(en, particle) for s, (_, en) in sensors.items()}
    if len(sensors) == 1:
        (s, (df, energies)), = sensors.items()
        return epd_flux_figure(df, energies, particle=particle, channels=ch[s], date_range=date_range, resample=resample, sensor=s)
    return quicklook_plot_plotly(
        epd_sensors=sensors, display=("epd",), date_range=date_range, exact_date_range=True, epd_mode="curve",
        epd_particle=particle, epd_resample=resample, epd_channels=ch, fontsize=11, height_per_panel=260,
    )


def epd_bkg_multi_figure(backgrounds, particle):
    """One background curve per sensor in one figure; backgrounds:
    {sensor: (bkg, bkg_std, energies)}."""
    fig = None
    for s, (bkg, bkg_std, energies) in backgrounds.items():
        f = epd_bkg_figure(bkg, bkg_std, energies, particle)
        f.update_traces(name=f"EPD-{s.upper()}", showlegend=True)
        fig = f if fig is None else fig.add_traces(f.data)
    return fig


if __name__ == "__main__":
    assert epd_default_channels({"Electron_Bins_Low_Energy": range(34)}, "Electron") == [2, 6, 14, 18, 26]
    assert epd_default_channels({"Electron_Bins_Low_Energy": range(4)}, "Electron") == [0, 1, 2, 3]
    # overlap rule: STEP e 4-60 keV vs EPT e 30-500 keV, HET from 450 keV
    bins = {
        "step": ([0.004, 0.01, 0.02, 0.04], [0.006, 0.01, 0.02, 0.02]),
        "ept": ([0.03, 0.05, 0.1, 0.4], [0.02, 0.05, 0.3, 0.1]),
        "het": ([0.45, 1.0], [0.55, 1.0]),
    }
    assert epd_overlap_channels(bins, "step") == {"step": [0, 1, 2, 3], "ept": [1, 2, 3], "het": [0, 1]}
    assert epd_overlap_channels(bins, "ept") == {"ept": [0, 1, 2, 3], "step": [0, 1, 2], "het": [0, 1]}
    assert epd_overlap_channels(bins, "both") == {"step": [0, 1, 2, 3], "ept": [0, 1, 2, 3], "het": [0, 1]}
    vals, text = epd_kev_ticks("Electron", (1.0, 8.5))
    assert text[:3] == ["5", "10", "20"] and np.all(np.diff(vals) < 0), (vals, text)
    print("plotting self-check ok")
