"""Shared constants for the Dash app: default plot preferences, dropdown
options, cache paths and session_store key names. See the migration plan
(refactored-moseying-twilight.md) for how these map onto the original
PyQt5 dialogs.
"""
import os

EPD_CACHE_DIR = os.environ.get(
    "SOLOLAB_EPD_CACHE_DIR",
    os.path.join(os.path.dirname(__file__), ".epd_cache"),
)

INSTRUMENT_ORDER = ["stix", "hfr", "tnr", "epd"]

STIX_POLL_OPTIONS = ["mean", "median", "min", "max", "P_25", "P_75"]
STIX_POLL_DEFAULT = "mean"

RPW_POLL_OPTIONS = ["max", "mean", "median", "min", "P_25", "P_75"]
RPW_POLL_DEFAULT = "median"

EPD_POLL_OPTIONS = STIX_POLL_OPTIONS
EPD_POLL_DEFAULT = "mean"

EPD_RESAMPLE_OPTIONS = ["30sec", "1min", "2min", "5min", "10min"]
EPD_RESAMPLE_DEFAULT = "1min"
# Values are solo_epd_loader's key prefixes ("Ion_Flux", "Ion_Bins_Text"...) -
# EPT has no "Proton_*" keys, so "Proton" as a value broke every EPD proton plot.
EPD_PARTICLE_OPTIONS = [{"label": "Electron", "value": "Electron"}, {"label": "Proton", "value": "Ion"}]
# Sensors solo_epd_loader (0.4.x) can read; SIS isn't supported by it, so it isn't offered.
# utils.load_epd maps HET's "H_*" and STEP's Magnet/Electron_Avg keys onto the EPT names above.
EPD_SENSOR_OPTIONS = [{"label": "STEP", "value": "step"}, {"label": "EPT", "value": "ept"}, {"label": "HET", "value": "het"}]  # low to high energy
EPD_SENSOR_HELP = "EPT: e 0.03-0.5 MeV, p 0.05-6 MeV. HET: e 0.45-19 MeV, p 7-105 MeV. STEP: e 4-63 keV, ions 6-68 keV; before 2021-10-22 e 4-81, ions 6-87 keV (one telescope)."
EPD_VIEWING_OPTIONS = ["sun", "asun", "north", "south"]  # EPT/HET telescopes; STEP has a single one
EPD_PLOT_TYPE_OPTIONS = ["time profiles", "spectrogram"]
# who keeps an energy range two sensors share in a combined spectrogram (plotting.EPD_OVERLAP_PRIORITY)
EPD_OVERLAP_OPTIONS = [{"label": "Prefer STEP", "value": "step"}, {"label": "Prefer EPT", "value": "ept"}, {"label": "Show both", "value": "both"}]

PLOT_TYPE_OPTIONS = ["spectrogram", "time profiles", "overlay"]
RPW_OVERLAP_OPTIONS = ["Only TNR", "Only HFR", "Both"]

# "em" (stixpy.imaging.em.em) is deliberately excluded: verified against a
# real stixpy 0.3.0 install that it has its own separate, unrelated bug
# (idx defaulting is inverted - `if idx is not None: idx = [...]` instead of
# `if idx is None`, stixpy/imaging/em.py) on top of an unclear countrates
# input shape - see sololab/stix_imaging.py's module docstring.
STIX_IMAGING_ALGORITHMS = ["backprojection", "clean", "mem_ge"]
STIX_IMAGING_ALGORITHM_DEFAULT = "backprojection"

# Fixed preview channels/frequencies used by the import-dialog "Plot Preview"
# buttons (independent of the Plot Preferences selections) - matches the
# hardcoded values in the original PyQt5 dialogs.
RPW_HFR_PREVIEW_FREQS = [500, 3500, 13000]
RPW_TNR_PREVIEW_FREQS = [50, 100, 400]

DEFAULT_PLOT_PREFS = {
    "stix": {
        "type": "spectrogram",
        "logy": False,
        "logy_countrate": False,
        "logy_energy_overlay": False,
        "logy_countrate_overlay": False,
        "logz": True,
        "energy_ranges": [[4, 12], [16, 28]],
        "energy_range_enabled": False,
        "energy_range": [4, 28],
        "smoothing_points": 1,
    },
    "rpw": {
        "type": "spectrogram",
        "logy": False,
        "logy_intensity": False,
        "logy_frequency_overlay": False,
        "logy_intensity_overlay": False,
        "logz": True,
        "invert_y": True,
        "overlay": "Both",
        "freq_range_enabled": False,
        "freq_min": 100.0,
        "freq_max": 8000.0,
        "smoothing_points": 1,
        "selected_frequencies": [],
    },
    "epd": {
        "type": "time profiles",
        "logy": False,
        "inverse_speed": False,
        "selected_channels": {},  # {sensor: [bins]}; empty = plotting.epd_default_channels
        "sensors": [],  # empty = every loaded sensor
        "overlap": "step",
    },
    "combined": {
        "display_instruments": [],
        # Top-to-bottom default: EPD top, then TNR, HFR, STIX at the bottom.
        "panel_order": ["epd", "tnr", "hfr", "stix"],
        "date_range_enabled": False,
        "linewidth": 1.5,
        "fontsize": 6,
    },
}

DEFAULT_INSTRUMENT_STATUS = {
    "stix": {"loaded": False, "pixel_data": False},
    "rpw_hfr": {"loaded": False},
    "rpw_tnr": {"loaded": False},
    "epd": {"loaded": False},
}

# session_store key name helpers -------------------------------------------------


def rpw_key(data_type, suffix):
    """data_type in {'hfr','tnr'} -> e.g. rpw_key('hfr','psd_final') == 'rpw_hfr_psd_final'."""
    return f"rpw_{data_type}_{suffix}"


def epd_key(sensor, suffix):
    """Per-sensor EPD session key: epd_key('step', 'electrons_final') == 'epd_step_electrons_final'.
    The plotted sensor(s) are listed in epd_meta["sensors"] ("sensor" = the first one)."""
    return f"epd_{sensor}_{suffix}"
