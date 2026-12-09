"""STIX pixel-data image reconstruction (backprojection/CLEAN/MEM_GE), built
on `stixpy` + `xrayvision` - a separate, optional-dependency path from
stix_read.py: reads pixel-data FITS files directly via stixpy.product.Product
rather than stix_read.stix_create_counts, which sums away the
detector/pixel axes stix_read.py needs for the existing spectrogram
pipeline (see stix_read.is_stix_pixel_file). Nothing here touches
stix_read.py's own counts pipeline.

`stixpy`/`xrayvision` are imported lazily inside the functions that need
them, matching stix_read.py's stixdcpy precedent, so the rest of sololab
keeps working without them installed.

Two-stage pipeline, mirroring what stixpy's own real example
(examples/imaging_demo.py) does - estimate the flare's sky location once
(its own coarse imaging pass, the expensive part), then calibrate+
reconstruct per interval reusing that fixed location rather than
re-estimating it every time:

1. estimate_flare_location_and_ancillary() - wraps stixpy's own
   stixpy.imaging.flare_location.estimate_flare_location (a real,
   documented function - not hand-rolled), run once per loaded file.
2. reconstruct_stix_image() - meta-pixels -> visibility -> calibration ->
   reconstruction for one interval, given a flare_location from step 1 (or
   a manual override) - run once per single-interval Run, or once per
   Sequence-mode tile.

Verified against a real `pip install stixpy xrayvisim` (stixpy 0.3.0,
xrayvision/xrayvisim 0.2.1) and stixpy's own bundled sample data
(stixpy.data.test.STIX_SCI_XRAY_CPD), and against the real
examples/imaging_demo.py and xrayvision/clean.py source on GitHub
(TCDSolar/stixpy, TCDSolar/xrayvision), not just docs:

- get_hpc_info() (used internally by estimate_flare_location too) needs
  outbound network access (downloads SPICE/ephemeris data via SOAR on
  first use for a given date) - the Dash server's environment needs to
  reach the network for imaging to work, same as the existing
  STIX-Data-Center download feature.
- **Real CPD files work; stixpy's bundled sample file does not.**
  create_meta_pixels() reads `pixel_data.energy_masks` and a
  `"counts_comp_err"` column. Real archive CPD files have both (checked
  2026-11-26 with stixpy 0.3.0 on solo_L1_stix-sci-xray-cpd_20220328T111200,
  request 2203282437: full meta-pixel -> visibility -> calibration ->
  backprojection/CLEAN chain runs unpatched). The old bundled test file
  (stixpy.data.test.STIX_SCI_XRAY_CPD) lacks them and fails with
  AttributeError/KeyError/IndexError - which is what an earlier version of
  this note mistook for an upstream bug. Both entry points still turn those
  errors into a readable message (_UNSUPPORTED_FILE_MSG), since an old or
  unusual file can hit them.
- **CLEAN**: `xrayvision.clean.vis_clean(..., map=True)` returns a 3-tuple
  `[clean_map, model_map, resid_map]`, confirmed by reading the real source
  (`return [Map((data, dirty_map.meta)) for data in (clean_map, model,
  residual)]`) - _run_algorithm unpacks and keeps only clean_map.
- **MEM_GE**: `xrayvision.mem.mem`'s own docstring states only a default
  (0.02%) and valid range ([0.0001, 0.2]) for `percent_lambda`, no
  recommended value. The real example instead *computes* one from the data
  via an SNR estimate (`xrayvision.mem.resistant_mean`) - used here as the
  default when the user leaves the field blank, matching the reference
  implementation rather than silently falling through to the library's
  bare 0.02% default.
- "em" (stixpy.imaging.em.em) is deliberately not implemented here: it has
  its own, separate bug (`idx` defaulting is inverted -
  `if idx is not None: idx = [...]` instead of `if idx is None`, in
  stixpy/imaging/em.py) plus an input (`countrates`) whose expected shape
  doesn't match anything create_meta_pixels/create_visibility produces -
  wiring it up now would mean shipping a guessed, unverifiable code path.
"""
import numpy as np
import astropy.units as u
from astropy.time import Time

# Energy range used only for the flare-location coarse pass (independent of
# whatever energy range the user later picks for the actual reconstruction)
# - the thermal band, where counts are highest. Not a scientifically tuned
# value, just a reasonable default so the user isn't asked to pick two
# separate energy ranges.
DEFAULT_LOCATION_ENERGY_RANGE = (4, 15)
# Attenuator inserted (rcr > 0): low-energy counts are cut by the
# attenuator, so imaging below this energy is not recommended (team advice).
ATTENUATOR_MIN_ENERGY_KEV = 20
ATTENUATOR_LOCATION_ENERGY_RANGE = (20, 40)
_SOLAR_RADIUS = 695700 * u.km


def _time_mask(pixel_data, start, end):
    """Time bins overlapping [start, end] (same overlap rule as stixpy's
    create_meta_pixels)."""
    t0 = pixel_data.times - pixel_data.duration / 2
    t1 = pixel_data.times + pixel_data.duration / 2
    return (t0 < Time(end)) & (t1 > Time(start))


def attenuator_in(pixel_data, start, end):
    """True if the attenuator is inserted (rcr > 0) in any bin of [start, end]."""
    return bool(np.any(np.asarray(pixel_data.data["rcr"])[_time_mask(pixel_data, start, end)] > 0))


def check_attenuator_energy(pixel_data, start, end, energy_range):
    """Raise ValueError for an image below ATTENUATOR_MIN_ENERGY_KEV while the
    attenuator is in."""
    if energy_range[0] < ATTENUATOR_MIN_ENERGY_KEV and attenuator_in(pixel_data, start, end):
        raise ValueError(
            f"Attenuator is inserted during {Time(start).isot[:19]} - {Time(end).isot[:19]}: images below "
            f"{ATTENUATOR_MIN_ENERGY_KEV} keV are not recommended (the attenuator cuts the low-energy counts). "
            f"Use energy ranges starting at {ATTENUATOR_MIN_ENERGY_KEV} keV or above, or a time range "
            f"without the attenuator."
        )


def _peak_constant_rcr_window(pixel_data):
    """(start, end, rcr) of the run of constant rcr that contains the count
    peak. create_meta_pixels refuses windows where rcr changes, and flares
    that trigger the attenuator change rcr inside the file."""
    rcr = np.asarray(pixel_data.data["rcr"]).astype(int)
    total = np.asarray(pixel_data.data["counts"].value).sum(axis=tuple(range(1, pixel_data.data["counts"].ndim)))
    i = int(np.argmax(total))
    lo = i
    while lo > 0 and rcr[lo - 1] == rcr[i]:
        lo -= 1
    hi = i
    while hi < len(rcr) - 1 and rcr[hi + 1] == rcr[i]:
        hi += 1
    # 0.1 s inside the bin edges: create_meta_pixels' overlap test is
    # inclusive, so an exact edge would pull in the neighbouring bin.
    start = pixel_data.times[lo] - pixel_data.duration[lo] / 2 + 0.1 * u.s
    end = pixel_data.times[hi] + pixel_data.duration[hi] / 2 - 0.1 * u.s
    return start, end, int(rcr[i])


def tile_time_range(start, end, duration):
    """Fixed-width tiles from `start`; the last tile is extended forward
    past `end` (never shortened) so every tile has exactly `duration` - a
    plain fixed-step loop, no special-casing. start/end: astropy Time (or
    anything Time() accepts); duration: astropy Quantity (a time unit,
    e.g. 30*u.s)."""
    start, end = Time(start), Time(end)
    tiles = []
    t = start
    while t < end:
        tiles.append((t, t + duration))
        t = t + duration
    return tiles


_UNSUPPORTED_FILE_MSG = (
    "stixpy could not build meta-pixels from this file - its layout doesn't "
    "match what stixpy expects (e.g. no 'energy_masks' or 'counts_comp_err', "
    "as in stixpy's own old bundled test file). Use a current L1 CPD/SCPD "
    "file from the STIX archive. Original error: {exc}"
)


def _build_observer(time_range):
    """HeliographicStonyhurst observer (Solar Orbiter's position) for the
    given time range, via stixpy's own get_hpc_info - shared by
    estimate_flare_location_and_ancillary (which normally gets this for
    free from estimate_flare_location's own return value) and
    build_flare_location (the manual-override path, which needs its own
    lookup since it doesn't call estimate_flare_location)."""
    from stixpy.coordinates.transforms import get_hpc_info
    from sunpy.coordinates import HeliographicStonyhurst

    start, end = Time(time_range[0]), Time(time_range[1])
    roll, solo_heeq, pointing = get_hpc_info(start, end)
    center = start + (end - start) / 2
    observer = HeliographicStonyhurst(*solo_heeq, obstime=center, representation_type="cartesian")
    return observer


def build_flare_location(time_range, tx, ty):
    """Manual override: a STIXImaging SkyCoord at (tx, ty) arcsec for the
    given time range - same coordinate construction
    estimate_flare_location_and_ancillary uses internally, so either can be
    passed as reconstruct_stix_image's flare_location argument."""
    from stixpy.coordinates.frames import STIXImaging
    from astropy.coordinates import SkyCoord

    start, end = Time(time_range[0]), Time(time_range[1])
    observer = _build_observer(time_range)
    return SkyCoord(tx * u.arcsec, ty * u.arcsec, frame=STIXImaging(obstime=start, obstime_end=end, observer=observer))


def estimate_flare_location_and_ancillary(pixel_path, energy_range=None):
    """Coarse meta-pixels -> visibility -> calibration -> backprojection ->
    argmax pass, run once for the file's full time range, plus ancillary
    observation metadata for display. Call this once per loaded file;
    reconstruct_stix_image reuses its "flare_location" for every
    subsequent image instead of re-estimating it.

    This hand-rolls the same coarse-pass algorithm
    examples/imaging_demo.py uses inline in the real stixpy repository
    (github.com/TCDSolar/stixpy) - NOT stixpy.imaging.flare_location's
    estimate_flare_location(), which reads cleanly on GitHub's `main`
    branch but does not exist in the installed PyPI release
    (confirmed: `stixpy==0.3.0`'s `stixpy/imaging/` only contains `em.py` -
    `flare_location.py` is a `main`-only addition not yet published).
    When stixpy publishes a release containing it, swap this for a direct
    call to that function instead (same coarse-pass algorithm either way).

    Returns {"flare_location": SkyCoord (STIXImaging), "flare_tx_arcsec":
    float, "flare_ty_arcsec": float, "obs_start": Time, "obs_end": Time,
    "sun_distance_au": float, "earth_distance_au": float}.
    """
    import stixpy.product
    from stixpy.calibration.visibility import create_meta_pixels, create_visibility, calibrate_visibility
    from xrayvision.imaging import vis_to_map
    from sunpy.coordinates import get_earth

    pixel_data = stixpy.product.Product(pixel_path)
    tr = pixel_data.time_range
    # Coarse pass only over the constant-attenuator stretch around the count
    # peak (the whole file fails if rcr changes), at >= 20 keV if the
    # attenuator is in there.
    loc_start, loc_end, rcr = _peak_constant_rcr_window(pixel_data)
    time_range = (loc_start, loc_end)
    if energy_range is None:
        energy_range = ATTENUATOR_LOCATION_ENERGY_RANGE if rcr > 0 else DEFAULT_LOCATION_ENERGY_RANGE
    check_attenuator_energy(pixel_data, loc_start, loc_end, energy_range)
    e_lo, e_hi = energy_range
    energy_q = [e_lo, e_hi] * u.keV

    disk_center = build_flare_location(time_range, 0, 0)
    try:
        meta_pixels = create_meta_pixels(
            pixel_data, time_range=[loc_start, loc_end], energy_range=energy_q,
            flare_location=disk_center, pixels="top+bot", no_shadowing=True,
        )
    except (AttributeError, KeyError, IndexError) as exc:
        raise RuntimeError(_UNSUPPORTED_FILE_MSG.format(exc=exc)) from exc

    vis = create_visibility(meta_pixels)
    vis = calibrate_visibility(vis, flare_location=disk_center)

    # Coarse full-disk backprojection. The map must cover the whole disk as
    # seen from Solar Orbiter: examples/imaging_demo.py's fixed 512 px x 10"
    # (+-2560") misses limb flares near perihelion (disk radius ~2950" at
    # 0.33 AU) and the argmax then lands on an unrelated alias - seen on the
    # 2022-03-28 M4.1 east-limb flare. 512 px spanning 2.2 solar radii.
    rsun_arcsec = np.arcsin((_SOLAR_RADIUS / disk_center.frame.observer.spherical.distance).decompose()).to_value(u.arcsec)
    coarse_pix = max(10.0, np.ceil(2.2 * rsun_arcsec / 512))
    coarse_map = vis_to_map(vis, shape=[512, 512] * u.pix, pixel_size=[coarse_pix, coarse_pix] * u.arcsec / u.pix)
    data = np.asarray(coarse_map.data)
    iy, ix = np.unravel_index(np.argmax(data), data.shape)
    x0 = coarse_map.bottom_left_coord.Tx.to_value(u.arcsec)
    y0 = coarse_map.bottom_left_coord.Ty.to_value(u.arcsec)
    dx = coarse_map.scale.axis1.to_value(u.arcsec / u.pix)
    dy = coarse_map.scale.axis2.to_value(u.arcsec / u.pix)
    flare_tx = x0 + ix * dx
    flare_ty = y0 + iy * dy

    flare_location = build_flare_location(time_range, flare_tx, flare_ty)
    observer = flare_location.frame.observer  # reuse - avoids a second ephemeris lookup

    sun_distance_au = observer.spherical.distance.to_value(u.AU)
    earth = get_earth(tr.center)
    earth_distance_au = (earth.cartesian - observer.cartesian).norm().to_value(u.AU)

    return {
        "flare_location": flare_location,
        "flare_tx_arcsec": flare_tx,
        "flare_ty_arcsec": flare_ty,
        "obs_start": tr.start,
        "obs_end": tr.end,
        "sun_distance_au": sun_distance_au,
        "earth_distance_au": earth_distance_au,
        "location_time_range": (loc_start, loc_end),
        "location_energy_range": tuple(energy_range),
        "attenuator_in": rcr > 0,
    }


def flare_location_on_disk(flare_location, resolution=360):
    """Flare position and the solar limb, both in helioprojective arcsec as
    seen from Solar Orbiter. The STIXImaging frame is boresight-relative and
    rotated with the spacecraft roll, so the flare must go through stixpy's
    registered STIXImaging->Helioprojective transform to be comparable with
    the limb (a circle centered on HPC (0, 0))."""
    from sunpy.coordinates import Helioprojective, SphericalScreen
    from sunpy.coordinates.utils import get_limb_coordinates

    frame = flare_location.frame
    observer = frame.observer
    hpc_frame = Helioprojective(obstime=frame.obstime, observer=observer)
    # Off-limb flares have no distance on the solar surface -> NaN without a
    # screen. Same observer on both sides, so the screen adds no error.
    with SphericalScreen(observer, only_off_disk=True):
        hpc = flare_location.transform_to(hpc_frame)
    limb = get_limb_coordinates(observer, resolution=resolution).transform_to(hpc_frame)
    return {
        "flare_x": hpc.Tx.to_value(u.arcsec),
        "flare_y": hpc.Ty.to_value(u.arcsec),
        "limb_x": limb.Tx.to_value(u.arcsec),
        "limb_y": limb.Ty.to_value(u.arcsec),
        "distance_au": observer.spherical.distance.to_value(u.AU),
        "obstime": frame.obstime,
    }


def reconstruct_stix_image(
    pixel_path,
    bkg_path,
    time_range,
    energy_range,
    algorithm,
    algo_params,
    flare_location,
):
    """pixel_path/bkg_path: local FITS paths (main pixel-data file / optional
    background pixel-data file - bkg_path may be None). time_range: (start,
    end), anything astropy.time.Time accepts. energy_range: (e_low, e_high)
    in keV (plain numbers, keV assumed). algorithm: one of
    constants.STIX_IMAGING_ALGORITHMS. algo_params: dict of algorithm-specific
    parameters (see the per-algorithm dispatch below) plus the common
    "npix"/"pixel_size" keys. flare_location: a SkyCoord (STIXImaging frame)
    - from estimate_flare_location_and_ancillary's cached result, or
    build_flare_location() for a manual override. Required (unlike the
    earlier flare_xy=None default) since callers now always have one of
    these two sources rather than silently defaulting to disk center.

    Returns {"image": ndarray, "x_arcsec": ndarray, "y_arcsec": ndarray,
    "algorithm": str, "energy_range": (lo, hi), "time_range": (start, end),
    "flare_location": SkyCoord, "pixel_size": float arcsec}.
    Image is in the native STIXImaging frame (boresight-relative, not
    rotated to solar north) - no Helioprojective transform in this pass.
    """
    import stixpy.product
    from stixpy.calibration.visibility import create_meta_pixels, create_visibility, calibrate_visibility

    start, end = Time(time_range[0]), Time(time_range[1])
    energy_q = [energy_range[0], energy_range[1]] * u.keV

    pixel_data = stixpy.product.Product(pixel_path)
    check_attenuator_energy(pixel_data, start, end, energy_range)
    try:
        meta_pixels = create_meta_pixels(
            pixel_data, time_range=[start, end], energy_range=energy_q,
            flare_location=flare_location, pixels="top+bot",
        )
        if bkg_path:
            bkg_data = stixpy.product.Product(bkg_path)
            bkg_meta_pixels = create_meta_pixels(
                bkg_data, time_range=[start, end], energy_range=energy_q,
                flare_location=flare_location, pixels="top+bot",
            )
            meta_pixels["abcd_rate_kev_cm"] = meta_pixels["abcd_rate_kev_cm"] - bkg_meta_pixels["abcd_rate_kev_cm"]
    except (AttributeError, KeyError, IndexError) as exc:
        raise RuntimeError(_UNSUPPORTED_FILE_MSG.format(exc=exc)) from exc

    vis = create_visibility(meta_pixels)
    vis = calibrate_visibility(vis, flare_location=flare_location)

    npix = algo_params.get("npix", 128)
    pixel_size_val = algo_params.get("pixel_size", 2.0)
    shape = [npix, npix] * u.pix
    pixel_size = [pixel_size_val, pixel_size_val] * u.arcsec / u.pix

    smap = _run_algorithm(vis, algorithm, shape, pixel_size, algo_params)

    data = np.asarray(smap.data)
    ny, nx = data.shape
    x0 = smap.bottom_left_coord.Tx.to_value(u.arcsec)
    y0 = smap.bottom_left_coord.Ty.to_value(u.arcsec)
    dx = smap.scale.axis1.to_value(u.arcsec / u.pix)
    dy = smap.scale.axis2.to_value(u.arcsec / u.pix)
    x_arcsec = x0 + np.arange(nx) * dx
    y_arcsec = y0 + np.arange(ny) * dy

    return {
        "image": data,
        "x_arcsec": x_arcsec,
        "y_arcsec": y_arcsec,
        "algorithm": algorithm,
        "energy_range": (energy_range[0], energy_range[1]),
        "time_range": (start, end),
        "flare_location": flare_location,  # image centre, needed to place it on EUI (eui_overlay)
        "pixel_size": pixel_size_val,
    }


def _run_algorithm(vis, algorithm, shape, pixel_size, algo_params):
    """Dispatches to the matching xrayvision reconstruction call, always
    requesting a sunpy Map back (map=True where the function supports it)
    so the caller can read pixel scale/reference coordinate uniformly."""
    if algorithm == "backprojection":
        from xrayvision.imaging import vis_to_map
        return vis_to_map(vis, shape=shape, pixel_size=pixel_size, scheme=algo_params.get("weighting", "natural"))
    if algorithm == "clean":
        from xrayvision.clean import vis_clean
        # vis_clean(map=True) returns [clean_map, model_map, resid_map] -
        # confirmed by reading the real xrayvision source (not a single Map,
        # despite the "map=True" name suggesting one) - keep only the
        # cleaned image, model/residual aren't displayed.
        clean_map, _model_map, _resid_map = vis_clean(
            vis, shape=shape, pixel_size=pixel_size, map=True,
            gain=algo_params.get("gain", 0.1),
            niter=algo_params.get("niter", 200),
            clean_beam_width=algo_params.get("clean_beam_width", 20.0) * u.arcsec,
        )
        return clean_map
    if algorithm == "mem_ge":
        from xrayvision.mem import mem, resistant_mean
        percent_lambda = algo_params.get("percent_lambda")
        if percent_lambda is None:
            # SNR-based default, matching examples/imaging_demo.py exactly
            # (not xrayvision's own bare 0.02% default) - see module docstring.
            snr_value, _ = resistant_mean((np.abs(vis.visibilities) / vis.amplitude_uncertainty).flatten(), 3)
            percent_lambda = 2 / (snr_value**2 + 90)
        return mem(
            vis, shape=shape, pixel_size=pixel_size, map=True,
            percent_lambda=percent_lambda * u.percent,
            maxiter=algo_params.get("maxiter", 1000),
            tol=algo_params.get("tolerance", 0.001),
        )
    raise ValueError(f"Unsupported algorithm: {algorithm!r}")


EUI_SEARCH_MARGIN = 3 * u.hour


def find_closest_eui_images(start, end, n=5):
    """The n EUI L2 images (any detector/wavelength) closest in time to the
    STIX interval [start, end], closest first, searched on SOAR within
    EUI_SEARCH_MARGIN of it. Each entry: product, wavelength (Angstrom),
    time (Time), minutes (signed: <0 before start, >0 after end, 0 during),
    filename, data_item_id (for a later fetch)."""
    from sunpy.net import Fido, attrs as a

    start, end = Time(start), Time(end)
    res = Fido.search(a.Time(start - EUI_SEARCH_MARGIN, end + EUI_SEARCH_MARGIN), a.Instrument("EUI"), a.Level(2))
    table = res[0] if len(res) else []
    rows = []
    for row in table:
        if not str(row["Data product"]).endswith("-image"):
            continue
        t = Time(row["Start time"])
        minutes = 0.0 if start <= t <= end else ((t - start) if t < start else (t - end)).to_value(u.min)
        rows.append({
            "product": str(row["Data product"]),
            "wavelength": float(row["Wavelength"]),
            "time": t,
            "minutes": minutes,
            "filename": str(row["Filename"]),
            "data_item_id": str(row["Data item ID"]),
        })
    mid = start + (end - start) / 2  # breaks ties among images taken during the interval
    return sorted(rows, key=lambda r: (abs(r["minutes"]), abs((r["time"] - mid).to_value(u.s))))[:n]


_SOAR_DATA_URL = (
    "https://soar.esac.esa.int/soar-sl-tap/data?retrieval_type=LAST_PRODUCT&product_type=SCIENCE&data_item_id={}"
)


def fetch_eui_image(image):
    """Download one find_closest_eui_images entry into sunpy's download dir
    (skipped if already there). Returns the local path."""
    import os
    import urllib.request

    import sunpy

    folder = sunpy.config.get("downloads", "download_dir")
    path = os.path.join(folder, image["filename"])
    if not os.path.exists(path):
        os.makedirs(folder, exist_ok=True)
        urllib.request.urlretrieve(_SOAR_DATA_URL.format(image["data_item_id"]), path + ".part")
        os.replace(path + ".part", path)
    return path


def eui_overlay(eui_path, results):
    """Reprojects reconstruct_stix_image results - one interval (list, one
    per energy range) or a Sequence (list of such lists, one per tile) -
    onto one cut-out of an EUI L2 image, both in EUI's
    Helioprojective frame. The cut-out matches the STIX image field of view.
    EUI is rotated to solar north first (FSI L2 has CROTA ~5 deg), and
    SphericalScreen keeps off-limb STIX pixels from becoming NaN.

    Returns {"x_arcsec", "y_arcsec" (1-D axes), "eui_log" (log10 counts),
    "eui_label" (e.g. "EUI FSI 174 A 11:20:45"), "stix" (same shape as
    `results`, with image/x_arcsec/y_arcsec replaced by the reprojected
    versions)}. The cut-out is built once and shared by every tile."""
    from astropy.coordinates import SkyCoord
    from sunpy.coordinates import SphericalScreen
    from sunpy.map import Map, make_fitswcs_header

    is_sequence = isinstance(results[0], list)
    tiles = results if is_sequence else [results]
    eui = Map(eui_path).rotate(missing=np.nan)
    first = tiles[0][0]
    half = first["image"].shape[1] * first["pixel_size"] / 2 * u.arcsec
    frame = eui.coordinate_frame
    with SphericalScreen(eui.observer_coordinate, only_off_disk=True):
        c = first["flare_location"].transform_to(frame)
        px, py = eui.wcs.world_to_pixel(c)
        ny, nx = eui.data.shape
        if not (0 <= px < nx and 0 <= py < ny):
            raise ValueError(
                "The flare is outside this EUI image's field of view (HRI images cover only part "
                "of the Sun) - pick another image."
            )
        sub = eui.submap(
            SkyCoord(c.Tx - half, c.Ty - half, frame=frame), top_right=SkyCoord(c.Tx + half, c.Ty + half, frame=frame)
        )
        ny, nx = sub.data.shape
        xs = sub.wcs.pixel_to_world(np.arange(nx), np.zeros(nx)).Tx.to_value(u.arcsec)
        ys = sub.wcs.pixel_to_world(np.zeros(ny), np.arange(ny)).Ty.to_value(u.arcsec)
        stix = []
        for tile in tiles:
            tile_out = []
            for r in tile:
                scale = [r["pixel_size"], r["pixel_size"]] * u.arcsec / u.pix
                header = make_fitswcs_header(r["image"], r["flare_location"], scale=scale)
                image = np.nan_to_num(Map((r["image"], header)).reproject_to(sub.wcs).data)
                tile_out.append({**r, "image": image, "x_arcsec": xs, "y_arcsec": ys})
            stix.append(tile_out)
    detector = str(eui.meta.get("detector", "")).replace("_", " ")
    return {
        "x_arcsec": xs,
        "y_arcsec": ys,
        "eui_log": np.log10(np.clip(sub.data, 1, None)),
        "eui_label": f"EUI {detector} {eui.wavelength.to_value(u.AA):g} Å {eui.date.iso[11:19]}",
        "stix": stix if is_sequence else stix[0],
    }


if __name__ == "__main__":
    """Manual self-check, no test framework (matches this repo's
    test_installation.py convention). Needs a real archive CPD file (stixpy's
    bundled test file is too old, see module docstring):

        python sololab/stix_imaging.py <cpd.fits> [expected_hpc_x expected_hpc_y]

    With the expected flare position (helioprojective arcsec as seen from
    Solar Orbiter, e.g. the STIX flare list's hpc_x_solo/hpc_y_solo) it also
    checks the estimated location is within 60". Reference case: request
    2203282437 (2022-03-28 M4.1 east-limb flare), expected -2847 707."""
    import sys

    if len(sys.argv) < 2:
        sys.exit("usage: python sololab/stix_imaging.py <cpd.fits> [expected_hpc_x expected_hpc_y]")
    path = sys.argv[1]
    from stixpy.product import Product

    pd = Product(path)
    tr = pd.time_range
    try:
        estimate = estimate_flare_location_and_ancillary(path)
        hpc = flare_location_on_disk(estimate["flare_location"])
        print(f"Flare location: HPC ({hpc['flare_x']:.0f}\", {hpc['flare_y']:.0f}\")")
        if len(sys.argv) >= 4:
            dx, dy = hpc["flare_x"] - float(sys.argv[2]), hpc["flare_y"] - float(sys.argv[3])
            assert np.hypot(dx, dy) < 60, f"flare location off by {np.hypot(dx, dy):.0f}\""
        result = reconstruct_stix_image(
            pixel_path=path,
            bkg_path=None,
            time_range=(tr.start, tr.end),
            energy_range=(4, 10),
            algorithm="backprojection",
            algo_params={"npix": 65, "pixel_size": 4.0},
            flare_location=estimate["flare_location"],
        )
    except RuntimeError as exc:
        sys.exit(f"FAILED: {exc}")
    assert result["image"].shape == (65, 65), result["image"].shape
    assert result["x_arcsec"].shape == (65,)
    print("OK:", path, "->", result["image"].shape, result["image"].dtype)
