from .values import *
import os
import re
import shutil
import urllib.request
import urllib.error
import numpy as np
import math
from datetime import datetime,time,timedelta
## ASTROPY
from astropy.io import fits
from astropy.time.core import Time, TimeDelta
from astropy.table import Table, vstack, hstack
import astropy.units as u
import cdflib


def _cdf_epoch_to_datetime(raw_epoch):
    """Convert a raw CDF epoch array (CDF_EPOCH/CDF_EPOCH16/CDF_TIME_TT2000)
    read via cdflib.varget() into an array of python datetime objects.

    This mirrors what spacepy.pycdf did automatically on indexing, so all
    downstream code (which expects datetime objects with .year / .seconds
    on timedelta subtraction, etc.) keeps working unchanged.
    """
    raw_epoch = np.asarray(raw_epoch)
    if raw_epoch.size == 0:
        return raw_epoch
    return np.array(cdflib.cdfepoch.to_datetime(raw_epoch), dtype=object)


def _parse_date(value, fmt=std_date_fmt):
    if isinstance(value, datetime):
        return value
    if isinstance(value, np.datetime64):
        return value.astype("datetime64[us]")
    if isinstance(value, str):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
        for alt_fmt in (numeric_date_fmt, simple_date_fmt):
            try:
                return datetime.strptime(value, alt_fmt)
            except ValueError:
                continue
    raise ValueError(f"time data '{value}' does not match format '{fmt}'")

def _coerce_time_data(time_data):
    arr = np.asarray(time_data)
    if np.issubdtype(arr.dtype, np.datetime64):
        return arr
    if arr.dtype == object:
        try:
            return arr.astype("datetime64[us]")
        except (TypeError, ValueError):
            return arr
    if np.issubdtype(arr.dtype, np.number):
        try:
            return np.array(cdflib.cdfepoch.to_datetime(arr), dtype="datetime64[us]")
        except Exception:
            return arr.astype("datetime64[s]")
    return arr

# --- RPW L3 CDAWeb download (HFR/TNR, one file per day) --------------------
#
# cdaweb.gsfc.nasa.gov serves daily RPW-HFR/TNR L3 CDF files under a plain
# Apache directory listing (one folder per year, no API/auth needed), e.g.:
#   .../l3/hfr-surv-flux/2025/solo_l3_rpw-hfr-surv-flux_20250114_v02.cdf
#   .../l3/tnr-surv-flux/2021/solo_l3_rpw-tnr-surv-flux_20210111_v02.cdf
# so "which dates are available" and "download this date" are both answered
# by parsing that listing - the version suffix (v01/v02/...) varies over
# time and can't be guessed, so it's always read off the listing rather than
# hardcoded.

RPW_CDAWEB_L3_TYPES = {"hfr": "hfr-surv-flux", "tnr": "tnr-surv-flux"}
RPW_CDAWEB_BASE_URL = "https://cdaweb.gsfc.nasa.gov/sp_phys/data/solar-orbiter/rpw/science/l3"
_RPW_CDAWEB_FILENAME_RE = re.compile(r'href="(solo_l3_rpw-(hfr|tnr)-surv-flux_(\d{8})_v\d+\.cdf)"')


def _parse_calendar_date(value):
    """Coerce value to a datetime at midnight (date-only - RPW L3 files are
    daily). Accepts a datetime/date, or a 'YYYY-MM-DD'/'YYYYMMDD' string."""
    if isinstance(value, datetime):
        return datetime(value.year, value.month, value.day)
    if hasattr(value, "year") and hasattr(value, "month") and hasattr(value, "day"):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, str):
        try:
            return datetime.strptime(value.replace("-", ""), "%Y%m%d")
        except ValueError:
            pass
    raise ValueError(f"Cannot interpret {value!r} as a calendar date")


def rpw_cdaweb_list_available_dates(data_type, year):
    """List RPW-HFR/TNR L3 CDF files published on CDAWeb for a given year.

    data_type: "hfr" or "tnr". Returns a dict {datetime (day, no time):
    filename}, so a caller (e.g. a UI date picker) can restrict selection to
    dates that actually exist instead of guessing. Empty dict if that year
    has no data folder on the server (e.g. before the mission or too far in
    the future) - not an error.
    """
    if data_type not in RPW_CDAWEB_L3_TYPES:
        raise ValueError(f"data_type must be one of {list(RPW_CDAWEB_L3_TYPES)}, got {data_type!r}")

    url = f"{RPW_CDAWEB_BASE_URL}/{RPW_CDAWEB_L3_TYPES[data_type]}/{year}/"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "sololab"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {}
        raise

    out = {}
    for filename, ftype, yyyymmdd in _RPW_CDAWEB_FILENAME_RE.findall(html):
        if ftype == data_type:
            out[datetime.strptime(yyyymmdd, "%Y%m%d")] = filename
    return out


def rpw_download_cdaweb_file(date, data_type, download_dir):
    """Download one RPW-HFR/TNR L3 CDF file from CDAWeb for a single day.

    date: a datetime/date, or a 'YYYY-MM-DD'/'YYYYMMDD' string. data_type:
    "hfr" or "tnr". Returns the local file path. Raises FileNotFoundError
    (with a clear message) if no file is published for that exact date - RPW
    files are daily, so there is no "closest available date" fallback.
    """
    date = _parse_calendar_date(date)
    available = rpw_cdaweb_list_available_dates(data_type, date.year)
    filename = available.get(date)
    if filename is None:
        raise FileNotFoundError(
            f"No RPW-{data_type.upper()} L3 file available on CDAWeb for {date.strftime('%Y-%m-%d')}."
        )

    url = f"{RPW_CDAWEB_BASE_URL}/{RPW_CDAWEB_L3_TYPES[data_type]}/{date.year}/{filename}"
    os.makedirs(download_dir, exist_ok=True)
    dest_path = os.path.join(download_dir, filename)
    req = urllib.request.Request(url, headers={"User-Agent": "sololab"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest_path, "wb") as f:
        shutil.copyfileobj(resp, f)
    return dest_path


# --- RPW L3 SOAR download (primary; CDAWeb above is the fallback) ----------
#
# SOAR names the same files solo_L3_rpw-hfr-surv-flux_20250114_V02.cdf; they
# are saved under CDAWeb's lower-case name so downstream regexes/globs and
# rpw_source() keep working whichever server served the file.

_SOAR_TAP_URL = "https://soar.esac.esa.int/soar-sl-tap/tap/sync"
_SOAR_DATA_URL = "https://soar.esac.esa.int/soar-sl-tap/data?retrieval_type=LAST_PRODUCT&product_type=SCIENCE&data_item_id="


def _soar_cdaweb_name(soar_name):
    return re.sub(r"_V(\d+)\.cdf$", r"_v\1.cdf", soar_name.replace("solo_L3", "solo_l3"))


def rpw_soar_list_available_dates(data_type, year):
    """Same contract as rpw_cdaweb_list_available_dates, from SOAR's TAP."""
    import json
    import urllib.parse

    if data_type not in RPW_CDAWEB_L3_TYPES:
        raise ValueError(f"data_type must be one of {list(RPW_CDAWEB_L3_TYPES)}, got {data_type!r}")
    query = (
        f"select data_item_id from v_sc_data_item where descriptor='rpw-{RPW_CDAWEB_L3_TYPES[data_type]}' "
        f"and level='L3' and begin_time >= '{year}-01-01' and begin_time < '{year + 1}-01-01'"
    )
    params = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": query})
    with urllib.request.urlopen(f"{_SOAR_TAP_URL}?{params}", timeout=30) as resp:
        rows = json.load(resp)["data"]
    out = {}
    for (item,) in rows:  # solo_L3_rpw-hfr-surv-flux_20250114
        out[datetime.strptime(item[-8:], "%Y%m%d")] = _soar_cdaweb_name(item) + ".cdf"
    return out


def rpw_soar_download_file(date, data_type, download_dir):
    """Same contract as rpw_download_cdaweb_file, from SOAR."""
    date = _parse_calendar_date(date)
    if data_type not in RPW_CDAWEB_L3_TYPES:
        raise ValueError(f"data_type must be one of {list(RPW_CDAWEB_L3_TYPES)}, got {data_type!r}")
    item = f"solo_L3_rpw-{RPW_CDAWEB_L3_TYPES[data_type]}_{date:%Y%m%d}"
    try:
        resp = urllib.request.urlopen(_SOAR_DATA_URL + item, timeout=120)
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 404):
            raise FileNotFoundError(f"No RPW-{data_type.upper()} L3 file on SOAR for {date:%Y-%m-%d}.") from exc
        raise
    with resp:
        m = re.search(r'filename="?([^";]+)', resp.headers.get("Content-Disposition", ""))
        if not m:  # SOAR answers 200 with an empty/error body for unknown items
            raise FileNotFoundError(f"No RPW-{data_type.upper()} L3 file on SOAR for {date:%Y-%m-%d}.")
        os.makedirs(download_dir, exist_ok=True)
        dest_path = os.path.join(download_dir, _soar_cdaweb_name(m.group(1)))
        with open(dest_path + ".part", "wb") as f:
            shutil.copyfileobj(resp, f)
    os.replace(dest_path + ".part", dest_path)
    return dest_path


def rpw_list_available_dates(data_type, year):
    """SOAR first; CDAWeb if SOAR is unreachable or lists nothing."""
    try:
        out = rpw_soar_list_available_dates(data_type, year)
        if out:
            return out
    except (OSError, ValueError, KeyError):  # network errors are OSErrors; bad JSON -> ValueError
        pass
    return rpw_cdaweb_list_available_dates(data_type, year)


def rpw_download_file(date, data_type, download_dir):
    """SOAR first; CDAWeb if SOAR fails or doesn't have the day."""
    try:
        return rpw_soar_download_file(date, data_type, download_dir)
    except OSError:  # FileNotFoundError, URLError, HTTPError, resets are all OSErrors
        return rpw_download_cdaweb_file(date, data_type, download_dir)


def rpw_read_tnr_cdf(filepath, sensor=4, start_index=0, end_index=-99, data_index=0):

    data_L2 = cdflib.CDF(filepath)

    band_freq = data_L2.varget('TNR_BAND_FREQ')
    freq_tnr1 = np.append(band_freq[0, :], band_freq[1, :])
    freq_tnr2 = np.append(band_freq[2, :], band_freq[3, :])
    freq_tnr = np.append(freq_tnr1, freq_tnr2)
    freq_tnr = freq_tnr / 1000.0  # frequency in kHz
    nn = np.size(data_L2.varget('Epoch'))
    if end_index == -99:
        end_index = nn
    epochdata = _cdf_epoch_to_datetime(
        data_L2.varget('Epoch')[start_index:end_index]
    )
    sensor_config = np.transpose(
        data_L2.varget('SENSOR_CONFIG')[start_index:end_index, :]
    )
    auto1_data = np.transpose(data_L2.varget('AUTO1')[start_index:end_index, :])
    auto2_data = np.transpose(data_L2.varget('AUTO2')[start_index:end_index, :])
    sweep_num = data_L2.varget('SWEEP_NUM')[start_index:end_index]
    bande = data_L2.varget('TNR_BAND')[start_index:end_index]
    if sensor == 7:
        auto1_data = np.transpose(
            data_L2.varget('MAGNETIC_SPECTRAL_POWER1')[start_index:end_index, :]
        )
        auto2_data = np.transpose(
            data_L2.varget('MAGNETIC_SPECTRAL_POWER2')[start_index:end_index, :]
        )
    puntical = (data_L2.varget('FRONT_END')[start_index:end_index] == 1).nonzero()
    epochdata = epochdata[puntical[0]]
    sensor_config = sensor_config[:, puntical[0]]
    auto1_data = auto1_data[:, puntical[0]]
    auto2_data = auto2_data[:, puntical[0]]
    sweep_numo = sweep_num[puntical[0]]
    bande = bande[puntical[0]]
    sweep_num = sweep_numo
    timet=epochdata
    #deltasw = sweep_numo[ 1:: ] - sweep_numo[ 0:np.size ( sweep_numo ) - 1 ]
    deltasw = abs (np.double(sweep_numo[ 1::]) - np.double(sweep_numo[ 0:np.size(sweep_numo)-1 ]))
    xdeltasw = np.where ( deltasw > rpw_sweep_reset_threshold )
    xdsw = np.size ( xdeltasw )
    if xdsw > 0:
        xdeltasw = np.append ( xdeltasw, np.size ( sweep_numo ) - 1 )
        nxdeltasw = np.size ( xdeltasw )
        for inswn in range ( 0, nxdeltasw - 1 ):
            #sweep_num[ xdeltasw[ inswn ] + 1:xdeltasw[ inswn + 1 ] ] = sweep_num[
            #                                                           xdeltasw[ inswn ] + 1:xdeltasw[ inswn + 1 ] ] + \
            #                                                           sweep_num[ xdeltasw[ inswn ] ]
            sweep_num[ xdeltasw[ inswn ] + 1:xdeltasw[ inswn + 1 ] + 1 ] = sweep_num[
                                                                           xdeltasw[ inswn ] + 1:xdeltasw[
                                                                                                     inswn + 1 ] + 1 ] + \
                                                                           sweep_numo[ xdeltasw[ inswn ] ]
    sens0 = (sensor_config[0, :] == sensor).nonzero()[0]
    sens1 = (sensor_config[1, :] == sensor).nonzero()[0]
    psens0 = np.size(sens0)
    psens1 = np.size(sens1)

    if (np.size(sens0) > 0 and np.size(sens1) >0):
        auto_calib = np.hstack ((auto1_data[ :, sens0 ], auto2_data[:, sens1 ]))
        sens = np.append(sens0, sens1)
        timet_ici = np.append(timet[ sens0 ], timet[ sens1 ] )
    else:
        if (np.size(sens0) > 0):
            auto_calib = auto1_data[ :, sens0 ]
            sens = sens0
            timet_ici = timet[ sens0 ]
        if  (np.size(sens1) > 0):
            auto_calib = auto2_data[ :, sens1 ]
            sens = sens1
            timet_ici = timet[ sens1 ]
        if (np.size(sens0) == 0 and np.size(sens1) == 0):
            raise ValueError(
                f"rpw_read_tnr_cdf: no TNR data found for sensor {sensor} in {filepath}."
            )
    ord_time = np.argsort ( timet_ici )
    timerr = timet_ici[ ord_time ]
    sens = sens[ ord_time ]
    bandee = bande[ sens ]
    auto_calib=auto_calib[:,ord_time]
    maxsweep = max ( sweep_num[ sens ] )
    minsweep = min ( sweep_num[ sens ] )
    sweep_num = sweep_num[ sens ]
    V1 = np.zeros(128)
    V = np.zeros(128)
    time = 0.0
    sweepn_TNR = 0.0
    for ind_sweep in range ( minsweep, maxsweep + 1 ):
        ppunt = (sweep_num == ind_sweep).nonzero ()[ 0 ]
        xm = np.size ( ppunt )
        if xm > 0:
            for indband in range ( 0, xm ):
                V1[
                32
                * bandee[ ppunt[ indband ] ]: 32
                                              * bandee[ ppunt[ indband ] ]
                                              + 32
                ] = np.squeeze ( auto_calib[ :, [ ppunt[ indband ] ] ] )

        if np.sum ( V1 ) > 0.0:
            V = np.vstack ( (V, V1) )
            sweepn_TNR = np.append ( sweepn_TNR, sweep_num[  ppunt[ 0 ] ]  )
        V1 = np.zeros ( 128 )
        if xm > 0:
            time = np.append ( time, timerr[ min ( ppunt ) ] )
    V = np.transpose ( V[ 1::, : ] )
    time = time[ 1:: ]
    sweepn_TNR = sweepn_TNR[ 1:: ]
    return {
    'voltage': V,
    'time': time,
    'frequency': freq_tnr,
    'sweep': sweepn_TNR,
    'sensor': sensor,}

def rpw_read_hfr_cdf(filepath, sensor=9, start_index=0, end_index=-99, min_channels=rpw_hfr_min_channels):


    #import datetime

    l2_cdf_file = cdflib.CDF(filepath)

    frequency = l2_cdf_file.varget('FREQUENCY')  # / 1000.0  # frequency in MHz
    nn = np.size(l2_cdf_file.varget('Epoch'))
    if end_index == -99:
        end_index = nn
    frequency = frequency[start_index:end_index]
    epochdata = _cdf_epoch_to_datetime(
        l2_cdf_file.varget('Epoch')[start_index:end_index]
    )
    sensor_config = np.transpose(
        l2_cdf_file.varget('SENSOR_CONFIG')[start_index:end_index, :]
    )
    agc1_data = np.transpose(l2_cdf_file.varget('AGC1')[start_index:end_index])
    agc2_data = np.transpose(l2_cdf_file.varget('AGC2')[start_index:end_index])
    sweep_num = l2_cdf_file.varget('SWEEP_NUM')[start_index:end_index]
    cal_points = (
        l2_cdf_file.varget('FRONT_END')[start_index:end_index] == 1
    ).nonzero()
    frequency = frequency[ cal_points[ 0 ] ]
    epochdata = epochdata[ cal_points[ 0 ] ]
    sensor_config = sensor_config[ :, cal_points[ 0 ] ]
    agc1_data = agc1_data[ cal_points[ 0 ] ]
    agc2_data = agc2_data[ cal_points[ 0 ] ]
    sweep_numo = sweep_num[ cal_points[ 0 ] ]
    ssweep_num = sweep_numo
    timet = epochdata

    # deltasw = sweep_numo[ 1:: ] - sweep_numo[ 0:np.size ( sweep_numo ) - 1 ]
    deltasw = abs ( np.double ( sweep_numo[ 1:: ] ) - np.double ( sweep_numo[ 0:np.size ( sweep_numo ) - 1 ] ) )
    xdeltasw = np.where ( deltasw > rpw_sweep_reset_threshold )
    xdsw = np.size ( xdeltasw )
    if xdsw > 0:
        xdeltasw = np.append ( xdeltasw, np.size ( sweep_numo ) - 1 )
        nxdeltasw = np.size ( xdeltasw )
        for inswn in range ( 0, nxdeltasw - 1 ):
            # sweep_num[ xdeltasw[ inswn ] + 1:xdeltasw[ inswn + 1 ] ] = sweep_num[
            # xdeltasw[ inswn ] + 1:xdeltasw[ inswn + 1 ] ] + \
            # sweep_numo[ xdeltasw[ inswn ] ]
            sweep_num[ xdeltasw[ inswn ] + 1:xdeltasw[ inswn + 1 ] + 1 ] = sweep_num[
                                                                           xdeltasw[ inswn ] + 1:xdeltasw[
                                                                                                     inswn + 1 ] + 1 ] + \
                                                                           sweep_numo[ xdeltasw[ inswn ] ]
    sens0 = (sensor_config[ 0, : ] == sensor).nonzero ()[ 0 ]
    sens1 = (sensor_config[ 1, : ] == sensor).nonzero ()[ 0 ]
    print("  sensors: ",np.shape(sens0),np.shape(sens1))
    psens0 = np.size ( sens0 )
    psens1 = np.size ( sens1 )
    timet_ici=[]

    if (np.size ( sens0 ) > 0 and np.size ( sens1 ) > 0):
        agc = np.append ( np.squeeze ( agc1_data[ sens0 ] ), np.squeeze ( agc2_data[ sens1 ] ) )
        frequency = np.append ( np.squeeze ( frequency[ sens0 ] ), np.squeeze ( frequency[ sens1 ] ) )
        sens = np.append ( sens0, sens1 )
        timet_ici = np.append ( timet[ sens0 ], timet[ sens1 ] )
    else:
        if (np.size ( sens0 ) > 0):
            agc = np.squeeze ( agc1_data[ sens0 ] )
            frequency = frequency[ sens0 ]
            sens = sens0
            timet_ici = timet[ sens0 ]
        if (np.size ( sens1 ) > 0):
            agc = np.squeeze ( agc2_data[ sens1 ] )
            frequency = frequency[ sens1 ]
            sens = sens1
            timet_ici = timet[ sens1 ]
        if (np.size ( sens0 ) == 0 and np.size ( sens1 ) == 0):
            raise ValueError(
                f"rpw_read_hfr_cdf: no HFR data found for sensor {sensor} in {filepath}."
            )
    ord_time = np.argsort ( timet_ici )
    timerr = timet_ici[ ord_time ]
    sens = sens[ ord_time ]
    agc = agc[ ord_time ]
    frequency = frequency[ ord_time ]
    maxsweep = max ( sweep_num[ sens ] )
    minsweep = min ( sweep_num[ sens ] )
    sweep_num = sweep_num[ sens ]

    V1 = np.zeros ( 321 ) - 99.
    V = np.zeros ( 321 )
    freq_hfr1 = np.zeros ( 321 ) - 99.
    freq_hfr = np.zeros ( 321 )
    time = 0.0
    sweepn_HFR = 0.0
    # ind_freq = [(frequency - 0.375) / 0.05]
    ind_freq = [ (frequency - rpw_hfr_freq_min_khz) / rpw_hfr_freq_step_khz ]
    ind_freq = np.squeeze ( ind_freq )
    ind_freq = ind_freq.astype ( int )
    for ind_sweep in range ( minsweep, maxsweep + 1 ):
        ppunt = (sweep_num == ind_sweep).nonzero ()[ 0 ]
        xm = np.size ( ppunt )
        if xm > 0:
            V1[ ind_freq[ ppunt ] ] = agc[ ppunt ]
            freq_hfr1[ ind_freq[ ppunt ] ] = frequency[ ppunt ]
            # print(frequency[ppunt])
        if np.max ( V1 ) > 0.0 and np.sum ( freq_hfr1 > 0 ) >= min_channels:
            V = np.vstack ( (V, V1) )
            freq_hfr = np.vstack ( (freq_hfr, freq_hfr1) )
            sweepn_HFR = np.append ( sweepn_HFR, sweep_num[ ppunt[ 0 ] ] )
            time = np.append ( time, timerr[ min ( ppunt ) ] )
        V1 = np.zeros ( 321 ) - 99
        freq_hfr1 = np.zeros ( 321 )  # - 99
    # sys.exit ( "sono qui" )
    V = np.transpose ( V[ 1::, : ] )
    time = time[ 1:: ]
    sweepn_HFR = sweepn_HFR[ 1:: ]
    freq_hfr = np.transpose ( freq_hfr[ 1::, : ] )
    return {
        'voltage': V,
        'time': time,
        'frequency': freq_hfr,
        'sweep': sweepn_HFR,
        'sensor': sensor,

    }

def rpw_read_L3_data(filepath, min_channels=0):

    cdf_file = cdflib.CDF(filepath)
    psd_sfu_vals = cdf_file.varget('PSD_SFU')

    freqs = cdf_file.varget('FREQUENCY')
    epoch = cdf_file.varget('EPOCH')
    time = np.array(cdflib.cdfepoch.to_datetime(epoch) )
    flux= cdf_file.varget('PSD_FLUX')

    # Drop timesteps with fewer than min_channels valid (not NaN, not CDF
    # fill value) channels: the high-cadence sweeps that cause vertical stripes.
    if min_channels > 0:
        fill = cdf_file.varattsget('PSD_SFU').get('FILLVAL')
        valid = ~np.isnan(psd_sfu_vals) & (psd_sfu_vals != fill)
        keep = valid.sum(axis=1) >= min_channels
        print("  Dropped {} timesteps with < {} valid channels.".format((~keep).sum(), min_channels))
        time, psd_sfu_vals, flux = time[keep], psd_sfu_vals[keep], flux[keep]

    data = {
    'time':time,
    'voltage':psd_sfu_vals,
    'frequency':freqs/1000,
    'flux':flux
    }
    return data



# -*- coding: utf-8 -*-

def fft_filter(x1, tlow, tup):
    npp = np.size(x1)
    yfo = np.fft.ifft(x1)
    yyf0 = yfo[0]
    freq = np.arange(float((npp - 1) / 2) + 1.0)
    freq = freq / (npp)
    if (np.mod(npp, 2)) == 0:
        yyf = yfo[1 : int(npp / 2)]  # yyf = yfo[ 1:(np / 2) - 1 ]
        yyf0 = yfo[0]
        yyfn = yfo[int(npp / 2)]
        freq = np.arange(float(npp / 2) + 1.0)
        freq[0 : int(npp / 2)] = freq[0 : int(npp / 2)] / (npp)
        freq[int(npp / 2)] = 1.0 / (2.0)
    period = [1.0 / freq[1::], 0]
    fup = tup / npp
    flow = tlow / (npp)
    nnf = np.size(freq)
    if flow > freq[nnf - 1]:
        flow = freq[nnf - 1]
    pp = np.where((freq > flow) & (freq < fup))
    xn = np.size(pp)
    if xn > 0:
        yf = np.zeros(npp, dtype=complex)
        yf[pp] = yfo[pp]
        yf[npp - np.squeeze(pp)] = yfo[npp - np.squeeze(pp)]
        yf[0] = 0.0
        yfnull = yf * 0.0
        yfnull[0] = yyf0

    xf = np.fft.fft(yf)
    xf = np.real(xf)
    xfnull = np.fft.fft(yfnull)
    xfnull = np.real(xfnull)
    return xf, xfnull


def tnr_pre_process(V, tlow=0.01, tup=280.0):
    """
    Mask and filter data to remove artifacts

    Note: output data are in log scale
    """

    ndim = np.shape(V)
    Vf = (ndim[0], ndim[1])
    Vf = np.zeros(Vf)
    Vf0 = (ndim[0], ndim[1])
    Vf0 = np.zeros(Vf0)

    V2o = 10.0 * np.log10(V)
    V2 = V2o
    nap = np.isinf(V2o)

    for ii in range(128):
        napp = nap[ii, :]
        V2[ii, napp] = np.mean(V2o[np.isfinite(V2o)])

    for ii in range(128):
        x = np.squeeze(V2[ii, :])
        outf = fft_filter(x, tlow, tup)
        xf = outf[0]
        xfnull = outf[1]
        Vf[ii, :] = xf
        Vf0[ii, :] = xfnull

    V[75:80, :] = 1e-25
    V[85:86, :] = 1e-25
    V[103:104, :] = 1e-25
    V[110:111, :] = 1e-25
    V[115:116, :] = 1e-25
    V[118:119, :] = 1e-25

    #VV = 10.0 * np.log10(V)

    Vfil = Vf + np.median(Vf0)
    return V, Vfil

def tnr_del_unwanted_values(array, freq,tnr_remove_idx=tnr_remove_idx):
    array_o=array.copy()
    freq_o=freq.copy()
    cmpt=0
    for ix in tnr_remove_idx:
            array_o=np.delete(array_o, (ix-cmpt), axis=0)
            freq_o=np.delete(freq_o, (ix-cmpt))
            cmpt=cmpt+1

    return array_o, freq_o




# RPW get data object
def rpw_get_data(file,sensor=None,filter = tnr_remove_idx):
    
    # Normalized to uppercase here (the one place datalevel is parsed from
    # the filename) since every downstream comparison of data["level"]
    # expects "L2"/"L3" - CDAWeb's official RPW L3 filenames use lowercase
    # "l3" (e.g. solo_l3_rpw-hfr-surv-flux_...), unlike older local sample
    # files using uppercase "L3".
    datalevel = os.path.basename(file).split('_')[1].upper()

    data_types = ["hfr","tnr"]
    for dtp in data_types:
        if dtp in os.path.basename(file):
            data_type = dtp

    if(sensor==None):
        if(data_type=="hfr"):
            sensor=9
        elif(data_type=="tnr"):
            sensor=4
    # data read
    print("Extracting info:")
    infos = os.path.basename(file).split("-")[0].split("_")
    #dts = [datetime.strptime(x,"%Y%m%dT%H%M%S") for x in os.path.basename(pathfile).split("_")[3].split("-")]
    #dts = [datetime.strftime(x,dt_fmt)for x in dts]
    txt_type = "{}-{} {}".format(infos[2],data_type.upper() ,datalevel).upper()

    #output  dict
    print("  File: ",os.path.basename(file))
    print("  Type: ",txt_type)
    data = None
    if(datalevel=='L2'):
        if(data_type=="hfr"):
            data= rpw_read_hfr_cdf(file,sensor=sensor)
        if(data_type=="tnr"):

            data = rpw_read_tnr_cdf(file,sensor=sensor)
            data = rpw_filter_freq_tnr(data,filter=filter)
    elif(datalevel == 'L3'):
        data = rpw_read_L3_data(file, min_channels=rpw_hfr_min_channels if data_type == "hfr" else 0)


    data["type"]=data_type
    data["level"] = datalevel
    return data





def rpw_filter_freq_tnr(data,filter=tnr_remove_idx):

    V,vfil  = tnr_pre_process(data["voltage"])
    new_v,new_freq = tnr_del_unwanted_values(V,data["frequency"],tnr_remove_idx=filter)

    data["frequency"] = new_freq
    data["voltage"] = new_v

    print("  RPW-TNR frequencies filtered.")

    return data

# RPW filter frequencies
def rpw_select_freq_indexes_L3(frequency,data_type='hfr',**kwargs):#,freq_col=0,proposed_indexes=None):
    #indexes of frequencies different from 0 or -99 (column 0 in frequency matrix)
    print("  [!] Frequency selection (L3): ",data_type,'  ',kwargs["which_freqs"])
    #,freq_col=0,proposed_indexes=None):
    #indexes of frequencies different from 0 or -99 (column 0 in frequency matrix)

    # for L3 all freqs are non-zero frequencies
    selected_freqs=np.arange(len(frequency))
    
    dfreq = np.array(frequency)
    dfreq = dfreq[1:]-dfreq[:-1]
    if kwargs["which_freqs"]=="both":
            selected_freqs = [ j  for j in kwargs["proposed_indexes"] if j in selected_freqs]
    if(not kwargs["freq_range"]==None):
            
            
            selected_freqs = [selected_freqs[j] for j in range(len(selected_freqs)) if np.logical_and(frequency[selected_freqs[j]] <= kwargs["freq_range"][1], frequency[selected_freqs[j]]>=kwargs["freq_range"][0])]
            
    return selected_freqs,frequency[selected_freqs],dfreq




# RPW filter frequencies
def rpw_select_freq_indexes(frequency,data_type='hfr',**kwargs):
    print("  [!] Frequency selection: ",data_type,'  ',kwargs["which_freqs"])
    #,freq_col=0,proposed_indexes=None):
    #indexes of frequencies different from 0 or -99 (column 0 in frequency matrix)

    selected_freqs=None
    if(data_type=='hfr'):
        freq_nozero = []
        dfreq = []
        
        fcol = kwargs["freq_col"]
        freq_nozero = np.where(frequency.T[fcol]>0)[0]
        dfreq = np.array(frequency[freq_nozero,fcol])
        dfreq = dfreq[1:]-dfreq[:-1]
        
        if kwargs["which_freqs"]=="both":
            selected_freqs = [ j  for j in kwargs["proposed_indexes"] if j in freq_nozero]

        if(not kwargs["freq_range"]==None):
            selected_freqs = [selected_freqs[j] for j in range(len(selected_freqs)) if np.logical_and(frequency[selected_freqs[j],fcol] <= kwargs["freq_range"][1], frequency[selected_freqs[j], fcol]>=kwargs["freq_range"][0])]
            return selected_freqs,frequency[selected_freqs,fcol],dfreq
        else:
            return selected_freqs,frequency[selected_freqs,fcol],dfreq
    elif(data_type=='tnr'):
        freq_nozero = np.where(frequency.T>0)[0]
        selected_freqs = freq_nozero
        dfreq = np.array(frequency[freq_nozero])
        dfreq = dfreq[1:]-dfreq[:-1]
        #print("nz",dfreq)
        if kwargs["which_freqs"]=="both":
            selected_freqs = [ j  for j in kwargs["proposed_indexes"] if j in freq_nozero]

        if(not kwargs["freq_range"]==None):
            #print(frequency[selected_freqs,fcol])
            selected_freqs = [selected_freqs[j] for j in range(len(selected_freqs)) if np.logical_and(frequency[selected_freqs[j]] <= kwargs["freq_range"][1], frequency[selected_freqs[j]]>=kwargs["freq_range"][0])]
        return selected_freqs,frequency[selected_freqs],dfreq



def rpw_create_PSD(data,freq_range=None,date_range=None,freq_col=0,proposed_indexes=rpw_suggested_indexes,which_freqs="both",rpw_bkg_interval=None,sort=True,bkg_poll_function='mean'):
    if(data['level']=='L2'):
        return rpw_create_PSD_L2(data,freq_range,date_range,freq_col,proposed_indexes,which_freqs,rpw_bkg_interval,sort,bkg_poll_function)
    elif(data['level']=='L3'):
        return rpw_create_PSD_L3(data,freq_range,date_range,freq_col,proposed_indexes,which_freqs,rpw_bkg_interval,sort,bkg_poll_function)

def rpw_create_PSD_L2(data,freq_range=None,date_range=None,freq_col=0,proposed_indexes=rpw_suggested_indexes,which_freqs="both",rpw_bkg_interval=None,sort=True,bkg_poll_function='mean'):
    # return,x,y,z

    time_data = _coerce_time_data(data["time"])
    z = data["voltage"]
    data_type = data["type"]




    date_idx = np.arange(len(time_data))
    start_date,end_date = time_data[0],time_data[-1]
    # when date range provided,select time indexes
    if(date_range):
        start_date = _parse_date(date_range[0], std_date_fmt)
        end_date = _parse_date(date_range[1], std_date_fmt)
        if np.issubdtype(time_data.dtype, np.datetime64):
            start_date = np.datetime64(start_date)
            end_date = np.datetime64(end_date)

    date_idx = np.array( np.where( np.logical_and(time_data<=end_date,time_data>=start_date))[0] ,dtype=int)

    if(len(date_idx)==0):
        print("  RPW Error! no data in between provided date range")
        return
    print("  data cropped from ",start_date," to ",end_date)
    # define time axis
    date_idx = np.array(date_idx)

    t_axis = time_data[date_idx]

    #define energy axis
    freq_ = data['frequency']

    if data_type  == "hfr":
        freq_idx,freq_axis,dfreq = rpw_select_freq_indexes(freq_,data_type=data_type,freq_col=freq_col,freq_range=freq_range,
                                             proposed_indexes=proposed_indexes,which_freqs=which_freqs)
    elif data_type == "tnr":
        freq_idx,freq_axis,dfreq = rpw_select_freq_indexes(freq_,data_type=data_type,freq_col=freq_col,freq_range=freq_range,
                                         proposed_indexes=proposed_indexes,which_freqs="non_zero")
    freq_idx = np.array(freq_idx)
    print(f"  {len(freq_axis)} Selected frequencies [kHz]: ",*np.round(np.sort(freq_axis),2))

    # selecting Z axis (cropping)

    z_axis= z[:,date_idx]

    z_axis = z_axis[freq_idx,:]

    mn_bkg=None
    bkg_std=None
    polling = None
# BKG subtraction (approx) if needed
    if rpw_bkg_interval :
        func_bkg = get_poll_func(bkg_poll_function)
        polling = bkg_poll_function

        rpw_bkg_interval=[_parse_date(x,std_date_fmt) for x in rpw_bkg_interval ]
        if np.issubdtype(time_data.dtype, np.datetime64):
            rpw_bkg_interval = np.array(rpw_bkg_interval, dtype="datetime64[us]")
        if(rpw_bkg_interval[0]>t_axis[-1] or rpw_bkg_interval[-1]<t_axis[0]):
            print("  [!] Your bkg interval is outside of the PSD time range")

        print("  Creating mean bkg from ",rpw_bkg_interval[0]," to ",rpw_bkg_interval[1],"...")

        idx_in = [j for j in range(len(time_data)) if np.logical_and(time_data[j]>=rpw_bkg_interval[0],time_data[j]<=rpw_bkg_interval[-1])]

        # std of the polled interval per frequency channel, alongside the
        # poll result itself - lets the background plot show error bars
        # instead of just the bare poll value.
        bkg_std = np.std(z[np.ix_(freq_idx,idx_in)],axis=1)
        mn_bkg = func_bkg(z[np.ix_(freq_idx,idx_in)],axis=1)
        mn_bkg = np.array([mn_bkg for i in range(np.shape(z_axis)[1])]).T
        mn_bkg = mn_bkg.clip(0,np.inf)

        # Floor is 1e-16 here (L2, raw PSD in V^2/Hz) vs 1 in the L3 branch
        # below (flux in SFU) - intentional, not a copy-paste bug: the two
        # levels are in different physical units with very different
        # dynamic ranges, so the same floor value wouldn't make sense for
        # both. Confirmed with the maintainer 2026-09-17.
        z_axis=np.clip(z_axis-mn_bkg,1e-16,np.inf)

        print("  bkg done.")

    verbose_dts(np.array(t_axis))
    return_dict = {
        "t_idx":date_idx,
        "freq_idx":freq_idx,
        "time":t_axis,
        "frequency":freq_axis,
        "v":z_axis,
        "df":dfreq,
        "bkg":mn_bkg,
        "bkg_std":bkg_std,
        'polling_function':polling,
        "type":data_type,
        'level':data['level']
    }
    print("  RPW PSD Done.")

    if(sort):
        return_dict = rpw_sort_psd(return_dict)


    return return_dict



def rpw_create_PSD_L3(data,freq_range=None,date_range=None,freq_col=0,proposed_indexes=rpw_suggested_indexes,which_freqs="non_zero",rpw_bkg_interval=None,sort=False,bkg_poll_function='mean'):
    # return,x,y,z

    time_data = _coerce_time_data(data["time"])
    z = data["voltage"].T
    data_type = data["type"]
    
    flux = data["flux"].T # in W/m2/Hz
    




    date_idx = np.arange(len(time_data))
    start_date,end_date = time_data[0],time_data[-1]
    # when date range provided,select time indexes
    if(date_range):
        start_date = _parse_date(date_range[0], std_date_fmt)
        end_date = _parse_date(date_range[1], std_date_fmt)
        if np.issubdtype(time_data.dtype, np.datetime64):
            start_date = np.datetime64(start_date)
            end_date = np.datetime64(end_date)

    date_idx = np.array( np.where( np.logical_and(time_data<=end_date,time_data>=start_date))[0] ,dtype=int)

    if(len(date_idx)==0):
        print("  RPW Error! no data in between provided date range")
        return
    print("  data cropped from ",start_date," to ",end_date)
    # define time axis
    date_idx = np.array(date_idx)

    t_axis = time_data[date_idx]

    #define energy axis
    freq_ = data['frequency']

    if data_type  == "hfr":
        freq_idx,freq_axis,dfreq = rpw_select_freq_indexes_L3(freq_,data_type=data_type,freq_col=freq_col,freq_range=freq_range,
                                             proposed_indexes=proposed_indexes,which_freqs=which_freqs)
    elif data_type == "tnr":
        freq_idx,freq_axis,dfreq = rpw_select_freq_indexes_L3(freq_,data_type=data_type,freq_col=freq_col,freq_range=freq_range,
                                         proposed_indexes=proposed_indexes,which_freqs=which_freqs)
    
    freq_idx = np.array(freq_idx)
    print(f"  {len(freq_axis)} Selected frequencies [kHz]: ",*np.round(np.sort(freq_axis),2))

    # selecting Z axis (cropping)
    z_axis= z[:,date_idx]

    z_axis = z_axis[freq_idx,:]

    mn_bkg=None
    bkg_std=None
    polling=None
# BKG subtraction (approx) if needed
    if rpw_bkg_interval :
        func_bkg = get_poll_func(bkg_poll_function)
        polling = bkg_poll_function

        rpw_bkg_interval=[_parse_date(x,std_date_fmt) for x in rpw_bkg_interval ]
        if np.issubdtype(time_data.dtype, np.datetime64):
            rpw_bkg_interval = np.array(rpw_bkg_interval, dtype="datetime64[us]")
        if(rpw_bkg_interval[0]>t_axis[-1] or rpw_bkg_interval[-1]<t_axis[0]):
            print("  [!] Your bkg interval is outside of the PSD time range")

        print("  Creating mean bkg from ",rpw_bkg_interval[0]," to ",rpw_bkg_interval[1],"...")

        idx_in = [j for j in range(len(time_data)) if np.logical_and(time_data[j]>=rpw_bkg_interval[0],time_data[j]<=rpw_bkg_interval[-1])]

        bkg_std = np.std(z[np.ix_(freq_idx,idx_in)],axis=1)
        mn_bkg = func_bkg(z[np.ix_(freq_idx,idx_in)],axis=1)
        mn_bkg = np.array([mn_bkg for i in range(np.shape(z_axis)[1])]).T
        mn_bkg = mn_bkg.clip(0,np.inf)

        z_axis=np.clip(z_axis-mn_bkg,1,np.inf)

        print("  bkg done.")

    verbose_dts(np.array(t_axis))
    return_dict = {
        "t_idx":date_idx,
        "freq_idx":freq_idx,
        "time":t_axis,
        "frequency":freq_axis,
        "v":z_axis,
        "df":dfreq,
        "bkg":mn_bkg,
        "bkg_std":bkg_std,
        'polling_function':polling,
        "type":data_type,
        'level':data["level"]
    }
    print("  RPW PSD Done.")

    if(sort):
        return_dict = rpw_sort_psd(return_dict)


    return return_dict



def rpw_sort_psd(rpw_psd):
    print("  Sorting PSD time axis...")
    ksort = sorted(zip(rpw_psd["time"],range(len(rpw_psd["v"].T))))
    z_axis = np.array([rpw_psd["v"][:,y] for x,y in ksort]).T
    t_axis = np.array(sorted(rpw_psd["time"]))

    rpw_psd["v"] = z_axis
    rpw_psd["time"] = t_axis

    print("  Sorting PSD frequency axis...")
    ff=rpw_psd["frequency"]
    vv=rpw_psd["v"]
    sorted_v=np.array([x for _, x in sorted(zip(ff, vv))])
    sorted_f=np.array([_ for _, x in sorted(zip(ff, vv))])
    rpw_psd["v"]=sorted_v
    rpw_psd["frequency"]=sorted_f


    print("  PSD Sorted.")
    return rpw_psd


def rpw_join_psds(psds,bkg_agg="median",plot_bkg_agg=False):

    # check compatibility
    print("[RPW spectrogram combination]")
    print("  Trying to combine ",len(psds)," spectrograms")

    for i,psd_i in enumerate(psds):
        if(not psd_i['level'] ==psds[0]['level']):
            print("  PSD ",i, " is not compatible. check that all PSDs are of the same level (L1, L2 or L3)")
            return 
        if(not psd_i['type'] ==psds[0]['type']):
            print("  PSD ",i, " is not compatible. check that all PSDs are of the same type (HFR or TNR)")
            return  
        if not (psd_i['frequency']==psds[0]['frequency']).all():
            print("  PSD ",i, " is not compatible. check that all PSDs have the same frequency channels.")
            return
        
    print("  All PSDs are compatible:")
    print("    type: ",psds[0]['type'])
    print('    Level: ',psds[0]['level'])
    print("    Frquency range:", np.min(psds[0]["frequency"]),' to ',np.max(psds[0]["frequency"]),' kHz (',len(psds[0]["frequency"]),' channels)' )


    #bkg aggregation
    func = polling_functions[bkg_agg]
    print("    BKG polling function: ",bkg_agg)
    bkg_all =[psd['bkg'][:,0] for psd in psds]
    meanbkg = func(bkg_all,axis=0)

    # sorting psds
    list_psds =  sorted([[i,psds[i]['time'][0]] for i in range(len(psds))], key=lambda tup: tup[1])


    new_v = []
    new_t = []

    for j,j_psd in enumerate(list_psds):
        chosen_psd = psds[j_psd[0]]
        # print(len(chosen_psd['time']))
        # print(np.shape(chosen_psd['v']))
        if(j<len(list_psds)-1):
            start_time_next = list_psds[j+1][1]
            
            t = 0
            while(t<len(chosen_psd['time']) and chosen_psd['time'][t]<start_time_next):
                new_t.append(chosen_psd['time'][t])
                new_v.append(chosen_psd['v'][:,t])
                t+=1
        else:
            t = 0
            while(t<len(chosen_psd['time'])):
                new_t.append(chosen_psd['time'][t])
                new_v.append(chosen_psd['v'][:,t])
                t+=1

    new_v = np.array(new_v).T

    print("  Combination successful. Finished.")
    
    
    new_psd = {
        # 't_idx':,
        # 'freq_idx':,
        'time':new_t,
        'frequency':psds[0]['frequency'],
        'v':new_v,
        'df':psds[0]['df'], 
        'bkg':np.array([meanbkg for i in range(len(new_t))]).T, 
        'bkg_all':bkg_all,
        'polling_function':bkg_agg, 
        'type':psds[0]['type'], 
        'level':psds[0]['level']
    }

    return new_psd




