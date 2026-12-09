from .values import *
import os
import numpy as np
import pandas as pd
import datetime as dt
from datetime import datetime,time,timedelta

from astropy.io import fits
from astropy.time.core import Time, TimeDelta
from astropy.table import Table
import astropy.units as u

 # STIX data read

# --- STIX Data Center download (optional dependency: stixdcpy) ---------------------
#
# `stixdcpy` is imported lazily inside these two functions, not at module
# level: it's an optional feature (not needed to read a STIX file you
# already have), so the rest of sololab keeps working without it installed.
# `pip install stixdcpy` to use these.

# Only these product types map to a FITS shape stix_create_counts can
# actually parse (spectrogram vs. summed-over-pixels pixel data, matching
# is_stix_pixel_file's filename-substring detection below). Other STIX Data
# Center product types (housekeeping, quicklook, ...) have a different FITS
# structure and would fail if fed into stix_create_counts.
#
# "xray-cpd" is the STIX Data Center's real product_type string for pixel
# data - confirmed 2026-09-21 by querying the live API directly. The
# previous value here, "xray-l1", is not a real product_type the Data
# Center recognizes at all (confirmed: it returns zero results for any date
# range, silently - the server doesn't error on an unrecognized
# product_type, it just returns nothing, which is why searches for pixel
# data always came back empty). The Data Center's actual pixel-data
# product-type vocabulary is xray-rpd (Raw Pixel Data, uncompressed) /
# xray-cpd (Compressed Pixel Data) / xray-scpd (Summed Compressed Pixel
# Data) / xray-vis (Visibilities) - xray-cpd is offered here as it's the
# one stix_create_counts's HDU[2] "counts" parsing has actually been
# verified against (see sololab.stix_imaging's module docstring for the
# same product used there).
STIX_DOWNLOADABLE_PRODUCT_TYPES = {
    "xray-spec": "Spectrogram",
    "xray-cpd": "Compressed pixel data",
}


def is_stix_pixel_file(pathfile):
    """True for L1 pixel-data files (detector/pixel-resolved), False for
    already-summed spectrogram files - same filename-substring check
    stix_create_counts uses internally, extracted here so callers that need
    to know the file type *before* reading it (e.g. to gate a UI feature)
    don't duplicate the heuristic."""
    return "spe" not in os.path.basename(pathfile)


def stix_query_science_files(start, end, product_type="xray-spec", level="L1"):
    """Query the STIX Data Center (datacenter.stix.i4ds.net) for science FITS
    files covering [start, end], without downloading anything.

    start, end: anything stixdcpy accepts (e.g. "2022-12-25T00:00:00" or a
    datetime). product_type: one of STIX_DOWNLOADABLE_PRODUCT_TYPES' keys.
    level: processing level, e.g. "L1A" (near-real-time) or "L1" (final,
    the default - matches what stix_create_counts is meant to be fed).

    The Data Center's own `level` query parameter is a no-op server-side
    (confirmed: requesting "L1A" and "L1" both return the exact same mixed
    list of every level), so this filters the response client-side to
    actually honor it - otherwise near-real-time L1A files show up
    alongside the final L1 ones with no way to tell them apart in the UI.

    Returns a list of dicts (one per matching file - a single day commonly
    has several, each covering a different sub-window): file_id, url,
    observation_time_range, product_type, level, duration, etc. Empty list
    if nothing matches.
    """
    try:
        import stixdcpy.net as stixdcpy_net
    except ImportError as exc:
        raise ImportError(
            "Downloading STIX data requires the optional 'stixdcpy' package: pip install stixdcpy"
        ) from exc
    result = stixdcpy_net.FitsQuery.query(start, end, product_type=product_type, level=level)
    return [r for r in result.result if r.get("level") == level]


def stix_download_file(file_id, download_dir):
    """Download one STIX FITS file (file_id from stix_query_science_files)
    from the STIX Data Center into download_dir. Returns the local file
    path. If the file is already present in download_dir, stixdcpy reuses
    it instead of re-downloading."""
    try:
        import stixdcpy.net as stixdcpy_net
    except ImportError as exc:
        raise ImportError(
            "Downloading STIX data requires the optional 'stixdcpy' package: pip install stixdcpy"
        ) from exc
    os.makedirs(download_dir, exist_ok=True)
    stixdcpy_net.FitsQuery.download_location = download_dir
    path = stixdcpy_net.FitsQuery.get_fits(file_id, progress_bar=False)
    if not path:
        raise RuntimeError(f"Download failed for STIX file_id={file_id} (server returned no data).")
    return path


def stix_create_counts(pathfile, is_bkg=False,time_arr=None,date_range=None,correct_flight_time=False,energy_shift=0):

    #is spectrogram file
    spectrogram_file=False

    print("Extracting info: ")
    infos = os.path.basename(pathfile).split("-")[0].split("_")
    #dts = [datetime.strptime(x,"%Y%m%dT%H%M%S") for x in os.path.basename(pathfile).split("_")[3].split("-")]
    #dts = [datetime.strftime(x,dt_fmt)for x in dts]
    txt_type = "{} {}".format(infos[2] ,infos[1]).upper()


    print("  File: ",os.path.basename(pathfile))
    if(not is_stix_pixel_file(pathfile)):
        spectrogram_file=True
        print("  Type: ",infos[2],"spectrogram","BKG" if is_bkg else "")
    else:
        print("  Type: ",txt_type,"BKG" if is_bkg else "")
    #output  dict
    return_dict = {}
    #fits info
    hdulist = fits.open(pathfile)
    header = hdulist[0].header
    earth_sc_delay = header["EAR_TDEL"] if correct_flight_time else 0

    # print elapsed time and distance from the sun
    try:
        print("  Obs. elapsed time: ",round((Time(header["DATE_END"])-Time(header["DATE_BEG"])).to(u.s).value/60,2),"minutes")
    except KeyError:
        print("  Obs. elapsed time: ",round((Time(header["DATE-END"])-Time(header["DATE-BEG"])).to(u.s).value/60,2),"minutes")


    try:
        dist_sun_sc=(header["DSUN_OBS"]*u.m).to(u.au)
        print(f"  Distance s/c - sun: {np.round(dist_sun_sc,3)}")
    except KeyError:
        dist_sun_sc=(header["DSUN-OBS"]*u.m).to(u.au)
        print(f"  Distance s/c - sun: {np.round(dist_sun_sc,3)}")


    data = Table(hdulist[2].data)
    #sum over all detectors and pixels (optional)
    data_counts = None
    if(spectrogram_file):
        data_counts = data["counts"]
    else:
        data_counts = np.sum(data['counts'],axis=(1,2))

    energies = Table(hdulist[3].data)
    if(not "channel" in list(energies.columns)): # optional to detect when frame is not ther
        energies = Table(hdulist[4].data)
        print("  [!] frame 3 had no energy data, using frame 4 instead.")
    # apply energy shift. default 0
    if(energy_shift!=0):
        print(f"  [!] Energy shift : {energy_shift} keV  (Range {list(energies['e_low'])[0]}-{list(energies['e_low'])[-1]} keV is now in range {list(energies['e_low'])[0]+energy_shift}-{list(energies['e_low'])[-1]+energy_shift} keV)")
        energies["e_low"]=[x+energy_shift for x in energies["e_low"].quantity[:].value]
        energies["e_high"]=[x+energy_shift for x in energies["e_high"].quantity[:].value]

    #get UNITS
    data_units = list(hdulist[2].data.columns.units)
    data_names = list(hdulist[2].data.columns.names)
    units_time = u.cs if data_units[data_names.index("time")]=='cs' else u.s
    units_timedel = u.cs if data_units[data_names.index("timedel")]=='cs' else u.s

    # units to seconds
    data["time"] = data["time"]*units_time.to(u.s)
    data["timedel"] = data["timedel"]*units_timedel.to(u.s)



    # get cts_per_sec
    n_energies = len(energies)
    print ("  Energy channels extracted: ",n_energies)

    # number of energy channels available.
    min_channels = min(n_energies,np.shape(data_counts)[-1])
    if(min_channels!=n_energies):
        print(f"  [!] Counts array: only  {min_channels} energy channels available.")
        energies = energies[:min_channels]



    #normalise by time_bin duration ("timedel" keyword)
    if is_bkg and np.shape(data['timedel'])[0]>1:
        data_counts = np.sum(data_counts,axis=0)
        timedel = np.sum(data['timedel'])
        timedel = timedel*units_timedel.to(u.s)
        data_counts_per_sec = np.reshape(data_counts/timedel,(n_energies))
    else:


        data_counts_per_sec = np.reshape(data_counts/data['timedel'],(np.shape(data_counts)[-1])) if is_bkg else data_counts/data['timedel'].reshape(-1,1)

    # for bakground create array of constant bkg cts/sec value per energy bin
    if is_bkg:
        bkg_arr = []
        for i in range(len(time_arr)):
            bkg_arr.append(data_counts_per_sec)
        verbose_dts(np.array(time_arr))
        return_dict = {"time":time_arr,
                       "counts_per_sec":bkg_arr
        }
    # for L1 images, return energy info , cts/sec/bin, time array
    else:

        max_e = np.max(energies["e_low"])
        mean_energy = [(min(max_e+1,e_high)+e_low)/2 for chn,e_low,e_high in energies]


        data_time=None


        try:
            data_time = Time(header['DATE_BEG']) + TimeDelta(data['time'] * u.s)+TimeDelta(earth_sc_delay * u.s)

        except:
            data_time = Time(header['DATE-BEG']) + TimeDelta(data['time'] * u.s)+TimeDelta(earth_sc_delay * u.s)
        data_time = np.array([t.datetime for t in data_time])
        # rate control regime per time bin; > 0 means the attenuator is in
        rcr = np.asarray(data["rcr"]).astype(int) if "rcr" in data.colnames else np.zeros(len(data_time), dtype=int)


        rcr = _align_rcr_to_counts(rcr, data_time, np.asarray(data_counts_per_sec), np.asarray(mean_energy))

        if(date_range):
            date_range=[datetime.strptime(x,std_date_fmt) for x in date_range]
            d_idx = np.array([True if np.logical_and(x>=date_range[0],x<=date_range[1]) else False for x in data_time])
            
            print("shapes",np.shape(d_idx),np.shape(data_time),np.shape(data_counts_per_sec))
            data_time=data_time[np.where(d_idx)[0]]
            data_counts_per_sec = data_counts_per_sec[np.where(d_idx)[0],:]
            rcr = rcr[np.where(d_idx)[0]]

        



        verbose_dts(np.array(data_time))
    # counts object, input  for plotting and spectral analysis routines
        return_dict = {"time":data_time,
                   "counts_per_sec":data_counts_per_sec,
                   "energy_bins":energies,
                   "mean_energy":mean_energy,
                   "rcr":rcr}
    return return_dict






def stix_remove_bkg_counts(pathfile,pathbkg=None,stix_bkg_range=None,date_range=None,correct_flight_time = False,energy_shift=0,bkg_poll_function='mean'):
    #import L1 data
    data_L1 = stix_create_counts(pathfile,energy_shift=energy_shift,date_range=date_range)

    bkg_count_spec = None
    data_counts_per_sec_nobkg = np.array(data_L1["counts_per_sec"])
    min_channels = np.shape(data_L1["counts_per_sec"])[-1]

    if(pathbkg):

        #import BKG data
        data_BKG = stix_create_counts(pathbkg,is_bkg=True, time_arr=data_L1["time"],correct_flight_time =correct_flight_time,energy_shift=energy_shift)

        #subtract background
        min_channels = min(np.shape(data_L1["counts_per_sec"])[-1],np.shape(data_BKG["counts_per_sec"])[-1])
        print(f"  [!] STIX Background subtraction: {min_channels} energy channels used")
        data_counts_per_sec_nobkg = np.array(data_L1["counts_per_sec"])[:,:min_channels]-np.array(data_BKG["counts_per_sec"])[:,:min_channels]

        #create bkg spectrum
        bkg_count_spec=data_BKG["counts_per_sec"][0]

    bkg_count_std = None
    if(stix_bkg_range is not None):
        date_range=[datetime.strptime(x,std_date_fmt) for x in stix_bkg_range]
        d_idx = np.array([True if np.logical_and(x>=date_range[0],x<=date_range[1]) else False for x in data_L1["time"]])


        # define function to poll bkg values per energy bin
        func_bkg = get_poll_func(bkg_poll_function)



        # std of the polled interval per energy channel, alongside the poll
        # result itself - lets the background plot show error bars instead
        # of just the bare poll value.
        bkg_count_std = np.std(data_counts_per_sec_nobkg[d_idx,:],axis=0)[:min_channels]
        bkg_interv_spec = func_bkg(data_counts_per_sec_nobkg[d_idx,:],axis=0)[:min_channels]
        bkg_array =  np.array([bkg_interv_spec for i in range(np.shape(data_counts_per_sec_nobkg)[0])])
        data_counts_per_sec_nobkg = data_counts_per_sec_nobkg - bkg_array

        if(bkg_count_spec is not None):
            for i in range(min_channels):
                bkg_count_spec[i] = bkg_count_spec[i] + bkg_interv_spec[i]
        else:
            bkg_count_spec=bkg_interv_spec



    # replace ctc/secinfo with corrected info
    # background subtraction can push counts below the physical floor of 0
    data_counts_per_sec_nobkg = np.clip(data_counts_per_sec_nobkg, 0, None)
    return_dict = data_L1.copy()
    return_dict["counts_per_sec"] = data_counts_per_sec_nobkg
    return_dict["background"]=bkg_count_spec
    return_dict["background_std"]=bkg_count_std

    return return_dict

def stix_combine_files(filenames,bkgfile=None,correct_flight_time=False,stix_bkg_range=None,force=False,energy_shift=0,bkg_poll_function='mean'):
    if(not stix_bkg_range):
        stix_bkg_range = [None for n in filenames]
    if bkgfile:
        return stix_combine_counts([stix_remove_bkg_counts(x,bkgfile,stix_bkg_range=y,energy_shift=energy_shift,bkg_poll_function=bkg_poll_function) for x,y in zip(filenames,stix_bkg_range)],force=force)
    else:
        return stix_combine_counts([stix_create_counts(x,stix_bkg_range=y,correct_flight_time=correct_flight_time,energy_shift=energy_shift) for x,y in zip(filenames,stix_bkg_range)],force=force)

def stix_combine_counts(allcounts,force=False):

    allcounts.sort(key=lambda x: x["time"][0], reverse=False)

    eranges = [x["energy_bins"] for x in allcounts]
    same_eranges = all(len(x)==len(eranges[0]) for x in eranges)


    # merging conditions
    same_energy_bins = same_eranges


    if(not same_eranges):
        print("Warning! count objects to merge do not have the same energy bins")
        print("   number of bins:")
        print("   ",[len(x) for x in eranges])
    else:
        for i in allcounts[0]["energy_bins"]["channel"]:
            all_chan = [(allcounts[j]["energy_bins"]["e_low"][i],allcounts[j]["energy_bins"]["e_high"][i]) for j in range(len(allcounts))]
            same_echan = all(x==all_chan[0] for x in all_chan)
            if(not same_echan):
                print("Warning! count objects to merge do not have the same energy bins")
                print("   inconsistent channel energies: channel ",i)
                print("   energy limits:",all_chan)
                same_energy_bins=False
    timedelts = [(allcounts[a]["time"][0]-allcounts[a-1]["time"][-1]).seconds for a in range(1,len(allcounts))]
    print("Time gaps between files in seconds (negatives mean overlapping):",timedelts)

    if(same_energy_bins):
        new_time = []
        new_cts_per_sec = []
        new_rcr = []
        energy_bins = allcounts[0]["energy_bins"]
        mean_e = allcounts[0]["mean_energy"]
        for i in range(len(allcounts)):
            cts_ = allcounts[i]
            time_=cts_["time"]
            for t in range(len(time_)):
                if(len(new_time)==0 or (time_[t]>new_time[-1])):
                    new_time.append(time_[t])
                    new_cts_per_sec.append(cts_["counts_per_sec"][t,:])
                    new_rcr.append(cts_["rcr"][t] if "rcr" in cts_ else 0)



        new_cts_obj={
        "time":new_time,
        "energy_bins":energy_bins,
        "mean_energy":mean_e,
        "counts_per_sec":np.array(new_cts_per_sec),
        "rcr":np.array(new_rcr),
        }
        if("background" in allcounts[0].keys()):
            new_cts_obj["background"]=allcounts[0]["background"]
        return new_cts_obj
    elif(force):
        print(" Warning! Energy bins inconsistency found. Forcing merge (there could be merging mistakes in energy bins definition)")
        #print("   ",[print(*ac["energy_bins"]) for ac in allcounts])

        new_time = []
        new_cts_per_sec = []
        new_rcr = []

        max_echannels  = np.min([len(ac["energy_bins"]) for ac in allcounts])
        energy_bins = allcounts[0]["energy_bins"][:max_echannels]
        mean_e = allcounts[0]["mean_energy"][:max_echannels]
        for i in range(len(allcounts)):
            cts_ = allcounts[i]
            time_=cts_["time"]
            for t in range(len(time_)):
                if(len(new_time)==0 or (time_[t]>new_time[-1])):
                    new_time.append(time_[t])
                    new_cts_per_sec.append(cts_["counts_per_sec"][t,:max_echannels])
                    new_rcr.append(cts_["rcr"][t] if "rcr" in cts_ else 0)
        new_cts_obj={
        "time":new_time,
        "energy_bins":energy_bins,
        "mean_energy":mean_e,
        "counts_per_sec":np.array(new_cts_per_sec),
        "rcr":np.array(new_rcr),
        }
        if("background" in allcounts[0].keys()):
            new_cts_obj["background"]=allcounts[0]["background"]
        return new_cts_obj
    else:
        print("[!] Error! No return: exception cases for energy bins inconsistency are still under development")


RCR_ALIGN_WINDOW_S = 90


def _align_rcr_to_counts(rcr, time, counts_per_sec, mean_energy):
    """Moves each attenuator change in `rcr` to where the counts show it.
    The recorded RCR change time is known to be inaccurate; the official SSW
    code does the same correction (stx_convert_spectrogram2ospex, "TEMPORARY
    FIX ... ECMD 2022-Jun-27": move each recorded change to the closest large
    jump in the counts). In the L1 spectrogram product it can be off by tens
    of seconds (2022-09-29 X1: flag in 33 s and out 22 s early, while the
    Data Center quicklook rcr matches the counts).
    Each change moves to the biggest drop (insertion) or jump (removal) of
    the <12 keV rate within +-RCR_ALIGN_WINDOW_S, if that step is at least a
    factor 2; otherwise it is left alone."""
    # ponytail: biggest step in a fixed window on the summed <12 keV rate;
    # SSW uses an absolute count-difference threshold and the nearest jump.
    rcr = np.asarray(rcr).copy()
    raw = rcr.copy()
    low = np.nansum(counts_per_sec[:, mean_energy < 12], axis=1)
    secs = np.array([(t - time[0]).total_seconds() for t in time])
    for i in np.where(np.diff(raw) != 0)[0] + 1:  # i = first bin of the new state
        inserting = raw[i] > raw[i - 1]
        near = np.where(np.abs(secs - secs[i]) <= RCR_ALIGN_WINDOW_S)[0]
        near = near[near > 0]
        if not len(near):
            continue
        ratio = low[near] / np.maximum(low[near - 1], 1)
        k = near[np.argmin(ratio)] if inserting else near[np.argmax(ratio)]
        step = ratio.min() if inserting else ratio.max()
        if not (step <= 0.5 if inserting else step >= 2):
            continue
        if k > i:
            rcr[i:k] = raw[i - 1]  # old state lasts until the real step
        elif k < i:
            rcr[k:i] = raw[i]  # new state starts at the real step
    return rcr


def stix_attenuator_periods(counts):
    """(start, end) time pairs where the attenuator is in (rcr > 0), from a
    stix_create_counts/stix_combine_counts dict. Each period ends at the
    first time bin after it (or the last bin, at the end of the data).
    Empty when the dict has no "rcr" (e.g. made before it was added)."""
    rcr = np.asarray(counts.get("rcr", []))
    time = np.asarray(counts["time"])
    if len(rcr) != len(time) or not np.any(rcr > 0):
        return []
    edges = np.diff(np.concatenate([[0], (rcr > 0).astype(int), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    return [(time[a], time[min(b, len(time) - 1)]) for a, b in zip(starts, ends)]
