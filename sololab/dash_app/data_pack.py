"""Save/load the current session's loaded instrument data as a pickle
blob - port of MainWindow._save_data_pack / _load_data_pack. Pure
serialization logic; pages/data_pack_page.py wires this to
dcc.Download/dcc.Upload.

Unlike the desktop version's payload (which the migration plan noted as an
optional nice-to-have for cross-compatibility), this payload isn't byte-
identical to the PyQt5 app's .pkl format: it stores each instrument's
{"counts"|"data": ..., "meta": {...}} using the same meta fields this app's
import pages actually track (bkg_file_enabled/bkg_time_enabled/
bkg_poll_function for STIX, bkg_option/bkg_poll_function for RPW), not the
desktop's separate bkg_start/bkg_end/bkg_file keys. A .pkl saved by one is
therefore not loadable by the other.
"""
import gzip
import pickle
from datetime import datetime

from sololab.dash_app.constants import epd_key, rpw_key
from sololab.dash_app.session_store import session_store
from sololab.dash_app.utils import format_dt_input, stix_file_type


def build_payload(sid):
    return {
        "stix": {
            "counts": session_store.get(sid, "stix_counts_final"),
            "meta": session_store.get(sid, "stix_meta"),
        },
        "rpw_hfr": {
            "data": session_store.get(sid, rpw_key("hfr", "psd_final")),
            "meta": session_store.get(sid, rpw_key("hfr", "meta")),
        },
        "rpw_tnr": {
            "data": session_store.get(sid, rpw_key("tnr", "psd_final")),
            "meta": session_store.get(sid, rpw_key("tnr", "meta")),
        },
        "epd": _build_epd(sid),
        # download links shown by the pages' data-sources pop-up
        "sources": {code: session_store.get(sid, f"sources_{code}") for code in ("stix", "hfr", "tnr", "epd")},
    }


# per-sensor slots saved in a pack. Unlike STIX/RPW, EPD's background isn't
# embedded in the final data - it lives in its own session_store slot - so it
# is saved separately too.
EPD_PACK_KEYS = ("protons_final", "electrons_final", "energies", "background", "background_std")


def _build_epd(sid):
    meta = session_store.get(sid, "epd_meta")
    sensors = (meta or {}).get("sensors") or ([meta.get("sensor", "ept")] if meta else [])
    return {"meta": meta, "sensors": {s: {k: session_store.get(sid, epd_key(s, k)) for k in EPD_PACK_KEYS} for s in sensors}}


def _epd_pack_sensors(epd):
    """{sensor: {EPD_PACK_KEYS...}} from a pack's "epd" entry. Packs saved
    before multi-sensor support hold one sensor's data at top level
    ("final_*", or the even older raw "df_*" - loaded without its background
    subtraction, whose time range was never saved) and name it in
    meta["sensor"] (absent = EPT, the only sensor back then)."""
    if "sensors" in epd:
        return epd["sensors"]
    if epd.get("energies") is None:
        return {}
    sensor = (epd.get("meta") or {}).get("sensor", "ept")
    return {sensor: {
        "protons_final": epd.get("final_protons", epd.get("df_protons")),
        "electrons_final": epd.get("final_electrons", epd.get("df_electrons")),
        "energies": epd["energies"],
        "background": epd.get("background"),
        "background_std": epd.get("background_std"),
    }}


def payload_to_bytes(payload):
    """gzip-compressed pickle - the payload is mostly numpy arrays/pandas
    DataFrames (STIX counts, RPW PSDs, a full day of EPD per-channel flux),
    which compress well (repeated/near-zero values, shared dtypes)."""
    return gzip.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))


def bytes_to_payload(blob):
    """Sniffs the gzip magic bytes so a .pkl saved before compression was
    added still loads."""
    if blob[:2] == b"\x1f\x8b":
        blob = gzip.decompress(blob)
    return pickle.loads(blob)


def apply_payload(sid, payload):
    """Writes the payload into session_store and returns the new
    instrument-status-store data (merging is the caller's job, since it
    also holds the current State)."""
    status = {}
    for code, srcs in (payload.get("sources") or {}).items():
        if srcs:
            session_store.set(sid, f"sources_{code}", srcs)

    stix = payload.get("stix") or {}
    if stix.get("counts") is not None:
        counts = stix["counts"]
        meta = stix.get("meta") or {}
        session_store.set(sid, "stix_counts_final", counts)
        session_store.set(sid, "stix_meta", meta)
        status["stix"] = {
            "loaded": True,
            "min_time": format_dt_input(min(counts["time"])),
            "max_time": format_dt_input(max(counts["time"])),
            "bkg_enabled": bool(meta.get("bkg_file_enabled")) or bool(meta.get("bkg_time_enabled")),
            "file_type": stix_file_type((payload.get("sources") or {}).get("stix")),
        }

    for data_type, status_key in (("hfr", "rpw_hfr"), ("tnr", "rpw_tnr")):
        entry = payload.get(status_key) or {}
        if entry.get("data") is not None:
            psd = entry["data"]
            meta = entry.get("meta") or {}
            session_store.set(sid, rpw_key(data_type, "psd_final"), psd)
            session_store.set(sid, rpw_key(data_type, "meta"), meta)
            status[status_key] = {
                "loaded": True,
                "min_time": format_dt_input(min(psd["time"])),
                "max_time": format_dt_input(max(psd["time"])),
                "bkg_enabled": meta.get("bkg_option") == 1,
            }

    epd = payload.get("epd") or {}
    sensors = _epd_pack_sensors(epd)
    if sensors:
        meta = dict(epd.get("meta") or {})
        meta.setdefault("sensor", next(iter(sensors)))
        meta.setdefault("sensors", {s: {"viewing": meta.get("viewing", "sun")} for s in sensors})
        for s, slots in sensors.items():
            for k, v in slots.items():
                if v is not None:
                    session_store.set(sid, epd_key(s, k), v)
        session_store.set(sid, "epd_meta", meta)
        status["epd"] = {
            "loaded": True,
            "date": meta.get("date"),
            "particle": meta.get("particle"),
            "resample": meta.get("resample"),
            "sensor": meta["sensor"],
            "sensors": meta["sensors"],
        }

    return status


def suggested_filename(status):
    status = status or {}
    tags = [
        code
        for code, key in (("stix", "stix"), ("hfr", "rpw_hfr"), ("tnr", "rpw_tnr"), ("epd", "epd"))
        if status.get(key, {}).get("loaded")
    ]
    tag_str = "_".join(tags) if tags else "none"
    return f"sololab_{datetime.now().strftime('%Y%m%dT%H%M')}_{tag_str}.pkl"


if __name__ == "__main__":
    # legacy single-sensor pack -> per-sensor slots -> new pack, nothing lost
    import uuid

    import pandas as pd

    sid = f"selftest-{uuid.uuid4()}"
    df = pd.DataFrame({"x": [1.0]})
    legacy = {"epd": {"meta": {"date": "2024-12-12", "particle": "Electron"}, "final_electrons": df,
                      "energies": {"e": 1}, "background": [0.5]}}
    st = apply_payload(sid, legacy)["epd"]
    assert st["sensor"] == "ept" and st["sensors"] == {"ept": {"viewing": "sun"}}, st
    assert session_store.get(sid, epd_key("ept", "electrons_final")).equals(df)
    new = build_payload(sid)["epd"]
    assert new["sensors"]["ept"]["background"] == [0.5] and new["sensors"]["ept"]["protons_final"] is None
    sid2 = f"selftest-{uuid.uuid4()}"
    assert apply_payload(sid2, {"epd": new})["epd"]["sensors"] == {"ept": {"viewing": "sun"}}
    assert session_store.get(sid2, epd_key("ept", "energies")) == {"e": 1}
    for s in (sid, sid2):
        for k in ("epd_meta", *(epd_key("ept", k) for k in EPD_PACK_KEYS)):
            session_store.delete(s, k)
    print("data_pack self-check ok")
