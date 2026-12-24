"""Health of the remote data servers, for the top bar's status dots.

Each probe downloads the first PROBE_BYTES of a real science file through the
same URL the app's own downloads use, so a server whose front page is up but
whose files don't come through is not reported as OK.

Probes run in a background thread and are shared by every visitor; snapshot()
never blocks (the deployed app has a single sync gunicorn worker).
"""
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from sololab.dash_app.utils import SOAR_DOWNLOAD_URL, STIX_DOWNLOAD_URL
from sololab.rpw_read import RPW_CDAWEB_BASE_URL

PROBE_BYTES = 256 * 1024
SLOW_SECONDS = 4.0  # healthy servers take 0.3-1 s for PROBE_BYTES; raise on a slow connection
TIMEOUT_SECONDS = 15.0
MAX_AGE_SECONDS = 120.0

_FITS, _CDF = b"SIMPLE", b"\xcd\xf3"

# key: (label, what the app gets from it, probe URL, expected first bytes)
SERVERS = {
    "soar": (
        "SOAR", "ESA archive: RPW, EPD, EUI",
        f"{SOAR_DOWNLOAD_URL}solo_L3_rpw-hfr-surv-flux_20250114", _CDF,
    ),
    "stix": ("STIX DC", "STIX Data Center: STIX science files", f"{STIX_DOWNLOAD_URL}342961", _FITS),
    "fhnw": (
        "FHNW", "STIX archive: pointing files for STIX imaging",
        "https://pub099.cs.technik.fhnw.ch/data/fits/ANC/2022/12/25/ASP/solo_ANC_stix-asp-ephemeris_20221225_V02.fits", _FITS,
    ),
    "cdaweb": (
        "CDAWeb", "NASA archive: backup for RPW and EPD",
        f"{RPW_CDAWEB_BASE_URL}/hfr-surv-flux/2025/solo_l3_rpw-hfr-surv-flux_20250114_v02.cdf", _CDF,
    ),
}


def probe(url, magic, opener=urllib.request.urlopen, clock=time.monotonic):
    """-> (state, detail), state being "ok", "slow" or "down"."""
    start = clock()
    data = b""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "sololab"})
        with opener(req, timeout=TIMEOUT_SECONDS) as resp:
            # read1 returns whatever has arrived, so a trickling server hits the deadline
            while len(data) < PROBE_BYTES and (chunk := resp.read1(PROBE_BYTES - len(data))):
                data += chunk
                if clock() - start > TIMEOUT_SECONDS:
                    return "down", f"transfer too slow (over {TIMEOUT_SECONDS:.0f} s)"
    except urllib.error.HTTPError as exc:
        if exc.code == 404:  # server answers; only our sample file was moved or re-versioned
            return "slow", "reachable, but the test file is missing (speed unknown)"
        return "down", f"HTTP error {exc.code}"
    except Exception as exc:  # noqa: BLE001 - any failure to transfer means "down"
        return "down", f"no transfer ({getattr(exc, 'reason', None) or exc or type(exc).__name__})"
    if not data.startswith(magic):
        return "down", "answered, but not with a data file"
    elapsed = clock() - start
    return ("slow" if elapsed > SLOW_SECONDS else "ok"), f"{len(data) / 1024:.0f} kB in {elapsed:.1f} s"


_lock = threading.Lock()
_results = {}  # key -> (state, detail)
_checked_at = None  # time.time() of the last finished round
_running = False


def _refresh():
    global _checked_at, _running
    try:
        with ThreadPoolExecutor(len(SERVERS)) as pool:
            found = pool.map(lambda s: probe(s[2], s[3]), SERVERS.values())
            _results.update(zip(SERVERS, found))
        _checked_at = time.time()
    finally:
        _running = False


def snapshot(force=False):
    """-> (results, checked_at, running); starts a new round if the last one is
    stale or force is set, unless one is already running."""
    global _running
    with _lock:
        if not _running and (force or _checked_at is None or time.time() - _checked_at > MAX_AGE_SECONDS):
            _running = True
            threading.Thread(target=_refresh, daemon=True).start()
    return dict(_results), _checked_at, _running


if __name__ == "__main__":  # python -m sololab.dash_app.server_status
    import io

    def fake(body=b"", seconds=0.0, error=None):
        ticks = iter([0.0] + [seconds] * 10)

        def opener(_req, timeout):
            if error:
                raise error
            return io.BufferedReader(io.BytesIO(body))

        return probe("http://x", _CDF, opener, lambda: next(ticks))[0]

    assert fake(_CDF + b"data", 1) == "ok"
    assert fake(_CDF + b"data", SLOW_SECONDS + 1) == "slow"
    assert fake(_CDF + b"data", TIMEOUT_SECONDS + 1) == "down"
    assert fake(b"<html>maintenance</html>") == "down"
    assert fake(b"") == "down"
    assert fake(error=urllib.error.URLError("refused")) == "down"
    assert fake(error=urllib.error.HTTPError("http://x", 503, "", {}, None)) == "down"
    assert fake(error=urllib.error.HTTPError("http://x", 404, "", {}, None)) == "slow"
    print("self-check OK; live:")
    for label, _, url, magic in SERVERS.values():
        print(f"  {label}: {probe(url, magic)}")
