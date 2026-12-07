"""Turn raw Kepler light curves into the two phase-folded views the CNN reads."""
import numpy as np

GLOBAL_BINS = 2001
LOCAL_BINS = 201


def phase_of(time, period, t0):
    """Time from the nearest transit centre, in days."""
    return (time - t0 + period / 2) % period - period / 2


def detrend(time, flux, period, t0, duration):
    """Divide out slow stellar and instrument trends of one quarter.

    The baseline is a running median of the out-of-transit points, so the
    transit itself is not flattened away.
    """
    out = np.abs(phase_of(time, period, t0)) > duration
    if out.sum() < 10:
        return flux / np.median(flux)
    t_out, f_out = time[out], flux[out]
    half = max(1.0, 1.5 * duration)
    # Evaluate the median on a coarse grid and interpolate: much faster than per point.
    grid = np.arange(time[0], time[-1] + half / 4, half / 4)
    lo = np.searchsorted(t_out, grid - half)
    hi = np.searchsorted(t_out, grid + half)
    valid = hi > lo
    medians = np.array([np.median(f_out[a:b]) for a, b in zip(lo[valid], hi[valid])])
    return flux / np.interp(time, grid[valid], medians)


def binned_median(x, y, bins, low, high, width):
    centres = np.linspace(low, high, bins)
    order = np.argsort(x)
    x, y = x[order], y[order]
    lo = np.searchsorted(x, centres - width / 2)
    hi = np.searchsorted(x, centres + width / 2)
    out = np.full(bins, np.nan)
    for i, (a, b) in enumerate(zip(lo, hi)):
        if b > a:
            out[i] = np.median(y[a:b])
    return out


def normalise(view):
    """Median 0, deepest point -1. Empty bins become the median."""
    view = np.where(np.isnan(view), np.nanmedian(view), view)
    view = view - np.median(view)
    depth = np.abs(view.min())
    return (view / depth if depth > 0 else view).astype(np.float32)


def make_views(quarters, period, t0, duration):
    """quarters: list of (time, flux) arrays. period, t0, duration are in days."""
    times, fluxes = [], []
    for time, flux in quarters:
        good = np.isfinite(time) & np.isfinite(flux)
        time, flux = time[good], flux[good]
        if len(time) < 50:
            continue
        times.append(time)
        fluxes.append(detrend(time, flux, period, t0, duration))
    if not times:
        raise ValueError("no usable data")
    phase = phase_of(np.concatenate(times), period, t0)
    flux = np.concatenate(fluxes)

    full = binned_median(phase, flux, GLOBAL_BINS, -period / 2, period / 2,
                         period / GLOBAL_BINS)
    span = min(period / 2, 4 * duration)
    local = binned_median(phase, flux, LOCAL_BINS, -span, span, 0.16 * duration)
    return normalise(full), normalise(local)
