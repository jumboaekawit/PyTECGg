import datetime
from typing import Any, Literal, Mapping

import numpy as np
from scipy.integrate import RK45

from ..constants import DEFAULT_LEAP_SECONDS_UTC_GPST, GNSS_CONSTANTS
from pytecgg.satellites.kepler.orbits import _is_ephemeris_valid
from pytecgg.satellites.state_vector.orbits import (
    _get_gmst_from_jd,
    _propagate_glonass_batch,
)

_TOLERANCES = {
    "coarse": (1e-4, 1e-6),
    "normal": (1e-5, 1e-7),
    "fine": (1e-6, 1e-8),
}

# Dormand-Prince 5(4) tableau, as used by scipy's solve_ivp(method="RK45")
_RK45_TABLEAU = tuple(
    np.ascontiguousarray(m, dtype=float) for m in (RK45.A, RK45.B, RK45.C, RK45.E)
)

# Julian Date at 1970-01-01 00:00
_JD_UNIX_EPOCH = 2440588.5


def _state_vector_coordinates_batch(
    eph: Mapping[str, np.ndarray],
    eph_time_us: np.ndarray,
    obs_time_us: np.ndarray,
    error_estimate: Literal["coarse", "normal", "fine"] = "normal",
) -> np.ndarray:
    """
    Compute ECEF coordinates of GLONASS satellites by state-vector propagation,
    one row per (ephemeris record, observation time) pair, in parallel.

    Parameters
    ----------
    eph : Mapping[str, np.ndarray]
        Arrays (one element per row) of satPosX/Y/Z [km], velX/Y/Z [km/s],
        accelX/Y/Z [km/s²] (NaN read as 0) and leap_seconds (NaN read as the
        default UTC -> GPST offset).
    eph_time_us : np.ndarray
        Ephemeris epochs (UTC), in microseconds since 1970-01-01.
    obs_time_us : np.ndarray
        Observation epochs (GPST), in microseconds since 1970-01-01.
    error_estimate : {"coarse", "normal", "fine"}
        Integration tolerance level (see `_state_vector_satellite_coordinates`).

    Returns
    -------
    np.ndarray
        Array of shape (n, 3) with ECEF positions in meters; NaN where the
        inputs are incomplete or the integration fails.
    """
    const = GNSS_CONSTANTS["GLONASS"]
    rtol, atol = _TOLERANCES.get(error_estimate, _TOLERANCES["normal"])

    def col(name: str, fill: float | None = None) -> np.ndarray:
        x = np.asarray(eph[name], dtype=float)
        return x if fill is None else np.where(np.isnan(x), fill, x)

    # km -> m, km/s -> m/s, km/s² -> m/s²
    rx, ry, rz = (col(f"satPos{c}") * 1000 for c in "XYZ")
    vx, vy, vz = (col(f"vel{c}") * 1000 for c in "XYZ")
    ae = np.column_stack([col(f"accel{c}", 0.0) * 1000 for c in "XYZ"])
    leap = col("leap_seconds", DEFAULT_LEAP_SECONDS_UTC_GPST)

    # obs_time is GPST, GLONASS ephemeris epochs are UTC: UTC = GPST - leap seconds
    eph_time_us = np.asarray(eph_time_us, dtype=np.int64)
    delta_seconds = (np.asarray(obs_time_us, dtype=np.int64) - eph_time_us) / 1e6 - leap

    # GMST at eph_time (whole seconds of day, as the broadcast epoch)
    eph_s = eph_time_us // 1_000_000
    te = eph_s % 86400
    jd = (eph_s // 86400) + _JD_UNIX_EPOCH
    theta_ge = _get_gmst_from_jd(jd) + const.we * (te % 86400)
    cos_tg, sin_tg = np.cos(theta_ge), np.sin(theta_ge)

    # Inertial coordinates at ephemeris time
    ra_x, ra_y = cos_tg * rx - sin_tg * ry, sin_tg * rx + cos_tg * ry
    va_x = cos_tg * vx - sin_tg * vy - const.we * ra_y
    va_y = sin_tg * vx + cos_tg * vy + const.we * ra_x
    y0 = np.column_stack([ra_x, ra_y, rz, va_x, va_y, vz])

    state = _propagate_glonass_batch(
        y0, delta_seconds, ae, const.gm, const.c20, const.a, rtol, atol, *_RK45_TABLEAU
    )

    # Rotate back to ECEF after delta_seconds
    theta_gi = theta_ge + const.we * delta_seconds
    cos_ti, sin_ti = np.cos(theta_gi), np.sin(theta_gi)
    x, y, z = state[:, 0], state[:, 1], state[:, 2]
    return np.column_stack([cos_ti * x + sin_ti * y, -sin_ti * x + cos_ti * y, z])


def _state_vector_satellite_coordinates(
    data: dict[str, Any],
    obs_time: datetime.datetime,
    t_res: float | None = None,
    error_estimate: Literal["coarse", "normal", "fine"] = "normal",
) -> np.ndarray:
    """
    Compute the Earth-Centered Earth-Fixed (ECEF) coordinates of a GLONASS
    satellite using state-vector numerical propagation model.

    Parameters
    ----------
    data : dict[str, Any]
        Dictionary containing ephemeris data for the specific satellite and epoch.
    obs_time : datetime.datetime
        Observation time (datetime)
    t_res : float or None, optional
        Kept for backward compatibility; it has no effect. It used to sample the
        ODE solution at fixed intervals, which does not change the final position.
    error_estimate : {"coarse", "normal", "fine"}, optional
        Error tolerance level for numerical integration:
        - "coarse": ~ 2000 meters precision
        - "normal": ~ 200 meters precision
        - "fine": ~ 20 meters precision
        by default "normal"

    Returns
    -------
    np.ndarray
        A 3-element NumPy array with the satellite's ECEF position [X, Y, Z] in
        meters; it returns an empty array if ephemeris data is invalid or incomplete
    """
    del t_res
    REQUIRED_KEYS = {
        "satPosX": "Satellite Position X (km)",
        "satPosY": "Satellite Position Y (km)",
        "satPosZ": "Satellite Position Z (km)",
        "velX": "Velocity X (km/s)",
        "velY": "Velocity Y (km/s)",
        "velZ": "Velocity Z (km/s)",
        "datetime": "Ephemeris datetime",
    }

    # Validation
    if not _is_ephemeris_valid(data, data.get("sv", "Unknown"), REQUIRED_KEYS):
        return np.array([], dtype=float)

    if obs_time is not None and obs_time.tzinfo is None:
        obs_time = obs_time.replace(tzinfo=datetime.timezone.utc)
    eph_time = data["datetime"]
    unix_epoch = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)

    def to_us(dt: datetime.datetime) -> int:
        return (dt - unix_epoch) // datetime.timedelta(microseconds=1)

    def value(key: str) -> np.ndarray:
        v = data.get(key)
        return np.array([np.nan if v is None else v], dtype=float)

    eph = {
        k: value(k)
        for k in (*REQUIRED_KEYS, "accelX", "accelY", "accelZ", "leap_seconds")
        if k != "datetime"
    }
    pos = _state_vector_coordinates_batch(
        eph,
        np.array([to_us(eph_time)]),
        np.array([to_us(obs_time)]),
        error_estimate=error_estimate,
    )[0]
    if not np.isfinite(pos).all():
        raise RuntimeError(f"ODE integration failed for {data.get('sv')}")
    return pos
