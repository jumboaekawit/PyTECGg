import datetime

import numpy as np
import numba as nb


@nb.njit(cache=True)
def _glonass_derivatives(state, gm, c20, a, ae):
    """Compute derivatives for GLONASS satellite motion"""
    r = state[0:3]
    v = state[3:6]
    r_norm = (r[0] ** 2 + r[1] ** 2 + r[2] ** 2) ** 0.5
    z_r = r[2] / r_norm
    z_r2 = z_r * z_r

    # Earth gravity + zonal harmonic
    earth_grav = -gm * r / r_norm**3
    zonal_term = 1.5 * c20 * gm * a**2 / r_norm**5
    zonal_correction = zonal_term * np.array(
        [
            r[0] * (1 - 5 * z_r2),
            r[1] * (1 - 5 * z_r2),
            r[2] * (3 - 5 * z_r2),
        ]
    )

    # Total acceleration (Earth gravity + zonal harmonic + lunisolar)
    acceleration = earth_grav + zonal_correction + ae

    out = np.empty(6)
    out[0:3], out[3:6] = v, acceleration
    return out


@nb.njit(cache=True, inline="always")
def _glonass_derivatives_into(y, ae, gm, c20, a, out):
    """Allocation-free version of `_glonass_derivatives`, writing into `out`."""
    r_norm = (y[0] ** 2 + y[1] ** 2 + y[2] ** 2) ** 0.5
    z_r = y[2] / r_norm
    z_r2 = z_r * z_r
    r_norm3 = r_norm**3
    zonal_term = 1.5 * c20 * gm * a**2 / r_norm**5
    out[0], out[1], out[2] = y[3], y[4], y[5]
    out[3] = -gm * y[0] / r_norm3 + zonal_term * (y[0] * (1 - 5 * z_r2)) + ae[0]
    out[4] = -gm * y[1] / r_norm3 + zonal_term * (y[1] * (1 - 5 * z_r2)) + ae[1]
    out[5] = -gm * y[2] / r_norm3 + zonal_term * (y[2] * (3 - 5 * z_r2)) + ae[2]


@nb.njit(cache=True, inline="always")
def _rms(x):
    s = 0.0
    for i in range(x.size):
        s += x[i] * x[i]
    return (s / x.size) ** 0.5


@nb.njit(cache=True)
def _rk45_glonass(y0, t_bound, ae, gm, c20, a, rtol, atol, A, B, C, E, out):
    """
    Integrate the GLONASS equations of motion from t=0 to `t_bound` and write the
    final state into `out`; returns False if the step size underflows.

    A transcription of scipy's ``solve_ivp(method="RK45")`` (Dormand-Prince 5(4))
    with no ``max_step``: same tableau, initial step selection, minimum step and
    step-size controller, so it takes the same steps as the scipy solver.
    """
    n = 6
    y = y0.copy()
    if t_bound == 0.0:
        out[:] = y
        return True
    direction = 1.0 if t_bound > 0 else -1.0
    f = np.empty(n)
    _glonass_derivatives_into(y, ae, gm, c20, a, f)

    # Initial step (scipy.integrate._ivp.common.select_initial_step, order 4)
    interval = abs(t_bound)
    scale = atol + np.abs(y) * rtol
    d0 = _rms(y / scale)
    d1 = _rms(f / scale)
    h0 = 1e-6 if (d0 < 1e-5 or d1 < 1e-5) else 0.01 * d0 / d1
    h0 = min(h0, interval)
    f1 = np.empty(n)
    _glonass_derivatives_into(y + h0 * direction * f, ae, gm, c20, a, f1)
    d2 = _rms((f1 - f) / scale) / h0
    if d1 <= 1e-15 and d2 <= 1e-15:
        h1 = max(1e-6, h0 * 1e-3)
    else:
        h1 = (0.01 / max(d1, d2)) ** (1 / 5)
    h_abs = min(100 * h0, h1, interval)

    K = np.empty((7, n))
    y_stage = np.empty(n)
    y_new = np.empty(n)
    f_new = np.empty(n)
    t = 0.0
    while True:
        min_step = 10 * abs(np.nextafter(t, direction * np.inf) - t)
        if h_abs < min_step:
            h_abs = min_step
        accepted = False
        rejected = False
        while not accepted:
            if h_abs < min_step:
                return False
            t_new = t + h_abs * direction
            if direction * (t_new - t_bound) > 0:
                t_new = t_bound
            h = t_new - t
            h_abs = abs(h)

            K[0] = f
            for s in range(1, 6):
                for j in range(n):
                    dy = 0.0
                    for k in range(s):
                        dy += K[k, j] * A[s, k]
                    y_stage[j] = y[j] + dy * h
                _glonass_derivatives_into(y_stage, ae, gm, c20, a, K[s])
            for j in range(n):
                acc = 0.0
                for k in range(6):
                    acc += K[k, j] * B[k]
                y_new[j] = y[j] + h * acc
            _glonass_derivatives_into(y_new, ae, gm, c20, a, f_new)
            K[6] = f_new

            err2 = 0.0
            for j in range(n):
                e = 0.0
                for k in range(7):
                    e += K[k, j] * E[k]
                sc = atol + max(abs(y[j]), abs(y_new[j])) * rtol
                err2 += (e * h / sc) ** 2
            error_norm = (err2 / n) ** 0.5

            if error_norm < 1:
                if error_norm == 0:
                    factor = 10.0
                else:
                    factor = min(10.0, 0.9 * error_norm ** (-1 / 5))
                if rejected:
                    factor = min(1.0, factor)
                h_abs *= factor
                accepted = True
            else:
                h_abs *= max(0.2, 0.9 * error_norm ** (-1 / 5))
                rejected = True

        t = t_new
        y[:] = y_new
        f[:] = f_new
        if direction * (t - t_bound) >= 0:
            break

    out[:] = y
    return True


@nb.njit(cache=True, parallel=True)
def _propagate_glonass_batch(y0, t_bound, ae, gm, c20, a, rtol, atol, A, B, C, E):
    """Run `_rk45_glonass` for every row in parallel; failed rows are NaN."""
    n_rows = y0.shape[0]
    out = np.full((n_rows, 6), np.nan)
    for i in nb.prange(n_rows):
        finite = np.isfinite(t_bound[i])
        for j in range(6):
            finite = finite and np.isfinite(y0[i, j])
        for j in range(3):
            finite = finite and np.isfinite(ae[i, j])
        if finite:
            row = np.empty(6)
            if _rk45_glonass(
                y0[i], t_bound[i], ae[i], gm, c20, a, rtol, atol, A, B, C, E, row
            ):
                out[i] = row
    return out


def _get_gmst_from_jd(jd: np.ndarray) -> np.ndarray:
    """Vectorised `_get_gmst`, from the Julian Date at 0h of each day."""
    t = (jd - 2451545.0) / 36525.0
    gmst = (
        280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * t**2
        - t**3 / 38710000
    )
    return np.radians(gmst % 360)


def _get_gmst(ymd: list) -> float:
    """Compute Greenwich Mean Sidereal Time (simplified version)

    Parameters:
        ymd: [year, month, day] list

    Returns:
        GMST in radians
    """
    dt = datetime.datetime(ymd[0], ymd[1], ymd[2])
    jd = dt.toordinal() + 1721425.5  # Convert to Julian Date
    t = (jd - 2451545.0) / 36525.0
    gmst = (
        280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * t**2
        - t**3 / 38710000
    )
    return np.radians(gmst % 360)
