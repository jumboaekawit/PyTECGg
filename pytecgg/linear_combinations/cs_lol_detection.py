from typing import Literal, Optional
from datetime import timedelta

import numba as nb
import numpy as np
import polars as pl

from .constants import FREQ_BANDS, C, PHASE_FREQ_PRIORITY


def _infer_temporal_resolution(df: pl.DataFrame) -> timedelta:
    epochs = df.get_column("epoch")
    return epochs.unique().sort().diff().drop_nulls().mode()[0]


def detect_cs_lol(
    df: pl.DataFrame,
    system: Literal["G", "E", "C", "R", "J"],
    threshold_std: float = 5.0,
    threshold_abs: float = 5.0,
    max_gap: timedelta = None,
    glonass_freq: Optional[dict[str, int]] = None,
    satellite_freq: Optional[dict[str, tuple[float, float]]] = None,
    f1: Optional[float] = None,
    f2: Optional[float] = None,
) -> pl.DataFrame:
    """
    Detect cycle slip (CS) and loss-of-lock (LoL) in GNSS observations using
    Melbourne-Wübbena combination

    Parameters:
        df (pl.DataFrame): DataFrame containing GNSS observation data with Melbourne-Wübbena values
        system (Literal["G", "E", "C", "R", "J"]): GNSS system identifier
        threshold_std (float): Threshold in standard deviations for CS detection (default: 5.0)
        threshold_abs (float): Absolute threshold in meters for CS detection (default: 5.0)
        max_gap (timedelta): Maximum allowed time gap between observations before declaring
            LoL (default: inferred from df's temporal resolution)
        glonass_freq (dict[str, int], optional): Frequency mapping for GLONASS satellites
        satellite_freq (dict[str, tuple[float, float]], optional): Per-satellite
            frequency mapping for non-GLONASS systems, in Hz
        f1 (float or pl.Series, optional): Frequency of the first band (Hz)
        f2 (float or pl.Series, optional): Frequency of the second band (Hz)

    Returns:
        pl.DataFrame: DataFrame with CS and LoL detections, containing:
            - epoch: Observation timestamp
            - sv: Satellite PRN number
            - is_loss_of_lock: Boolean indicating LoL (or satellite setting)
            - is_cycle_slip: Boolean indicating CS (None, when LoL occurs)

    Notes:
        This function implements a CS detection algorithm based on the Melbourne-Wübbena
        combination, following the methodology described in:
        ESA Navipedia (https://gssc.esa.int/navipedia/index.php?title=Detector_based_in_code_and_carrier_phase_data:_The_Melbourne-W%C3%BCbbena_combination)
    """
    if system == "R":
        if glonass_freq is None:
            raise ValueError("glonass_freq is required for GLONASS processing")
        valid_svs = [
            sv
            for sv in df.get_column("sv").unique()
            if glonass_freq.get(sv) is not None
        ]
        if not valid_svs:
            return pl.DataFrame()
    elif satellite_freq is not None:
        valid_svs = [
            sv for sv in df.get_column("sv").unique() if satellite_freq.get(sv) is not None
        ]
        if not valid_svs:
            return pl.DataFrame()
    else:
        valid_svs = df.get_column("sv").unique()

    if max_gap is None:
        max_gap = _infer_temporal_resolution(df)

    result_schema = {
        "epoch": df.schema["epoch"],
        "sv": df.schema["sv"],
        "is_loss_of_lock": pl.Boolean,
        "is_cycle_slip": pl.Boolean,
    }

    if system in ["G", "E", "C", "J"] and satellite_freq is None:
        if f1 is None or f2 is None:
            # Fallback to defaults from constants if frequencies are not provided
            band2, band1 = PHASE_FREQ_PRIORITY[system][0]
            f1 = FREQ_BANDS[system][band1]
            f2 = FREQ_BANDS[system][band2]
        lambda_w_const = C / (f1 - f2)
        sigma_0_const = lambda_w_const / 2

    sigma_0_by_sv: dict[str, float] = {}
    for sv in valid_svs:
        if system == "R":
            if sv not in glonass_freq:
                raise ValueError(f"Missing GLONASS frequency number for {sv}")
            n = glonass_freq[sv]
            f1 = FREQ_BANDS["R"]["L1"](n)
            f2 = FREQ_BANDS["R"]["L2"](n)
            lambda_w = C / (f1 - f2)
            sigma_0_by_sv[sv] = lambda_w / 2
        elif satellite_freq is not None:
            if sv not in satellite_freq:
                continue
            f1_sv, f2_sv = satellite_freq[sv]
            lambda_w = C / (f1_sv - f2_sv)
            sigma_0_by_sv[sv] = lambda_w / 2
        else:
            sigma_0_by_sv[sv] = sigma_0_const

    df_sv = (
        df.select("epoch", "sv", "mw")
        .filter(pl.col("sv").is_in(list(sigma_0_by_sv)))
        .sort(["sv", "epoch"], maintain_order=True)
    )
    if df_sv.is_empty():
        return pl.DataFrame(schema=result_schema)

    sv_col = df_sv.get_column("sv")
    epoch = df_sv.get_column("epoch")
    units_per_us = {"ns": 1000, "us": 1, "ms": 1e-3}[epoch.dtype.time_unit]
    max_gap_units = int(max_gap / timedelta(microseconds=1) * units_per_us)

    mw = df_sv.get_column("mw").cast(pl.Float64)
    is_loss_of_lock, is_cycle_slip, cs_is_null = _cs_lol_kernel(
        (sv_col != sv_col.shift(1)).fill_null(True).to_numpy(),
        epoch.to_physical().to_numpy(),
        mw.fill_null(np.nan).to_numpy(),
        mw.is_null().to_numpy(),
        sv_col.replace_strict(sigma_0_by_sv, return_dtype=pl.Float64).to_numpy(),
        max_gap_units,
        float(threshold_std),
        float(threshold_abs),
    )

    return pl.DataFrame(
        {
            "epoch": epoch,
            "sv": sv_col,
            "is_loss_of_lock": is_loss_of_lock,
            "is_cycle_slip": pl.Series(is_cycle_slip).scatter(
                np.flatnonzero(cs_is_null), None
            ),
        },
        schema=result_schema,
    )


@nb.njit(cache=True)
def _cs_lol_kernel(
    new_sv, epoch, mw, mw_is_null, sigma_0, max_gap, threshold_std, threshold_abs
):
    """
    Melbourne-Wubbena cycle-slip / loss-of-lock state machine over rows sorted by
    (sv, epoch); `new_sv` marks the first row of each satellite.
    Returns (is_loss_of_lock, is_cycle_slip, is_cycle_slip is null).
    """
    n = epoch.shape[0]
    is_lol = np.zeros(n, dtype=np.bool_)
    is_cs = np.zeros(n, dtype=np.bool_)
    cs_null = np.zeros(n, dtype=np.bool_)

    k = 0
    m_mw = 0.0
    sigma2_mw = 0.0
    m_prev = 0.0
    last_valid_epoch = epoch[0]
    has_last = False

    for i in range(n):
        if new_sv[i]:
            k = 0
            has_last = False

        # Melbourne-Wubbena value missing: loss of lock
        if mw_is_null[i]:
            is_lol[i] = True
            cs_null[i] = True
            k = 0
            continue

        # Gap in the current epoch: loss of lock/satellite setting
        if has_last and epoch[i] - last_valid_epoch > max_gap:
            is_lol[i] = True
            cs_null[i] = True
            k = 0
            last_valid_epoch = epoch[i]
            continue

        value = mw[i]
        # First valid point after a gap or NaN
        if k == 0:
            m_mw = value
            sigma2_mw = sigma_0[i] ** 2
            slip = False
        else:
            sigma = np.sqrt(sigma2_mw)
            deviation = np.abs(value - m_mw)
            delta = np.abs(value - m_prev)
            if (deviation > threshold_std * sigma) and (delta > threshold_abs):
                slip = True
                k = 0
            else:
                slip = False
                m_prev = m_mw
                m_mw = (k * m_mw + value) / (k + 1)
                sigma2_mw = (k * sigma2_mw + (value - m_prev) ** 2) / (k + 1)

        is_cs[i] = slip
        last_valid_epoch = epoch[i]
        has_last = True
        if not slip:
            k += 1
            m_prev = value

    return is_lol, is_cs, cs_null
