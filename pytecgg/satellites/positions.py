import datetime
import warnings
from typing import Any, Union

import numpy as np
import polars as pl

from pytecgg.context import SUPPORTED_SYSTEMS
from pytecgg.satellites.constants import GPS_EPOCH, KEPLERIAN_POSITION_FIELDS
from pytecgg.satellites.kepler.coordinates import _kepler_satellite_coordinates
from pytecgg.satellites.state_vector.coordinates import (
    _state_vector_coordinates_batch,
)

PREFIX_MAP = {v: k for k, v in SUPPORTED_SYSTEMS.items()}

# Rejects stale records (days or years old). Broadcast records are nominally
# valid ±2 h, but propagated 19 h they still give positions within ~50 m (GPS)
# to ~350 m (BeiDou), far below what TEC geometry needs; sparse nav files rely on it
MAX_KEPLERIAN_RECORD_AGE = datetime.timedelta(hours=24)

_SORTEDNESS_WARNING = "Sortedness of columns cannot be checked when 'by' groups provided"


def _infer_schema_overrides(records: list[dict[str, Any]]) -> dict[str, pl.DataType]:
    """Infer stable schema overrides for mixed GLONASS ephemeris records."""
    overrides: dict[str, pl.DataType] = {}

    if not records:
        return overrides

    for key in records[0]:
        sample = next((record.get(key) for record in records if record.get(key) is not None), None)
        if isinstance(sample, str):
            overrides[key] = pl.String
        elif isinstance(sample, bool):
            overrides[key] = pl.Boolean
        elif isinstance(sample, (int, np.integer)):
            overrides[key] = pl.Int64
        elif isinstance(sample, (float, np.floating)):
            overrides[key] = pl.Float64

    return overrides


def _emit_warnings(system: str, missing: set[str], failed: set[str]) -> None:
    """Helper function to emit warnings for missing or failed satellite coordinate calculations."""

    if missing:
        sorted_missing = sorted(missing)
        n_sv = len(missing)

        # If more than 8 missing, show only some
        if n_sv > 8:
            sv_ids = ", ".join(sorted_missing[:5]) + f"... (+ {n_sv - 5} more)"
        else:
            sv_ids = ", ".join(sorted_missing)

        verb = "has" if n_sv == 1 else "have"
        pron = "It" if n_sv == 1 else "These"

        if system == "GLONASS":
            info = f"One or more ephemerides are missing for {sv_ids}"
            reason = (
                f"{pron} may be missing from NAV file or the time gap may be too large"
            )
        else:
            info = f"{sv_ids} {verb} no valid ephemerides"
            reason = f"{pron} may be missing from NAV file, more than 24 h away from the observation, or {verb} been excluded due to invalid/incomplete parameters"

        warnings.warn(
            f"[{system}] {info}. Coordinates set to NaN.\n" f"ℹ️  {reason}.\n",
            RuntimeWarning,
        )

    if failed:
        sv_ids = ", ".join(sorted(failed))
        warnings.warn(
            f"[{system}] Calculation failed for {sv_ids}. Coordinates set to NaN.\n",
            RuntimeWarning,
        )


def _keplerian_coordinates(
    sv_ids: pl.Series,
    epochs: pl.Series,
    ephem_dict: dict[str, Union[dict[str, Any], list[dict[str, Any]]]],
    gnss_system: str,
) -> pl.DataFrame:
    """
    Compute coordinates of Keplerian satellites (GPS, Galileo, BeiDou, QZSS), using
    for each observation the broadcast record nearest in time, within
    ``MAX_KEPLERIAN_RECORD_AGE``. Rows without such a record get NaN.
    """
    fields = ["gps_week", *KEPLERIAN_POSITION_FIELDS]
    records = [
        {"sv": sv, "datetime": record["datetime"], **{f: record.get(f) for f in fields}}
        for sv, sv_records in ephem_dict.items()
        # A plain dict is a single legacy / hand-built record
        for record in ([sv_records] if isinstance(sv_records, dict) else sv_records)
    ]
    df_eph = (
        pl.DataFrame(
            records,
            schema={"sv": pl.String, "datetime": epochs.dtype, **{f: pl.Float64 for f in fields}},
        )
        .drop_nulls()
        .sort("datetime")
    )

    df_obs = pl.DataFrame({"sv": sv_ids, "epoch": epochs}).with_row_index("_row")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_SORTEDNESS_WARNING)
        df_joined = (
            df_obs.sort("epoch")
            .join_asof(
                df_eph,
                left_on="epoch",
                right_on="datetime",
                by="sv",
                strategy="nearest",
                tolerance=MAX_KEPLERIAN_RECORD_AGE,
            )
            .sort("_row")
        )

    has_eph = df_joined["sqrta"].is_not_null().to_numpy()
    df_valid = df_joined.filter(pl.Series(has_eph))
    obs_gpst_s = df_valid["epoch"].dt.epoch("us").to_numpy() / 1e6 - GPS_EPOCH.timestamp()

    xyz = np.full((df_joined.height, 3), np.nan)
    xyz[has_eph] = _kepler_satellite_coordinates(
        {f: df_valid[f].to_numpy() for f in fields}, obs_gpst_s, gnss_system
    )

    sv_arr = df_joined["sv"].to_numpy()
    failed = has_eph & ~np.isfinite(xyz).all(axis=1)
    _emit_warnings(gnss_system, set(sv_arr[~has_eph]), set(sv_arr[failed]))

    return pl.DataFrame(
        {"sv": sv_ids, "epoch": epochs, "sat_x": xyz[:, 0], "sat_y": xyz[:, 1], "sat_z": xyz[:, 2]}
    )


def _state_vector_coordinates(df_joined: pl.DataFrame, **kwargs: Any) -> pl.DataFrame:
    """
    Compute GLONASS coordinates by state-vector integration, all rows at once.

    ``df_joined`` is the join_asof result of observations (sv, epoch) with the
    nearest ephemeris message; rows without one have null ``satPosX``.
    """
    n = df_joined.height
    xyz = np.full((n, 3), np.nan)
    sv_arr = df_joined["sv"].to_numpy()

    if "satPosX" in df_joined.columns:
        has_eph = df_joined["satPosX"].is_not_null().to_numpy()
    else:
        has_eph = np.zeros(n, dtype=bool)

    if has_eph.any():
        df_valid = df_joined.filter(pl.Series(has_eph))

        def column(name: str) -> np.ndarray:
            if name not in df_valid.columns:
                return np.full(df_valid.height, np.nan)
            return df_valid[name].cast(pl.Float64).fill_null(np.nan).to_numpy()

        eph = {
            name: column(name)
            for name in (
                *(f"satPos{c}" for c in "XYZ"),
                *(f"vel{c}" for c in "XYZ"),
                *(f"accel{c}" for c in "XYZ"),
                "leap_seconds",
            )
        }
        eph_us = df_valid["datetime"].dt.epoch("us").fill_null(0).to_numpy()
        obs_us = df_valid["epoch"].dt.epoch("us").to_numpy()
        xyz[has_eph] = _state_vector_coordinates_batch(
            eph, eph_us, obs_us, error_estimate=kwargs.get("error_estimate", "normal")
        )

    failed = has_eph & ~np.isfinite(xyz).all(axis=1)
    _emit_warnings("GLONASS", set(sv_arr[~has_eph]), set(sv_arr[failed]))

    return pl.DataFrame(
        {
            "sv": df_joined["sv"],
            "epoch": df_joined["epoch"],
            "sat_x": xyz[:, 0],
            "sat_y": xyz[:, 1],
            "sat_z": xyz[:, 2],
        }
    )


def satellite_coordinates(
    sv_ids: pl.Series,
    epochs: pl.Series,
    ephem_dict: dict[str, Union[dict[str, Any], list[dict[str, Any]]]],
    **kwargs: Any,
) -> pl.DataFrame:
    """
    Compute Earth-Centered Earth-Fixed (ECEF) coordinates for GNSS satellites.

    The function supports GPS, Galileo, BeiDou, QZSS (using Keplerian orbits)
    and GLONASS (using state-vector propagation).

    Parameters
    ----------
    sv_ids : pl.Series
        Series containing satellite identifiers (e.g., 'G01', 'E23', 'R01')
    epochs : pl.Series
        Series containing observation times as datetime objects
    ephem_dict : dict
        Ephemeris data as returned by `prepare_ephemeris`: {sv_id: list[dict]}.
        For Keplerian systems a single dict per satellite is also accepted.
    **kwargs : Any
        Additional parameters for GLONASS state-vector propagation:
        - t_res : float or None, optional
            Time resolution (in seconds) for sampling the ODE solver solution
            - if float: the trajectory is sampled at fixed intervals
            - if None (default): the solver selects internal time steps automatically.
        - error_estimate : Literal["coarse", "normal", "fine"], optional
            Error tolerance level:
            - "coarse": ~2000 meters precision, faster
            - "normal": ~200 meters precision, balanced (default)
            - "fine": ~20 meters precision, slower

        These additional parameters are ignored for non-GLONASS systems

    Returns
    -------
    pl.DataFrame
        DataFrame with columns: 'sv', 'epoch', 'sat_x', 'sat_y', 'sat_z'
        containing satellite ECEF coordinates in meters
    """
    # Observation tables repeat each (sv, epoch) once per observable: compute
    # each position once and broadcast it back to every row
    df_in = pl.DataFrame({"sv": sv_ids, "epoch": epochs})
    df_unique = df_in.unique()
    if df_unique.height < df_in.height:
        coords = satellite_coordinates(
            df_unique["sv"], df_unique["epoch"], ephem_dict, **kwargs
        )
        return df_in.join(coords, on=["sv", "epoch"], how="left").sort("epoch")

    unique_svs = sv_ids.unique().to_list()
    systems_in_data = {sv[0] for sv in unique_svs if sv[0] in PREFIX_MAP}

    results = []

    for prefix in systems_in_data:
        system_name = PREFIX_MAP[prefix]

        # Filter data for the current system
        mask = sv_ids.str.starts_with(prefix)
        sys_sv_ids = sv_ids.filter(mask)
        sys_epochs = epochs.filter(mask)

        if system_name == "GLONASS":
            # State-vector logic (DataFrame join_asof)
            eph_list = []
            for sv_ in ephem_dict:
                if sv_.startswith("R"):
                    # Ensure SV ID is present in the dictionaries for joining
                    for record in ephem_dict[sv_]:  # type: ignore
                        record["sv"] = sv_
                        eph_list.append(record)

            df_obs = pl.DataFrame({"sv": sys_sv_ids, "epoch": sys_epochs}).sort(["sv", "epoch"])
            if eph_list:
                df_eph = pl.DataFrame(
                    eph_list,
                    schema_overrides=_infer_schema_overrides(eph_list),
                    infer_schema_length=len(eph_list),
                ).sort("datetime")
            else:
                df_eph = pl.DataFrame(schema={"sv": pl.String, "datetime": pl.Datetime})

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=_SORTEDNESS_WARNING)
                df_joined = df_obs.join_asof(
                    df_eph,
                    left_on="epoch",
                    right_on="datetime",
                    by="sv",
                    strategy="nearest",
                    tolerance="45m",
                )

            results.append(_state_vector_coordinates(df_joined, **kwargs))

        else:
            sys_ephem_dict = {
                k: v for k, v in ephem_dict.items() if k.startswith(prefix)
            }
            results.append(
                _keplerian_coordinates(sys_sv_ids, sys_epochs, sys_ephem_dict, system_name)
            )

    if not results:
        return pl.DataFrame(
            schema={
                "sv": pl.String,
                "epoch": epochs.dtype,
                "sat_x": pl.Float64,
                "sat_y": pl.Float64,
                "sat_z": pl.Float64,
            }
        )

    return pl.concat(results).sort("epoch")
