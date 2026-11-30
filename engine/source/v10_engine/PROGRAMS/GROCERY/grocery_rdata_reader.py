"""Small MIT-licensed RDS/RDA to pandas bridge for the Grocery route."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import rdata


def _constructors() -> dict:
    constructors = dict(rdata.conversion.DEFAULT_CLASS_MAP)

    def posixct(values, attrs):
        seconds = np.asarray(values, dtype=np.float64)
        return pd.to_datetime(seconds, unit="s", origin="unix", errors="raise", utc=True).tz_convert(None).to_numpy()

    def dataframe_columns(values, attrs):
        if isinstance(values, Mapping):
            return dict(values)
        if isinstance(values, list):
            return {str(i): value for i, value in enumerate(values)}
        raise TypeError("RDATA_FRAME_COLUMNS_NOT_MAPPED")

    constructors["POSIXct"] = posixct
    constructors["data.frame"] = dataframe_columns
    return constructors


def read_objects(path: str | Path) -> dict[str, pd.DataFrame]:
    """Return named R objects as pandas frames, matching the accepted adapter contract."""
    path = Path(path)
    constructors = _constructors()
    if path.suffix.lower() == ".rds":
        value = rdata.read_rds(path, constructor_dict=constructors)
        if isinstance(value, Mapping):
            if all(not isinstance(v, (pd.Series, pd.DataFrame, Mapping, list, tuple)) for v in value.values()):
                return {"rds": pd.DataFrame(value, copy=False)}
            return {str(k): v if isinstance(v, pd.DataFrame) else pd.DataFrame(v, copy=False)
                    for k, v in value.items()}
        if isinstance(value, pd.DataFrame):
            return {"rds": value}
        raise TypeError("RDS_OBJECT_NOT_DATAFRAME")
    objects = rdata.read_rda(path, constructor_dict=constructors)
    result = {}
    for name, value in objects.items():
        if isinstance(value, pd.DataFrame):
            result[str(name)] = value
        elif isinstance(value, Mapping):
            result[str(name)] = pd.DataFrame(value, copy=False)
        else:
            raise TypeError("RDA_OBJECT_NOT_DATAFRAME")
    return result
