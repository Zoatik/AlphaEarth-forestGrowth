import polars as pl


def dms_to_decimal(col_name, limit):
    value = pl.col(col_name).cast(pl.Int64, strict=False)
    magnitude = value.abs()
    minutes = (magnitude // 100) % 100
    seconds = magnitude % 100
    decimal = magnitude // 10000 + minutes / 60 + seconds / 3600
    return pl.when((minutes < 60) & (seconds < 60) & (decimal <= limit)).then(
        value.sign() * decimal
    )


def decimal_to_dms(col_name, limit):
    value = pl.col(col_name).cast(pl.Float64, strict=False)
    magnitude = value.abs()
    total_seconds = (
        (magnitude * 3600)
        .round(0, mode="half_away_from_zero")
        .cast(pl.Int64, strict=False)
    )
    degrees = total_seconds // 3600
    minutes = (total_seconds // 60) % 60
    seconds = total_seconds % 60
    dms = degrees * 10000 + minutes * 100 + seconds
    signed_dms = pl.when(value < 0).then(-dms).otherwise(dms)

    return pl.when(value.is_finite() & (magnitude <= limit)).then(signed_dms)
