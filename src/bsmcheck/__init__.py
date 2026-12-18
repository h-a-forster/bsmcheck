"""bsmcheck: Arbitrary-precision numerical certifier and audit suite for option pricing."""

from bsmcheck.oracle import (
    oracle_black76_greeks,
    oracle_black76_price,
    oracle_bsm_greeks,
    oracle_bsm_price,
    oracle_implied_vol,
)

__all__ = [
    "oracle_black76_greeks",
    "oracle_black76_price",
    "oracle_bsm_greeks",
    "oracle_bsm_price",
    "oracle_implied_vol",
]
__version__ = "0.1.0"
