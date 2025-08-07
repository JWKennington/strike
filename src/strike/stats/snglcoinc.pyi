"""Type stubs for strike.stats.snglcoinc module"""

from typing import Any, Callable, Dict, FrozenSet, Optional

import numpy as np
from numpy.typing import NDArray

def light_travel_time(instrument1: str, instrument2: str) -> float: ...

class LnLikelihoodRatioMixin:
    numerator: Callable[..., float]
    denominator: Callable[..., float]
    def __call__(self, *args: Any, **kwargs: Any) -> float: ...

class CoincRates:
    """Coincidence rate calculation class"""

    def __init__(
        self, instruments: FrozenSet[str], delta_t: float, min_instruments: int
    ) -> None: ...
    instruments: FrozenSet[str]
    delta_t: float
    min_instruments: int
