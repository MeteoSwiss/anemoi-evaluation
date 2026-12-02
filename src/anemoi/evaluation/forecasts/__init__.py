"""Forecast sources that other packages register under the entry-point group `anemoi.evaluation.forecasts`; the
config names one as `forecast: {name: kwargs}` and the factory is called with the kwargs.

Keep this package empty: the registry imports every module in it on the first lookup and swallows their errors."""

from anemoi.utils.registry import Registry

_REGISTRY = Registry(__name__)


def registry() -> Registry:
    """The forecast-source registry."""
    return _REGISTRY
