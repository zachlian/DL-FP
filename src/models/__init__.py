"""Model registry: build any wrapper from a short name used in configs and results."""
from .base import DepthModel, DepthPrediction


def build_model(name: str, pre_scale: float | None = None, **kwargs) -> DepthModel:
    if pre_scale is not None:  # shrink the input first (robustness remedy)
        from .prescale import PreScaled
        return PreScaled(build_model(name, **kwargs), pre_scale)
    if name == "dav2":
        from .dav2 import DepthAnythingV2Model
        return DepthAnythingV2Model(**kwargs)
    if name == "marigold":
        from .marigold import MarigoldModel
        return MarigoldModel(**kwargs)
    if name == "depthpro":
        from .depthpro import DepthProModel
        return DepthProModel(**kwargs)
    raise ValueError(f"unknown model: {name}")


__all__ = ["DepthModel", "DepthPrediction", "build_model"]
