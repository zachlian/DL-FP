"""Model registry: build any wrapper from a short name used in configs and results."""
from .base import DepthModel, DepthPrediction


def build_model(name: str, **kwargs) -> DepthModel:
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
