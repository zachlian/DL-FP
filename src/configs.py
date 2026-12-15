"""Named model configurations used by every script (smoke test, evaluation, robustness).

Each entry: key -> (wrapper name, constructor kwargs, per-dataset kwarg overrides).
All settings are the official defaults of each model; we tune nothing (equal budget = zero).
"""
from __future__ import annotations

from .models import DepthModel, build_model

# Marigold paper setting (CVPR'24 checkpoint): DDIM 50 steps, ensemble 10, seed 1234,
# native resolution on NYU / KITTI and 756 px on ETH3D (official eval scripts, eval_old/).
# diffusers only accepts multiples of 8, so ETH3D uses 760 (closest to 756; see docs/deviations.md)
MARIGOLD_PAPER = dict(version="v1-0", steps=50, ensemble=10, seed=1234, processing_resolution=0)

CONFIGS: dict[str, tuple[str, dict, dict]] = {
    "dav2_vits": ("dav2", dict(encoder="vits"), {}),
    "dav2_vitb": ("dav2", dict(encoder="vitb"), {}),
    "dav2_vitl": ("dav2", dict(encoder="vitl"), {}),
    "dav2_metric_indoor_vitl": ("dav2", dict(encoder="vitl", metric="indoor"), {}),
    "dav2_metric_outdoor_vitl": ("dav2", dict(encoder="vitl", metric="outdoor"), {}),
    "depthpro_fp16": ("depthpro", dict(fp16=True), {}),
    "depthpro_fp32": ("depthpro", dict(fp16=False), {}),  # precision check only
    "marigold_v1-1_s1_e1": ("marigold", dict(version="v1-1", steps=1, ensemble=1), {}),
    # diffusers defaults of each checkpoint (model_index.json): v1-1 4 steps, v1-0 10 steps, 768 px
    "marigold_v1-1_s4_e1": ("marigold", dict(version="v1-1", steps=4, ensemble=1), {}),
    "marigold_v1-0_s10_e1": ("marigold", dict(version="v1-0", steps=10, ensemble=1), {}),
    # resolution check (Phase 5 optional): the 4-step config at the input resolution instead of 768 px,
    # i.e. KITTI processed at 1216 px (no downsampling) -- tests the Phase 4 resolution hypothesis
    "marigold_v1-1_s4_e1_native": ("marigold", dict(version="v1-1", steps=4, ensemble=1,
                                                    processing_resolution=0), {}),
    # downscaling remedy: the (corrupted) input is shrunk to half size before the unchanged model
    "dav2_vitl_half": ("dav2", dict(encoder="vitl", pre_scale=0.5), {}),
    "depthpro_fp16_half": ("depthpro", dict(fp16=True, pre_scale=0.5), {}),
    # DepthAnything-AC: DA V2-S fine-tuned for robustness, compared with dav2_vits
    "dav2_ac_vits": ("dav2", dict(encoder="vits", ac=True), {}),
    "marigold_v1-0_s50_e10": ("marigold", MARIGOLD_PAPER,
                              {"eth3d": dict(processing_resolution=760)}),
    # paper Table 1 "w/o ensemble" row: same setting, one run
    "marigold_v1-0_s50_e1": ("marigold", {**MARIGOLD_PAPER, "ensemble": 1},
                             {"eth3d": dict(processing_resolution=760)}),
}


def config_kwargs(key: str, dataset: str | None = None) -> tuple[str, dict]:
    name, kwargs, overrides = CONFIGS[key]
    return name, {**kwargs, **overrides.get(dataset, {})}


# model output space per wrapper, needed when re-scoring saved predictions without loading the model
SPACE = {"dav2": "disparity", "marigold": "depth", "depthpro": "metric_depth"}


def output_space(key: str) -> str:
    name, kwargs = config_kwargs(key)
    if name == "dav2" and kwargs.get("metric"):
        return "metric_depth"
    return SPACE[name]


def build_from_config(key: str, dataset: str | None = None) -> DepthModel:
    name, kwargs = config_kwargs(key, dataset)
    return build_model(name, **kwargs)
