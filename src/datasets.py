"""Test sets, read straight from the evaluation tar files released by the Marigold authors.

The file lists, depth decoding, depth ranges and evaluation masks follow the Marigold
evaluation code (third_party/Marigold/src/dataset), so every model is scored on exactly
the same pixels:

| dataset | images | depth range | evaluation mask |
|---|---|---|---|
| NYUv2 test | 654 | 1e-3 .. 10 m | Eigen crop [45:471, 41:601] |
| KITTI Eigen test | 652 (of 697, the rest have no GT) | 1e-5 .. 80 m | KITTI benchmark crop to 1216x352, then Eigen crop |
| ETH3D | 454 | > 1e-5 m | none (all valid laser points) |
"""
from __future__ import annotations

import tarfile
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .paths import DATA, THIRD_PARTY

SPLITS = THIRD_PARTY / "Marigold" / "data_split"

# NYUv2 Kinect RGB intrinsics (Silberman et al.), used by analysis A2
NYU_FOCAL_PX = 518.8579


@dataclass
class Sample:
    id: str
    rgb: np.ndarray          # (H, W, 3) uint8 RGB, what the model sees
    depth: np.ndarray        # (H, W) float32 metres, 0 where no GT
    mask: np.ndarray         # (H, W) bool, pixels that are scored
    focal_px: Optional[float]


class TarDataset:
    name = "base"
    min_depth = 0.0
    max_depth = np.inf

    def __init__(self, tar_path, list_path, limit: Optional[int] = None):
        self.tar_path = tar_path
        self.entries = [line.split() for line in open(list_path, encoding="utf-8") if line.strip()]
        self.entries = self._filter(self.entries)
        if limit is not None:
            self.entries = self.entries[:limit]
        self._tar = None

    def _filter(self, entries):
        return entries

    # tar members are stored as "./<relative path>"
    def _read_bytes(self, rel_path: str) -> bytes:
        if self._tar is None:
            self._tar = tarfile.open(self.tar_path)
        return self._tar.extractfile("./" + rel_path).read()

    def _read_image(self, rel_path: str, flags=cv2.IMREAD_UNCHANGED) -> np.ndarray:
        img = cv2.imdecode(np.frombuffer(self._read_bytes(rel_path), np.uint8), flags)
        if img is None:
            raise IOError(f"cannot decode {rel_path} in {self.tar_path}")
        return img

    def _read_rgb(self, rel_path: str) -> np.ndarray:
        return cv2.cvtColor(self._read_image(rel_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def _range_mask(self, depth: np.ndarray) -> np.ndarray:
        return (depth > self.min_depth) & (depth < self.max_depth)

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, i: int) -> Sample:
        raise NotImplementedError

    def close(self):
        if self._tar is not None:
            self._tar.close()
            self._tar = None


class NYUv2(TarDataset):
    name = "nyuv2"
    min_depth, max_depth = 1e-3, 10.0

    def __init__(self, limit=None):
        super().__init__(DATA / "nyuv2" / "nyu_labeled_extracted.tar",
                         SPLITS / "nyu_depth" / "labeled" / "filename_list_test.txt", limit)

    def __getitem__(self, i):
        rgb_path, depth_path, _filled = self.entries[i]
        rgb = self._read_rgb(rgb_path)
        depth = self._read_image(depth_path).astype(np.float32) / 1000.0  # uint16 mm -> m
        mask = self._range_mask(depth)
        return Sample(rgb_path, rgb, depth, mask & self.eval_region(depth.shape), NYU_FOCAL_PX)

    @staticmethod
    def eval_region(shape) -> np.ndarray:
        """Eigen crop: the scored image region, the same for every image (no GT involved)."""
        region = np.zeros(shape, dtype=bool)
        region[45:471, 41:601] = True
        return region


class KITTIEigen(TarDataset):
    name = "kitti"
    min_depth, max_depth = 1e-5, 80.0
    CROP_H, CROP_W = 352, 1216

    def __init__(self, limit=None):
        super().__init__(DATA / "kitti" / "kitti_eigen_split_test.tar",
                         SPLITS / "kitti_depth" / "eigen_test_files_with_gt.txt", limit)

    def _filter(self, entries):
        return [e for e in entries if e[1] != "None"]  # 45 frames have no projected GT

    @classmethod
    def benchmark_crop(cls, img):
        """Bottom-centre crop to 1216x352 (KITTI benchmark size), as in the Marigold code."""
        h, w = img.shape[:2]
        top, left = h - cls.CROP_H, (w - cls.CROP_W) // 2
        return img[top:top + cls.CROP_H, left:left + cls.CROP_W]

    def __getitem__(self, i):
        rgb_path, depth_path, focal = self.entries[i]
        rgb = self.benchmark_crop(self._read_rgb(rgb_path))
        depth = self.benchmark_crop(self._read_image(depth_path)).astype(np.float32) / 256.0
        mask = self._range_mask(depth)
        # the crop keeps the principal axis scale, so the focal length is unchanged
        return Sample(rgb_path, rgb, depth, mask & self.eval_region(depth.shape), float(focal))

    @staticmethod
    def eval_region(shape) -> np.ndarray:
        """Eigen crop (relative coordinates): the scored image region, the same for every image."""
        h, w = shape
        region = np.zeros(shape, dtype=bool)
        region[int(0.3324324 * h):int(0.91351351 * h), int(0.0359477 * w):int(0.96405229 * w)] = True
        return region


class ETH3D(TarDataset):
    name = "eth3d"
    min_depth, max_depth = 1e-5, np.inf
    HEIGHT, WIDTH = 4032, 6048

    def __init__(self, limit=None):
        super().__init__(DATA / "eth3d" / "eth3d.tar",
                         SPLITS / "eth3d_depth" / "eth3d_filename_list.txt", limit)

    def __getitem__(self, i):
        rgb_path, depth_path = self.entries[i][:2]
        rgb = self._read_rgb(rgb_path)
        depth = np.frombuffer(self._read_bytes(depth_path), dtype=np.float32).copy()
        depth[~np.isfinite(depth)] = 0.0
        depth = depth.reshape(self.HEIGHT, self.WIDTH)
        return Sample(rgb_path, rgb, depth, self._range_mask(depth), None)


DATASETS = {"nyuv2": NYUv2, "kitti": KITTIEigen, "eth3d": ETH3D}


def build_dataset(name: str, limit: Optional[int] = None) -> TarDataset:
    return DATASETS[name](limit=limit)
