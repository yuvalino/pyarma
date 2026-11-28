"""Cameras and frustum culling (numpy only).

World space is the engine's: x east, y up, z north (left-handed).  Matrices
act on column vectors; clip space follows WebGPU (depth 0..1, y up).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Camera", "look_at", "perspective", "orthographic", "frustum_planes",
           "spheres_in_frustum", "aabbs_in_frustum", "sun_direction"]


def _norm(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def look_at(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float64)
    f = _norm(np.asarray(target, dtype=np.float64) - eye)
    up = np.asarray(up, dtype=np.float64)
    if abs(float(f @ _norm(up))) > 0.9999:          # looking straight along up: pick another up
        up = np.array([0.0, 0.0, 1.0]) if abs(f[1]) > 0.9 else np.array([0.0, 1.0, 0.0])
    r = _norm(np.cross(up, f))
    u = np.cross(f, r)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = r, u, f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fov_y_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    ys = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    m = np.zeros((4, 4))
    m[0, 0] = ys / aspect
    m[1, 1] = ys
    m[2, 2] = far / (far - near)
    m[2, 3] = -near * far / (far - near)
    m[3, 2] = 1.0
    return m


def orthographic(width: float, height: float, near: float, far: float) -> np.ndarray:
    m = np.eye(4)
    m[0, 0] = 2.0 / width
    m[1, 1] = 2.0 / height
    m[2, 2] = 1.0 / (far - near)
    m[2, 3] = -near / (far - near)
    return m


def frustum_planes(view_proj: np.ndarray) -> np.ndarray:
    """(6, 4) inward-facing planes (a, b, c, d), normalised: left, right, bottom, top, near, far."""
    m = view_proj
    planes = np.stack([m[3] + m[0], m[3] - m[0], m[3] + m[1], m[3] - m[1], m[2], m[3] - m[2]])
    return planes / np.linalg.norm(planes[:, :3], axis=1, keepdims=True)


def spheres_in_frustum(planes: np.ndarray, centers: np.ndarray, radii) -> np.ndarray:
    """Boolean mask of spheres that touch the frustum."""
    d = centers @ planes[:, :3].T + planes[:, 3]
    return (d >= -np.asarray(radii)[..., None]).all(axis=1)


def aabbs_in_frustum(planes: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Boolean mask of boxes that touch the frustum (conservative)."""
    n = planes[:, :3]
    # the box corner furthest along each plane normal
    p = np.where(n[None, :, :] >= 0, hi[:, None, :], lo[:, None, :])
    d = (p * n[None]).sum(-1) + planes[None, :, 3]
    return (d >= 0).all(axis=1)


def sun_direction(azimuth_deg: float = 135.0, elevation_deg: float = 50.0) -> np.ndarray:
    """Unit vector pointing *towards* the sun.  Azimuth is clockwise from north."""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])


@dataclass
class Camera:
    """Perspective look-at camera, or top-down/any-direction orthographic camera."""
    position: np.ndarray
    target: np.ndarray
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    fov: float = 60.0                 # vertical field of view, degrees (perspective)
    near: float = 0.5
    far: float = 4000.0
    ortho_height: float | None = None   # world-space height of the view; None = perspective
    aspect: float = 16 / 9

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float64)
        self.target = np.asarray(self.target, dtype=np.float64)
        self.up = np.asarray(self.up, dtype=np.float64)

    @classmethod
    def top_down(cls, center_x: float, center_z: float, radius: float, aspect: float = 1.0,
                 altitude: float = 3000.0) -> "Camera":
        """Orthographic camera looking straight down, north up, covering at least ``radius`` around the centre."""
        height = 2.0 * radius
        if aspect < 1.0:
            height = height / aspect
        return cls(position=[center_x, altitude, center_z], target=[center_x, 0.0, center_z],
                   up=[0.0, 0.0, 1.0], near=1.0, far=altitude + 2000.0, ortho_height=height, aspect=aspect)

    @classmethod
    def oblique(cls, center, radius: float, aspect: float = 16 / 9, azimuth_deg: float = 215.0,
                elevation_deg: float = 35.0, fov: float = 50.0) -> "Camera":
        """Perspective camera looking at ``center`` from a compass direction, framing ``radius``."""
        center = np.asarray(center, dtype=np.float64)
        fov_h = 2 * math.atan(math.tan(math.radians(fov) / 2) * aspect)
        dist = radius / math.tan(min(math.radians(fov), fov_h) / 2) * 1.05
        az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
        offset = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)]) * dist
        return cls(position=center + offset, target=center, fov=fov, near=max(0.5, dist * 0.002),
                   far=dist + radius * 6 + 500.0, aspect=aspect)

    @property
    def is_ortho(self) -> bool:
        return self.ortho_height is not None

    @property
    def forward(self) -> np.ndarray:
        return _norm(self.target - self.position)

    def view(self) -> np.ndarray:
        return look_at(self.position, self.target, self.up)

    def projection(self) -> np.ndarray:
        if self.is_ortho:
            return orthographic(self.ortho_height * self.aspect, self.ortho_height, self.near, self.far)
        return perspective(self.fov, self.aspect, self.near, self.far)

    def view_proj(self) -> np.ndarray:
        return self.projection() @ self.view()

    def pixels_per_meter(self, distance, image_height: int):
        """Projected size in pixels of one metre at ``distance`` from the camera."""
        if self.is_ortho:
            return np.full_like(np.asarray(distance, dtype=np.float64), image_height / self.ortho_height)
        k = image_height / (2.0 * math.tan(math.radians(self.fov) * 0.5))
        return k / np.maximum(np.asarray(distance, dtype=np.float64), 1e-3)

    def ground_bounds(self) -> tuple[float, float, float, float]:
        """Conservative x/z bounding rectangle of everything the camera can see."""
        inv = np.linalg.inv(self.view_proj())
        corners = np.array([[x, y, z, 1.0] for x in (-1, 1) for y in (-1, 1) for z in (0, 1)])
        w = corners @ inv.T
        w = w[:, :3] / w[:, 3:4]
        return float(w[:, 0].min()), float(w[:, 2].min()), float(w[:, 0].max()), float(w[:, 2].max())
