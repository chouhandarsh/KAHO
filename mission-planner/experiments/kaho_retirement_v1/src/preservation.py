"""Equations 18–21 and a configurable, version-specific uplink model."""
from dataclasses import dataclass
from math import isfinite

import numpy as np


def transmission_s(size_bytes, rate_bps):
    if not isfinite(rate_bps) or rate_bps<=0 or size_bytes<0:
        raise ValueError("Positive link rate and nonnegative payload needed")
    return 8*size_bytes/rate_bps


def upload_j(serialize_j, transmission_seconds, inclusive_w):
    if min(serialize_j,transmission_seconds,inclusive_w)<0:
        raise ValueError("Energy, time and power must be nonnegative")
    return serialize_j+inclusive_w*transmission_seconds


def retirement_j(return_j, preservation_j, landing_reserve_j):
    return return_j+preservation_j+landing_reserve_j


def retirement_pct(required_j, capacity_j):
    return 100*required_j/capacity_j


@dataclass(frozen=True)
class Link:
    bandwidth_mbps: float
    inclusive_upload_w: float
    setup_latency_s: float
    serialization_scale: float
    availability: bool
    drop_probability: float
    failed_fraction: float
    cached_every_tasks: int
    channel_seed: int

    def __post_init__(self):
        physical=(self.bandwidth_mbps,self.inclusive_upload_w,self.setup_latency_s,self.serialization_scale)
        if (any(not isfinite(x) or x<0 for x in physical) or self.bandwidth_mbps<=0
                or not 0<=self.drop_probability<=1 or not 0<=self.failed_fraction<1
                or self.cached_every_tasks<0):
            raise ValueError("Invalid preservation settings")

    @property
    def rate_bps(self):
        return self.bandwidth_mbps*1e6

    def dropped(self, seed, uav, sortie):
        # A common random number for the same physical aircraft and sortie.
        rng = np.random.default_rng(np.random.SeedSequence([self.channel_seed,seed,uav,sortie]))
        return rng.random()<self.drop_probability


@dataclass(frozen=True)
class Budget:
    bytes: int
    serialize_s: float
    wire_s: float
    latency_s: float
    serialize_j: float
    communications_j: float

    @property
    def total_j(self):
        return self.serialize_j+self.communications_j


def budget(payload, link, hover_w):
    serialization = payload["serialization_s"]*link.serialization_scale
    wire = transmission_s(payload["bytes"],link.rate_bps)
    total = upload_j(hover_w*serialization,wire,link.inclusive_upload_w)
    # Eq. 19 covers wire duration. Setup is the separately declared extension.
    communication = total-hover_w*serialization+link.inclusive_upload_w*link.setup_latency_s
    return Budget(payload["bytes"],serialization,wire,link.setup_latency_s,hover_w*serialization,communication)
