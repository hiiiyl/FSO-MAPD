"""Read-only bridge to accepted RCSR-RHCR 046e98c; no upstream source is vendored."""
import hashlib
import json
import os
from pathlib import Path
import sys
from functools import lru_cache
from math import hypot, isfinite

import numpy as np

from geometry import Candidate

HERE = Path(__file__).resolve().parent
REFERENCE = Path(os.environ.get("RCSR_REFERENCE", HERE.parents[1] / "RCSR-RHCR")).resolve()
PIN = "046e98c34411e0ff864ccdfa29079e79ceafe3e8"
SIM = REFERENCE / "experiments" / "simulator"
MAP_IDS = (9400, 9401)


def verify_reference():
    manifest = json.loads((HERE.parent / "src/reference_manifest.json").read_bytes())
    if manifest["commit"] != PIN:
        raise RuntimeError("unexpected reference manifest")
    maps = {f"experiments/simulator/tapes/seed_{s}/tape.json" for s in MAP_IDS}
    names = sorted(name for name in manifest["blobs"]
                   if name.startswith("experiments/simulator/src/") or name in maps)
    for name in names:
        raw = (REFERENCE / name).read_bytes()
        if b"\r\n" in raw:
            raw = raw.replace(b"\r\n", b"\n")
        digest = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if manifest["blobs"][name] != digest:
            raise RuntimeError(f"frozen input mismatch: {name}")
    return len(names)


verify_reference()
sys.path.insert(0, str(SIM / "src"))
from urban_lifelong_planning.belief_goal_release import goal_release_mask
from urban_lifelong_planning.belief_reference_control import SeparatedForwardReferenceControl
from urban_lifelong_planning.delayed_state_channel import StateMessage
from urban_lifelong_planning.fixed_allocator import FixedAllocator
from urban_lifelong_planning.motion_graph import legal_transition
from urban_lifelong_planning.revision_experiment import supported_euclidean_medoid
from urban_lifelong_planning.rhcr_adapted import (
    RHCRAdapted, RHCRConfig, TRACKING_MOVES, IssuedPathAction, PlanningFailure,
    _goal_distance_map, reference_projection, select_joint_starts)
from urban_lifelong_planning.target_pool import PublicTargetPool
from urban_lifelong_planning.task_endpoint_conditioning import PublicTaskNotice
from urban_lifelong_planning.task_history import TaskHistoryComponentEstimator, history_for_control


@lru_cache(maxsize=2)
def city(map_id):
    if map_id not in MAP_IDS:
        raise ValueError("unknown archived map")
    raw = json.loads((SIM / "tapes" / f"seed_{map_id}" / "tape.json").read_bytes())
    mask = np.array(raw["initial_state"]["building_mask"], dtype=bool)
    mask.flags.writeable = False
    return mask


class Network:
    def __init__(self, mask, closed=None):
        self.mask = mask
        self.closed = closed  # temporary entry ban; an occupant may hover or exit
        self.key = mask.tobytes()
        self.adj = {}
        self.distances = {}

    def successors(self, p):
        if p not in self.adj:
            self.adj[p] = tuple((p[0]+dx, p[1]+dy) for dx, dy in TRACKING_MOVES[1:]
                                if (p[0]+dx, p[1]+dy) != self.closed
                                and legal_transition(self.mask, p, (p[0]+dx, p[1]+dy)))
        return self.adj[p]

    def distances_to(self, goal):
        if goal not in self.distances:
            self.distances[goal] = _goal_distance_map(self.mask.shape, self.key, goal, 1.)
        return self.distances[goal]

    def menu(self, start, goal, priority, age, horizon):
        dist = self.distances_to(goal)
        def distance(p):
            return dist[p[1], p[0]]
        initial = distance(start)
        def candidate(path):
            arrival = next((t for t, p in enumerate(path) if distance(p) == 0), horizon+1)
            # A fixed offset keeps inherited integer frontier scores nonnegative.
            gain = 0 if not isfinite(initial) else int(initial - distance(path[-1]))
            first = 0 if not isfinite(initial) else int(initial - distance(path[1]))
            completion = (horizon + 1 - arrival) * 20
            cost = sum((0 if a == b else 3 if a[0]!=b[0] and a[1]!=b[1] else 2)
                       for a, b in zip(path, path[1:]))
            value = 1000 + priority * (completion + 14 * first + 5 * gain) - cost
            if first > 0:
                value += min(age, 12)
            return Candidate(tuple(path), value)
        hover = candidate([start] * (horizon + 1))
        if not isfinite(initial) or initial == 0:
            return (hover,)
        def rank(p):
            return distance(p), (p[0]-goal[0])**2 + (p[1]-goal[1])**2, p
        first_moves = sorted(self.successors(start), key=rank)[:3]
        menu = [hover]
        for first in first_moves:
            path = [start, first]
            while len(path) <= horizon:
                p = path[-1]
                path.append(p if distance(p) == 0 else min(self.successors(p), key=rank, default=p))
            menu.append(candidate(path))
        return tuple(menu)


def track(network, p, ref):
    if ref is None or ref == p:
        return p
    if legal_transition(network.mask, p, ref):
        return ref
    return reference_projection(network.mask, p, ref)
