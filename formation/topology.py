"""Synchronous full-position broadcast and auction-based Henneberg construction.

Physical IDs are 1-based. No radio range, packet loss, or stale packets are
silently added to the paper's common-position-snapshot communication model.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Topology:
    order: tuple[int, ...]
    parents: tuple[tuple[int, ...], ...]
    roles: tuple[str, ...]

    @property
    def edges(self):
        return tuple((parent, i + 1) for i, ps in enumerate(self.parents) for parent in ps)


def reconstruct(positions) -> Topology:
    """Eqs. ahc_deputy_selection--ahc_edge_set; lexicographic exact ties."""
    p = np.asarray(positions, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 1 or not np.isfinite(p).all():
        raise ValueError("positions must be finite (n,2), in physical ID order")
    n = len(p)
    distance = np.linalg.norm(p[:, None] - p[None, :], axis=-1)
    selected, remaining = [1], set(range(2, n + 1))
    parents = [()] * n
    roles = ["L"] + ["F"] * (n - 1)
    if remaining:
        deputy = min(remaining, key=lambda i: (distance[0, i - 1], i))
        selected.append(deputy)
        remaining.remove(deputy)
        parents[deputy - 1] = (1,)
        roles[deputy - 1] = "D"
    while remaining:
        bids = []
        for i in sorted(remaining):
            cost, pair = min(
                (sum(distance[j - 1, i - 1] for j in pair), pair)
                for pair in combinations(sorted(selected), 2)
            )
            bids.append((cost, i, pair))
        _, winner, pair = min(bids)
        parents[winner - 1] = pair
        selected.append(winner)
        remaining.remove(winner)
    return Topology(tuple(selected), tuple(parents), tuple(roles))


def role_indices(roles):
    """Critic/actor encoding: deputy=0, follower=1; leader is separate."""
    if any(r not in ("D", "F") for r in roles):
        raise ValueError("Only nonleader roles D/F can enter the shared TD3")
    return np.array([0 if r == "D" else 1 for r in roles], dtype=np.int64)


class PositionBroadcast:
    """Require all packets from one cycle, then give each receiver the same snapshot."""

    def __init__(self, team_size):
        if team_size < 1:
            raise ValueError("team_size must be positive")
        self.team_size = team_size
        self.last_cycle = -1

    def exchange(self, cycle, packets):
        if cycle <= self.last_cycle or len(packets) != self.team_size:
            raise ValueError("Broadcast requires a new cycle and exactly one packet per USV")
        by_id = {}
        for packet in packets:
            if packet["cycle"] != cycle or packet["vehicle_id"] in by_id:
                raise ValueError("Mixed-cycle or duplicate position packets")
            by_id[packet["vehicle_id"]] = packet["position"]
        if set(by_id) != set(range(1, self.team_size + 1)):
            raise ValueError("Missing or unknown physical vehicle identity")
        snapshot = np.asarray([by_id[i] for i in range(1, self.team_size + 1)], dtype=float)
        reconstruct(snapshot)  # validate before accepting the cycle
        self.last_cycle = cycle
        return tuple(snapshot.copy() for _ in range(self.team_size))
