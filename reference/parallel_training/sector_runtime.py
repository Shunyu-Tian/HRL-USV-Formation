"""Expand only the dual-parent correction wedge within this process."""
import math

_base_sector = None


def install(extra_deg):
    global _base_sector
    if extra_deg not in (0., 30., 45.):
        raise ValueError('Expected a preregistered sector angle')
    import torch
    import formation.waypoints as waypoints
    import formation.safe_waypoints as shield
    import formation.td3 as original_td3
    import formation.numeric_td3 as numeric_td3
    if _base_sector is None:
        _base_sector = waypoints.parent_sector

    def expanded(observations, roles):
        center, half = _base_sector(observations, roles)
        margin = (roles == 1).to(half.dtype) * math.radians(extra_deg)
        return center, torch.clamp(half + margin, max=math.pi)

    for module in (waypoints, shield, original_td3, numeric_td3):
        module.parent_sector = expanded

    cls = numeric_td3.TD3
    if not hasattr(cls, '_base_sector_contract'):
        cls._base_sector_contract = cls._action_contract
    def contract(self):
        return (*self._base_sector_contract(), 'dual_parent_extra_deg', float(extra_deg))
    cls._action_contract = contract
