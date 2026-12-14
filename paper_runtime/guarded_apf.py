"""Protect a small part of the follower speed margin in the APF outer band."""

from interventions import LocalAPF


class GuardedAPF(LocalAPF):
    def __init__(self, settings):
        super().__init__(settings)
        guard = settings['speed_guard']
        self.fade_start = float(guard['fade_start_m'])
        self.full_guard = float(guard['full_guard_m'])
        self.speed_floor = float(guard['speed_floor_mps'])
        self.nominal_fraction = float(guard['nominal_fraction'])
        if not (0.9 < self.fade_start < self.full_guard <= self.d0
                and 0 < self.speed_floor < 0.6 and 0 < self.nominal_fraction < 1):
            raise ValueError('Invalid APF outer-band speed guard')

    def apply(self, nominal, ranges, indices=(1, 2, 3)):
        result, details = super().apply(nominal, ranges, indices)
        for i, detail in zip(indices, details):
            original_speed = float(result[i, 0])
            nominal_speed = float(nominal[i, 0])
            corridor = detail['corridor_range_m']
            front = detail['front_range_m']
            clearance = front if corridor is None else min(front, corridor)
            if not detail['emergency'] and clearance > self.fade_start:
                blend = min(1.0, (clearance - self.fade_start) / (self.full_guard - self.fade_start))
                floor = min(self.speed_floor, self.nominal_fraction * nominal_speed)
                result[i, 0] = original_speed + blend * max(0.0, floor - original_speed)
            guarded_speed = float(result[i, 0])
            detail.update(nominal_speed_mps=nominal_speed,
                          original_apf_speed_mps=original_speed,
                          guarded_apf_speed_mps=guarded_speed,
                          speed_guard_raised=guarded_speed > original_speed + 1e-6,
                          intervened=(abs(guarded_speed - nominal_speed) > 1e-6
                                      or abs(float(result[i, 1]) - float(nominal[i, 1])) > 1e-6))
        return result, details
