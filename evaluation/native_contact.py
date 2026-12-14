"""Explicit evaluation-only native-contact contract; legacy defaults stay intact."""
import numpy as np

from evaluation.metrics import PilotMetrics

VERSION = 'parent_distance_m_curvature_10hz_native_contact_5m_20261111'


class NativeContactMetrics(PilotMetrics):
    @property
    def collision(self):
        return self.native_contact

    def result(self):
        return dict(super().result(), collision_mode='native_contact', metric_version=VERSION,
                    envelope_clearance_definition='0.8m enclosing disks; diagnostic only, not exact hull mesh gap')


def install_environment_contract():
    """Install in this inference process only, before creating its environment."""
    import formation.environment as environment
    if getattr(environment.evaluate, '_native_contact_contract', False):
        return
    original = environment.evaluate

    def evaluate(trace, old_topology, goal, cfg):
        info = original(trace, old_topology, goal, cfg)
        contacts = np.asarray(info['native_contact'], bool)
        arrived = np.linalg.norm(trace.positions[-1] - np.asarray(goal), axis=1) <= cfg.goal_radius
        info.update(collision=contacts, success=bool(arrived.all() and not contacts.any()))
        info['terminated'] = bool(info['success'] or contacts.any())
        info['terms']['collision'] = -cfg.collision_weight * contacts.astype(float)
        info['terms']['success'] = np.full(len(contacts), cfg.success_weight * info['success'])
        info['reward'] = sum(info['terms'].values()).astype(np.float32)
        info['collision_mode'] = 'native_contact'
        return info

    evaluate._native_contact_contract = True
    environment.evaluate = evaluate
