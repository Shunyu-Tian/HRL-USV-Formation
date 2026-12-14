"""Assessment only. No diagnostic in this module is an RL reward."""
import math
import numpy as np


def selection_rank(metrics, region):
    n = len(metrics)
    successes = sum(m['success'] for m in metrics)
    contacts = sum(m['collision'] for m in metrics)
    line = region['wide_second_line_fraction']
    spacing = region['wide_second_spacing_error_m']
    covered = region['wide_second_covered_episodes']
    qualified = successes >= math.ceil(5*n/6) and contacts == 0 and covered == n
    score = (line + spacing/5) if line is not None and spacing is not None else 1000.
    whole_error = float(np.mean([m['normalized_formation_error']*5 for m in metrics]))
    width = region['wide_second_width_m'] or 0.
    # Preserve safety ranking even for checkpoints that miss qualification.
    if qualified:
        return (1, -score, successes, -contacts, -whole_error, width)
    return (0, successes, -contacts, -score, -whole_error, width)


def geometry_diagnostics(trace):
    from regional_quality import AXIS, PROGRESS
    rows = trace['samples_10hz']
    goal = np.asarray(__import__('regional_quality').PLAN.get('goal_xy', [37.8, -40.6]))
    sums = np.zeros(5)
    seconds = 0.
    for before, row in zip(rows, rows[1:]):
        dt = row['time_s'] - before['time_s']
        p = np.asarray(row['positions'])
        progress = p.mean(0) @ AXIS
        if not (dt > 0 and row['time_s'] > 20 and PROGRESS[1]+6 < progress < PROGRESS[2]-6
                and np.linalg.norm(p[0]-goal) > 10):
            continue
        distances = []
        bands = []
        for i, parents in enumerate(row['parents']):
            if len(parents) == 2:
                d = np.sort(np.linalg.norm(p[np.array(parents)-1] - p[i], axis=1))
                distances.append(d)
                bands.append(bool(np.all(abs(d-5) <= .5)))
        if not distances:
            continue
        velocity = (p[0] - np.asarray(before['positions'])[0]) / dt
        speed = np.linalg.norm(velocity)
        lateral = 0.
        behind = 0.
        if speed > .1:
            direction = velocity/speed
            deputy = next(i for i, parents in enumerate(row['parents']) if len(parents)==1)
            rel = p[deputy] - p[0]
            lateral = abs(direction[0]*rel[1] - direction[1]*rel[0])
            behind = float(rel @ direction < 0)
        sums += dt*np.array([*np.mean(distances, axis=0), np.mean(bands), lateral, behind])
        seconds += dt
    result = dict(second_wide_observed_s=seconds)
    names = ['near_parent_m','far_parent_m','both_parent_edges_in_band_fraction','deputy_lateral_m','deputy_behind_fraction']
    result.update({key:float(v/seconds) if seconds else None for key,v in zip(names,sums)})
    corrections, saturation = [], []
    for row in trace.get('upper_before_2hz', []):
        raw = np.asarray(row['requested_relative'])
        executed = np.asarray(row['executed_relative'])
        corrections.extend(np.linalg.norm(raw-executed, axis=1).tolist())
        center = np.asarray(row['sector_center_rad'])
        half = np.asarray(row['sector_half_width_rad'])
        angle = np.arctan2(raw[:,1],raw[:,0])
        delta = np.arctan2(np.sin(angle-center),np.cos(angle-center))
        saturation.extend((abs(delta)/np.maximum(half,1e-6) > .95).tolist())
    result['mean_waypoint_projection_m'] = float(np.mean(corrections)) if corrections else None
    result['direction_saturation_fraction'] = float(np.mean(saturation)) if saturation else None
    commands = trace.get('lower_commands_10hz') or []
    for kind in ('nominal', 'executed'):
        result[kind+'_follower_speed_reference_mps'] = float(np.mean([np.asarray(r[kind])[1:,0] for r in commands])) if commands else None
    return result
