"""Relative annular waypoints facing the current AHC parent set."""
import numpy as np
import torch


def parent_sector(observations, roles):
    """Return the center and half-width of each parent's feasible angular wedge.

    The final six upper observation entries are two parent displacement vectors
    divided by spacing, followed by their masks. A deputy faces its one parent
    within +/-90 degrees. A follower faces both parents simultaneously: the
    intersection of the two parent-facing semicircles.
    """
    if observations.ndim != 2 or observations.shape[1] < 6 or roles.shape != (len(observations),):
        raise ValueError("Expected batched upper observations and D/F roles")
    vectors = observations[:, -6:-2].reshape(-1, 2, 2)
    masks = observations[:, -2:]
    first, second = vectors[:, 0], vectors[:, 1]
    first_angle = torch.atan2(first[:, 1], first[:, 0])
    second_angle = torch.atan2(second[:, 1], second[:, 0])
    difference = torch.atan2(torch.sin(second_angle-first_angle),
                             torch.cos(second_angle-first_angle))
    follower = roles == 1
    center = first_angle + torch.where(follower, difference / 2, torch.zeros_like(difference))
    half_width = torch.where(follower, (torch.pi-difference.abs()) / 2,
                             torch.full_like(difference, torch.pi / 2))
    valid = (masks[:, 0] > .5) & (torch.linalg.vector_norm(first, dim=1) > 1e-8)
    valid &= ~follower | ((masks[:, 1] > .5) &
                          (torch.linalg.vector_norm(second, dim=1) > 1e-8))
    # Malformed synthetic observations used by standalone network tests retain
    # the original full-circle domain. Real environment observations are valid.
    return (torch.where(valid, center, torch.zeros_like(center)),
            torch.where(valid, half_width, torch.full_like(half_width, torch.pi)))


def sector_contains(actions, observations, roles, tolerance=1e-6):
    center, half_width = parent_sector(observations, roles)
    angle = torch.atan2(actions[:, 1], actions[:, 0])
    delta = torch.atan2(torch.sin(angle-center), torch.cos(angle-center))
    return delta.abs() <= half_width + tolerance


def sample_parent_sector(rng, observations, roles, radius_min, radius_max):
    """Uniform-area exploration restricted to the current AHC parent wedge."""
    obs = torch.as_tensor(observations, dtype=torch.float32)
    role = torch.as_tensor(roles, dtype=torch.long)
    center, half_width = parent_sector(obs, role)
    center, half_width = center.numpy(), half_width.numpy()
    radius = np.sqrt(rng.uniform(radius_min**2, radius_max**2, len(obs)))
    angle = center + rng.uniform(-1., 1., len(obs)) * half_width
    return np.column_stack((radius*np.cos(angle), radius*np.sin(angle))).astype(np.float32)


def sample_annulus(rng, count, radius_min, radius_max):
    # Uniform area, not uniform radius. This is warm-up, not actor perturbation.
    radius = np.sqrt(rng.uniform(radius_min**2, radius_max**2, count))
    angle = rng.uniform(-np.pi, np.pi, count)
    return np.column_stack((radius*np.cos(angle), radius*np.sin(angle))).astype(np.float32)


def bounded_noise(offset, noise, radius_min, radius_max, clip_m, max_fraction=.2):
    """Keep BOTH the final displacement cap and annular feasibility.

    Radial projection onto a non-convex annulus can increase perturbation length.
    Backtrack the Cartesian noise for those rows; never clip world coordinates.
    Used identically for behavior and TD3 target-policy smoothing.
    """
    radius = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
    limit = torch.minimum(radius * max_fraction, torch.full_like(radius, clip_m))
    length = torch.linalg.vector_norm(noise, dim=-1, keepdim=True)
    delta = noise * torch.minimum(torch.ones_like(length), limit / length.clamp_min(1e-12))
    for _ in range(16):
        proposed = offset + delta
        norm = torch.linalg.vector_norm(proposed, dim=-1, keepdim=True)
        candidate = proposed * (norm.clamp(radius_min, radius_max) / norm.clamp_min(1e-12))
        actual = torch.linalg.vector_norm(candidate-offset, dim=-1, keepdim=True)
        bad = actual > limit
        if not bool(bad.any()):
            return candidate
        delta = torch.where(bad, delta*.5, delta)
    # Tiny floating point boundary violations fall back to the feasible actor output.
    return torch.where(bad, offset, candidate)


def bounded_sector_noise(offset, noise, observations, roles, radius_min, radius_max,
                         clip_m, max_fraction=.2):
    """Backtrack exploration/smoothing noise until annulus and parent wedge hold.

    Starting from a feasible actor action makes fallback deterministic. The
    underlying bounded_noise also enforces the 20%-of-output displacement cap.
    """
    if not bool(sector_contains(offset, observations, roles).all()):
        raise ValueError("Base waypoint must already lie in its current AHC parent sector")
    delta = noise
    for _ in range(20):
        candidate = bounded_noise(offset, delta, radius_min, radius_max, clip_m, max_fraction)
        valid = sector_contains(candidate, observations, roles)
        if bool(valid.all()):
            return candidate
        delta = torch.where(valid[:, None], delta, delta * .5)
    return torch.where(valid[:, None], candidate, offset)
