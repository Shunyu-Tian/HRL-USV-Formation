"""Traffic routing from the archived Formation Generalization 6–8 evaluation."""

import math


class RouteFollower:
    def __init__(self, route):
        self.route = route
        self.reverse = route.get("initial_reverse", False)

    def reference(self, dynamics):
        route = self.route
        x, y = float(dynamics[6]), float(dynamics[7])
        current_yaw = math.radians(float(dynamics[17]))
        if route["kind"] == "circle":
            dx, dy = x - route["center_xy"][0], y - route["center_xy"][1]
            radius = max(math.hypot(dx, dy), 0.1)
            rx, ry = dx / radius, dy / radius
            radial = -0.9 * (radius - route["radius_m"])
            direction = route["direction"]
            speed = route["speed_mps"]
            yaw = math.atan2(direction * rx + radial * ry, -direction * ry + radial * rx)
            yaw += direction * speed / route["radius_m"] / 1.5
        else:
            start, end = route["endpoints_xy"]
            dx, dy = end[0] - start[0], end[1] - start[1]
            length = math.hypot(dx, dy)
            ux, uy = dx / length, dy / length
            along = max(0.0, min(length, (x - start[0]) * ux + (y - start[1]) * uy))
            target = start if self.reverse else end
            remaining = math.hypot(x - target[0], y - target[1])
            if remaining < 0.35:
                self.reverse = not self.reverse
                target = start if self.reverse else end
                remaining = math.hypot(x - target[0], y - target[1])
            ahead = max(
                0.0, min(length, along + (-1 if self.reverse else 1) * route["lookahead_m"])
            )
            yaw = math.atan2(start[1] + ahead * uy - y, start[0] + ahead * ux - x)
            error = (yaw - current_yaw + math.pi) % (2 * math.pi) - math.pi
            speed = route["speed_mps"] * min(1.0, remaining / 1.2) * max(0.0, math.cos(error)) ** 2
        return math.degrees(yaw), speed
