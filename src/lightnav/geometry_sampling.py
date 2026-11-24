"""Optional R2R goal-location STOP cap applied to optimizer samples."""

from fractions import Fraction
from itertools import cycle
from random import Random

R2R_GOAL_POLICY = "r2r_goal_location_v2"


def stop_capped_indices(records, steps, cap, seed):
    """Preserve all index rows and cap the STOP fraction of every training prefix."""
    cap = Fraction(str(cap))
    if not 0 <= cap < 1:
        raise ValueError("STOP cap must be in [0, 1)")
    motion, stops = [], []
    for i, row in enumerate(records):
        if row.get("sample_policy") != R2R_GOAL_POLICY:
            raise ValueError("STOP cap applies to the R2R goal_location index only")
        (stops if row["is_expert_stop"] else motion).append(i)
    if not motion:
        raise ValueError("STOP cap requires at least one motion sample")
    Random(seed).shuffle(stops)
    rate = min(cap, Fraction(len(stops), len(motion) + len(stops)))
    # Use integer arithmetic to avoid rounding at the quota boundary.
    top, bottom = rate.numerator, rate.denominator
    motion_order, stop_order = cycle(motion), cycle(stops)
    for step in range(1, steps + 1):
        choose_stop = step * top // bottom > (step - 1) * top // bottom
        yield next(stop_order if choose_stop else motion_order), choose_stop
