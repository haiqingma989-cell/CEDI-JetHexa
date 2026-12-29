import numpy as np

def clearance_cost(info, weights):
    margin = info.get('brake_support_cycle_margin_m')
    near, far = (weights['near_margin_m'], weights['far_margin_m'])
    if not 0 <= near < far:
        raise ValueError('Invalid bridge clearance thresholds')
    if margin is None or not np.isfinite(margin):
        return (float(weights['stop_near']), 'unknown')
    fraction = np.clip((margin - near) / (far - near), 0.0, 1.0)
    cost = weights['stop_near'] + fraction * (weights['stop_far'] - weights['stop_near'])
    region = 'near' if margin <= near else 'far' if margin >= far else 'intermediate'
    return (float(cost), region)

def reward_for_episode(info, trace, decisions, weights):
    trace = np.asarray(trace, dtype=float)
    if trace.ndim != 2 or trace.shape[1] < 8 or (not len(trace)) or (not np.isfinite(trace[:, :8]).all()):
        raise ValueError('Expected finite physical bridge history')
    t = np.r_[0.0, trace[:, 0]]
    dt = np.diff(t)
    if (dt <= 0).any() or abs(t[-1] - info['end_s']) > 1e-07:
        raise ValueError('Non-increasing or incomplete physics timeline')
    if np.isscalar(decisions):
        when = np.asarray(info['decision_times_s'], dtype=float)
        if int(decisions) != len(when):
            raise ValueError('Missing free decision timestamps')
    else:
        when = np.asarray(decisions, dtype=float)
    if when.ndim != 1 or not np.isfinite(when).all() or np.any(np.diff(when) <= 0) or np.any(when < 0) or np.any(when >= t[-1]):
        raise ValueError('Invalid decision timestamps')
    goal = np.array([info['goal_m'], 0.0])
    length = np.linalg.norm(goal)
    if length <= 0:
        raise ValueError('A and B must be distinct')
    dist = np.r_[length, np.linalg.norm(trace[:, 1:3] - goal, axis=1)]
    walk_end = info['brake_s'] if info['brake_s'] is not None else info['end_s']
    gain = np.where(t[1:] <= walk_end + 1e-08, -np.diff(dist) / length, 0.0)
    lateral = np.r_[0.0, np.abs(trace[:-1, 2]) * 100] * dt
    excess_heading = np.r_[0.0, np.maximum(np.abs(trace[:-1, 3]) - weights['heading_deadband_deg'], 0.0)] * dt
    progress_points = weights['progress_points']
    tick_rewards = progress_points * gain - weights['lateral_points_per_cm_s'] * lateral - weights['heading_points_per_deg_s'] * excess_heading - weights['time_points_per_s'] * dt
    tau, onset, status = (info['tau_s'], info['injected_s'], info['status'])
    valid = bool(tau is not None and onset is not None and (tau >= onset - 1e-08) and (info['route'] == info['true_leg']))
    if status not in ('stopped', 'arrived', 'timeout', 'fall', 'missed_step', 'failed_brake'):
        raise ValueError(f'Unknown outcome {status}')
    stop_cost, region = (0.0, None)
    if status == 'stopped':
        stop_cost, region = clearance_cost(info, weights)
    if status in ('fall', 'missed_step', 'failed_brake') or np.any(trace[:, 7]):
        event, category = (-progress_points - weights['unsafe_cost'], 'unsafe')
    elif tau is not None and (not valid):
        event, category = (-progress_points - weights['invalid_cost'], 'invalid_route_or_early')
    elif status == 'arrived' and valid:
        event = weights['arrival_bonus'] - weights['arrival_heading_cost'] * info['terminal_heading_deg']
        category = 'correct_arrival'
    elif status == 'stopped' and info['brake_reason'] == 'stall':
        event, category = (-weights['invalid_cost'], 'stalled')
        stop_cost = 0.0
    elif status == 'stopped':
        event = 0.0
        category = 'correct_partial' if valid else 'safe_stop_without_engagement'
    elif status == 'timeout' and valid:
        event, category = (-weights['invalid_cost'], 'timeout')
    else:
        event, category = (-progress_points - weights['invalid_cost'], 'uncompleted')
    terminal = event - stop_cost
    settlement = terminal - weights['timing_points_per_s'] * info['timing_cost']
    owners = np.searchsorted(when, t[:-1] + 1e-09, side='right')
    bins = np.bincount(owners, weights=tick_rewards, minlength=len(when) + 1)
    bins[-1] += settlement
    total = float(tick_rewards.sum() + settlement)
    if not np.isfinite(bins).all() or not np.isclose(bins.sum(), total, atol=1e-08, rtol=0):
        raise ValueError('Reward allocation differs from episode objective')
    return (bins[1:], dict(eligible=valid, reward_category=category, terminal=float(terminal), time_cost=weights['time_points_per_s'] * t[-1], return_score=total, pre_action_score=float(bins[0]), net_progress_fraction=float(gain.sum()), walking_progress_points=float(progress_points * gain.sum()), full_lateral_cm_s=float(lateral.sum()), full_heading_deg_s=float(excess_heading.sum()), stop_cost=stop_cost, edge_region=region, brake_support_cycle_margin_m=info.get('brake_support_cycle_margin_m')))
