"""Fixed FIFO dispatcher, with no workload-based allocation or model transfer."""
from battery import EPS, cost, safe_after
from routes import hold, transit
from uav import READY


def preparation(position, c):
    point = position.route[position.cursor].start
    result = [transit(c.base_m,point,c,"outbound")]
    if c.airborne_wait_s:
        result.append(hold("entry_wait",point,c.airborne_wait_s,"waiting"))
    if c.status_report_s:
        result.append(hold("status",point,c.status_report_s,"communication"))
    return tuple(result)


def screen(position, energy, now, config):
    """Require a fresh sortie to safely finish its first pending operation."""
    ops = (*preparation(position,config),position.route[position.cursor])
    if now+sum(op.seconds for op in ops)>config.deadline_s+EPS:
        return "deadline_window"
    for operation in ops:
        if not safe_after(energy,operation,config):
            return "energy_range"
        energy -= cost(operation,config)
    return None


class BaseStation:
    def dispatch_waiting(self, mission):
        if mission.now >= mission.config.deadline_s:
            return
        pending = sorted((p for p in mission.positions.values() if p.requested_s is not None
                          and p.holder is None and not p.done),
                         key=lambda p:(p.requested_s,p.grid.id))
        for p in pending:
            if sum(q.holder is not None for q in mission.positions.values())>=mission.config.initial_active:
                break
            # No fresh physical UAV can serve this next waypoint in time/energy.
            # Do not launch an empty sortie or count this as a reserve shortage.
            reason = screen(p,mission.config.capacity_j,mission.now,mission.config)
            if reason:
                if p.block_reason != reason:
                    mission.record("dispatch_blocked",grid=p.grid.id,reason=reason,cursor=p.cursor)
                    p.block_reason = reason
                continue
            available = sorted((u for u in mission.vehicles.values() if u.state in READY),
                               key=lambda u:(u.available_s,u.id))
            if available:
                mission.dispatch(available[0],p,replacement=p.started)
            elif p.started and not p.shortage_reported:
                mission.record("reserve_shortage",grid=p.grid.id,cursor=p.cursor)
                p.shortage_reported = True
