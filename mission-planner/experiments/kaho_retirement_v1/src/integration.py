"""Phase 0 plug-in for guarded retirement and stationary checkpoint preservation."""
from dataclasses import replace
from math import floor

from versioned import PAYLOADS

from battery import EPS,cost,return_cost,safe_after
from mission import Mission
from routes import hold,transit
from uav import State

from preservation import budget, retirement_j, retirement_pct


class RetirementMission(Mission):
    """Use the original clock, FIFO, route cursor, fleet, servicing and pack ledger."""
    def __init__(self,config,world,policy,link,seed):
        if policy.payload:
            config=replace(config,power_w={**config.power_w,"communication":link.inclusive_upload_w})
        super().__init__(config,world)
        self.policy=policy
        self.link=link
        self.seed=seed
        self.transfer=budget(PAYLOADS[policy.payload],link,config.power_w["hover"]) if policy.payload else None
        self.versions={}
        self.admission={}
        self.bs_cache=set()
        self.preservation={}

    def source_version(self,uav):
        return self.versions.get((uav.id,uav.sortie),0)

    def key(self,uav,version):
        return uav.id,uav.sortie,version

    def cached(self,uav,version,predicted=False):
        return (self.key(uav,version) in self.bs_cache or
                (predicted and self.link.cached_every_tasks>0 and version%self.link.cached_every_tasks==0))

    def confirm(self,uav,p,task_id):
        super().confirm(uav,p,task_id)
        v = self.source_version(uav)+1
        self.versions[uav.id,uav.sortie]=v
        frequency=self.link.cached_every_tasks
        if self.transfer and frequency and v%frequency==0:
            self.bs_cache.add(self.key(uav,v))

    def check_first_checkpoint(self,uav,p):
        if not self.link.availability:
            return "link_unavailable"
        energy=uav.pack.joules
        end=self.now
        for op in p.route[p.cursor:]:
            energy-=cost(op,self.config)
            end+=op.seconds
            if end>self.config.deadline_s+EPS or energy<self.config.safe_j+return_cost(op.end,self.config)-EPS:
                return "no_reachable_first_checkpoint"
            if op.task:
                required=self.transfer.total_j if not self.cached(uav,1,predicted=True) else 0.
                if energy<retirement_j(return_cost(op.end,self.config),required,self.config.safe_j)-EPS:
                    return "first_checkpoint_unaffordable"
                return None
        return "no_remaining_checkpoint"

    def preservation_j(self,uav,version,predicted=False):
        if (not self.transfer or self.admission.get((uav.id,uav.sortie)) or not version
                or self.cached(uav,version,predicted=predicted)):
            return 0.
        return self.transfer.total_j

    def advance(self,uav):
        p=self.positions[uav.grid]
        assert p.holder==uav.id and p.cursor==uav.route_cursor
        if p.done:
            self.depart(uav,p,"completed")
            return
        op=p.route[p.cursor]
        if self.now+op.seconds>self.config.deadline_s+EPS:
            self.depart(uav,p,"deadline_window")
            return
        k=uav.id,uav.sortie
        if self.transfer and k not in self.admission:
            self.admission[k]=self.check_first_checkpoint(uav,p)
            self.record("preservation_admission",uav,enabled=self.admission[k] is None,reason=self.admission[k])
        c=self.config
        j=uav.pack.joules
        v=self.source_version(uav)
        now_required = retirement_j(return_cost(uav.point,c),self.preservation_j(uav,v),c.safe_j)
        # Terminal observations finish the grid. Policy does not preserve a
        # checkpoint for a normal completed assignment.
        final_task = op.task is not None and p.remaining_tasks==1
        projected_version = v+int(op.task is not None)
        preserved = 0. if final_task else self.preservation_j(uav,projected_version,predicted=True)
        next_required = retirement_j(return_cost(op.end,c),preserved,c.safe_j)
        physical = not safe_after(j,op,c)
        projected = j-cost(op,c)<next_required-EPS
        current = j<=now_required+EPS
        mandatory = physical or projected or current
        fixed = self.policy.fixed_fraction
        fixed_triggered = fixed is not None and j<=fixed*c.capacity_j+EPS
        if fixed_triggered or mandatory:
            self.record("retirement_decision",uav,checkpoint_version=v,
                        stop_trigger="fixed" if fixed_triggered else "mandatory",
                        safety_intervention=fixed is not None and mandatory and not fixed_triggered,
                        mandatory_guard=mandatory,guard_without_preservation=physical,
                        now_required_j=now_required,next_required_j=next_required,
                        predicted_endpoint=list(op.end),next_operation_j=cost(op,c),
                        threshold_pct=retirement_pct(now_required,c.capacity_j),fixed_pct=None if fixed is None else 100*fixed)
            self.depart(uav,p,"battery")
        else:
            self.start(uav,op)

    def depart(self,uav,p,reason):
        if not self.transfer or reason!="battery":
            super().depart(uav,p,reason)
            return
        assert p.holder==uav.id
        self.change(uav,State.HANDOFF_PENDING)
        self.record("battery_retirement",uav,cursor=p.cursor,remaining_wu=p.remaining_wu)
        p.requested_s=self.now
        p.shortage_reported=False
        if p.gap_since_s is None:
            p.gap_since_s=self.now
        self.record("replacement_request",uav,cursor=p.cursor,remaining_wu=p.remaining_wu)
        p.holder=None
        version=self.source_version(uav)
        key=self.key(uav,version)
        if version and self.cached(uav,version):
            self.record("preservation_cached",uav,checkpoint=list(key))
            self.return_now(uav)
            return
        status=self.admission.get((uav.id,uav.sortie))
        if not version or status:
            self.record("preservation_skipped",uav,reason=status or "no_updated_checkpoint",checkpoint=list(key))
            self.return_now(uav)
            return
        if uav.pack.joules < retirement_j(return_cost(uav.point,self.config),self.transfer.total_j,self.config.safe_j)-EPS:
            self.record("preservation_skipped",uav,reason="insufficient_energy_at_retirement",checkpoint=list(key))
            self.return_now(uav)
            return
        failed=self.link.dropped(self.seed,uav.id,uav.sortie) if self.link.drop_probability else False
        b=self.transfer
        point=uav.point
        wire=b.wire_s*(self.link.failed_fraction if failed else 1.)
        legs=[hold("serialize",point,b.serialize_s,"hover")] if b.serialize_s else []
        if b.latency_s:
            legs.append(hold("upload_setup",point,b.latency_s,"communication"))
        legs.append(hold("upload",point,wire,"communication"))
        self.preservation[uav.id] = (iter(legs),key,failed)
        self.record("preservation_begin",uav,checkpoint=list(key),size_bytes=b.bytes,planned_j=b.total_j)
        self.continue_preservation(uav)

    def continue_preservation(self,uav):
        pending,key,failed=self.preservation[uav.id]
        op=next(pending,None)
        if op is not None:
            if op.kind=="upload":
                self.record("upload_attempt",uav,checkpoint=list(key),size_bytes=self.transfer.bytes)
            self.start(uav,op)
            return
        if failed:
            self.record("upload_failed",uav,checkpoint=list(key),reason="link_drop",
                        partial_bytes=floor(self.transfer.bytes*self.link.failed_fraction))
        else:
            self.bs_cache.add(key)
            self.record("upload_succeeded",uav,checkpoint=list(key),received_bytes=self.transfer.bytes)
        del self.preservation[uav.id]
        self.return_now(uav)

    def return_now(self,uav):
        self.change(uav,State.RETURNING)
        self.start(uav,transit(uav.point,self.config.base_m,self.config,"return"))

    def finish_operation(self,uav):
        if uav.state != State.HANDOFF_PENDING:
            return super().finish_operation(uav)
        op=uav.operation
        assert op is not None and safe_after(uav.pack.joules,op,self.config)
        used=cost(op,self.config)
        uav.pack.joules-=used
        uav.used_j+=used
        uav.point=op.end
        uav.operation=None
        self.record("op_end",uav,kind=op.kind,used_j=used,duration_s=op.seconds,task=None)
        self.continue_preservation(uav)


def execute(config,world,policy,link,seed):
    if policy.name=="Dynamic-NoKT":
        return Mission(config,world).run()
    return RetirementMission(config,world,policy,link,seed).run()
