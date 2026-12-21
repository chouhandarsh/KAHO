"""Single-clock discrete-event mission execution and safe recovery."""
import heapq
from itertools import count
from math import fsum, isclose

from base_station import BaseStation, preparation
from battery import EPS, Pack, cost, safe_after
from event_log import EventLog
from grids import Position
from routes import lawnmower, transit
from servicing import ServiceCenter
from uav import READY, State, Vehicle

TRAVEL_KINDS = {"outbound","return","transition","observation_transit"}
PRODUCTIVE_KINDS = {"scan","observation"}


class Mission:
    def __init__(self,config,world,planner=lawnmower):
        self.config,self.world = config,world
        self.log = EventLog()
        self.now = 0.
        self.events = []
        self.sequence = count()
        self.vehicles = {i:Vehicle(i,config.base_m,Pack(i,config.capacity_j),config.capacity_j)
                         for i in range(1,config.physical_fleet+1)}
        self.service = ServiceCenter(config)
        routes = planner(world,config)
        self.completed = {}
        self.positions = {}
        for grid in world.grids:
            tasks = [t for t in world.tasks.values() if t.grid==grid.id]
            route = routes[grid.id]
            expected = {t.id for t in tasks}
            observed = [op.task for op in route if op.task is not None]
            if len(observed)!=len(expected) or set(observed)!=expected:
                raise ValueError(f"Grid {grid.id} route omits or duplicates survey work")
            if any(a.end!=b.start for a,b in zip(route[:-1],route[1:])):
                raise ValueError("Disconnected coverage route")
            self.positions[grid.id] = Position(grid,route,fsum(t.weight_wu for t in tasks),
                                               len(tasks),requested_s=0. if tasks else None)
        self.base = BaseStation()
        self.completion_s = 0. if not world.tasks else None

    def record(self,event,uav=None,grid=None,**kw):
        self.log.add(self.now,event,uav,grid,**kw)

    def schedule(self,when,kind,key):
        assert when>=self.now
        # Any work finishing exactly at the deadline is scored first.
        heapq.heappush(self.events,(when,kind=="deadline",next(self.sequence),kind,key))

    def change(self,uav,new):
        old=uav.state
        uav.change(new)
        self.record("state",uav,previous=old.value)

    def start(self,uav,op):
        if uav.operation is not None or uav.point!=op.start or not safe_after(uav.pack.joules,op,self.config):
            raise ValueError(f"Conflicting or unsafe operation for UAV {uav.id}")
        uav.operation=op
        self.record("op_start",uav,kind=op.kind,end=list(op.end),duration_s=op.seconds,
                    power_w=self.config.power_w[op.power_mode],task=op.task)
        self.schedule(self.now+op.seconds,"operation_done",uav.id)

    def dispatch(self,uav,p,replacement):
        assert uav.state in READY and p.holder is None and not p.done
        uav.grid=p.grid.id
        uav.route_cursor=p.cursor
        uav.current_route=p.route
        uav.remaining_wu=p.remaining_wu
        uav.sortie += 1
        uav.initial_j=uav.pack.joules
        p.holder=uav.id
        requested=p.requested_s
        p.requested_s=None
        p.started=True
        p.block_reason=None
        self.change(uav,State.DEPLOYING)
        uav.preparation=preparation(p,self.config)
        self.record("replacement_dispatch" if replacement else "initial_grid_dispatch",uav,
                    cursor=p.cursor,remaining_wu=p.remaining_wu,request_s=requested,
                    replacement_travel_s=uav.preparation[0].seconds if replacement else None)
        self.next_preparation(uav)

    def next_preparation(self,uav):
        if uav.preparation:
            op,*rest=uav.preparation
            uav.preparation=tuple(rest)
            self.start(uav,op)
        else:
            self.change(uav,State.SURVEYING)
            self.record("survey_ready",uav,cursor=uav.route_cursor)
            self.advance(uav)

    def advance(self,uav):
        p=self.positions[uav.grid]
        assert p.holder==uav.id and p.cursor==uav.route_cursor
        if p.done:
            self.depart(uav,p,"completed")
            return
        op=p.route[p.cursor]
        if self.now+op.seconds>self.config.deadline_s+EPS:
            self.depart(uav,p,"deadline_window")
        elif not safe_after(uav.pack.joules,op,self.config):
            self.depart(uav,p,"battery")
        else:
            self.start(uav,op)

    def depart(self,uav,p,reason):
        assert p.holder==uav.id
        if reason=="battery":
            self.change(uav,State.HANDOFF_PENDING)
            self.record("battery_retirement",uav,cursor=p.cursor,remaining_wu=p.remaining_wu)
            p.requested_s=self.now
            p.shortage_reported=False
            if p.gap_since_s is None:
                p.gap_since_s=self.now
            self.record("replacement_request",uav,cursor=p.cursor,remaining_wu=p.remaining_wu)
        elif reason=="deadline_window":
            p.block_reason=reason
            self.record("survey_stopped",uav,reason=reason,cursor=p.cursor)
        p.holder=None
        self.change(uav,State.RETURNING)
        self.start(uav,transit(uav.point,self.config.base_m,self.config,"return"))

    def confirm(self,uav,p,task_id):
        if task_id in self.completed:
            raise ValueError(f"Completed work revisited: {task_id}")
        task=self.world.tasks[task_id]
        assert task.grid==p.grid.id
        self.completed[task_id]=(self.now,uav.id,uav.sortie)
        p.remaining_tasks -= 1
        p.remaining_wu=max(0.,p.remaining_wu-task.weight_wu) if p.remaining_tasks else 0.
        uav.remaining_wu=p.remaining_wu
        if task.kind=="coverage":
            uav.done_cells.add(task.cell)
        if p.gap_since_s is not None:
            self.record("service_gap",uav,started_s=p.gap_since_s,duration_s=self.now-p.gap_since_s,
                        censored=False)
            p.gap_since_s=None
        self.record("task_done",uav,task=task_id,task_kind=task.kind,weight_wu=task.weight_wu,
                    grid_remaining_wu=p.remaining_wu)
        if len(self.completed)==len(self.world.tasks):
            self.completion_s=self.now
            self.record("mission_work_complete")

    def finish_operation(self,uav):
        op=uav.operation
        assert op is not None
        used=cost(op,self.config)
        uav.pack.joules -= used
        uav.used_j += used
        uav.point=op.end
        uav.operation=None
        if op.kind in TRAVEL_KINDS:
            uav.travel_s += op.seconds
        if op.kind in PRODUCTIVE_KINDS:
            uav.survey_s += op.seconds
        assert uav.pack.joules>=self.config.safe_j-EPS
        self.record("op_end",uav,kind=op.kind,used_j=used,duration_s=op.seconds,task=op.task)
        if uav.state==State.DEPLOYING:
            self.next_preparation(uav)
        elif uav.state==State.SURVEYING:
            p=self.positions[uav.grid]
            assert p.route[p.cursor]==op
            p.cursor+=1
            if op.task:
                self.confirm(uav,p,op.task)
                # Last observation completes the assignment. Return directly
                # without following any now-unneeded trailing connector.
                if not p.remaining_tasks:
                    p.cursor=len(p.route)
            uav.route_cursor=p.cursor
            self.advance(uav)
        else:
            assert uav.state==State.RETURNING and uav.point==self.config.base_m
            self.record("land",uav)
            self.change(uav,State.BATTERY_SERVICE)
            uav.grid=uav.route_cursor=None
            uav.current_route=()
            uav.remaining_wu=0.
            self.service.enqueue(self,uav)

    def fire(self,kind,key):
        if kind=="operation_done":
            self.finish_operation(self.vehicles[key])
        elif kind=="swap_done":
            self.service.finish_swap(self,self.vehicles[key])
        elif kind=="charge_done":
            self.service.finish_charge(self,key)
        elif kind=="ready":
            uav=self.vehicles[key]
            uav.available_s=self.now
            self.change(uav,State.READY_FOR_REDEPLOYMENT)
            self.record("ready",uav)
        elif kind=="deadline":
            self.record("mission_deadline",unfinished=len(self.world.tasks)-len(self.completed),
                        ready=sum(u.state in READY for u in self.vehicles.values()),
                        servicing=sum(u.state==State.BATTERY_SERVICE for u in self.vehicles.values()))
            for p in self.positions.values():
                if p.gap_since_s is not None:
                    self.record("service_gap",grid=p.grid.id,started_s=p.gap_since_s,
                                duration_s=self.now-p.gap_since_s,censored=True)
                    p.gap_since_s=None
        else:
            raise ValueError(f"Unknown event {kind}")

    def run(self):
        for uav in self.vehicles.values():
            self.record("state",uav,previous=None)
        self.record("resources",charged_spares=len(self.service.full),
                    swap_bays=self.config.service.swap_bays,chargers=self.config.service.chargers)
        self.schedule(self.config.deadline_s,"deadline",None)
        self.base.dispatch_waiting(self)
        while self.events:
            self.now=self.events[0][0]
            while self.events and self.events[0][0]==self.now:
                _,_,_,kind,key=heapq.heappop(self.events)
                self.fire(kind,key)
            # Dispatch only after every event at this time has released its
            # resources. Stable grid and vehicle IDs resolve FIFO ties.
            self.service.pump(self)
            self.base.dispatch_waiting(self)
        assert all(u.operation is None and u.point==self.config.base_m for u in self.vehicles.values())
        if self.service.queue or self.service.spent:
            self.record("service_blocked",queued_uavs=len(self.service.queue),
                        queued_packs=len(self.service.spent))
        self.validate()
        return self

    def validate(self):
        c=self.config
        all_packs=(*[u.pack for u in self.vehicles.values()],*self.service.all_uninstalled())
        count=c.physical_fleet+c.service.spare_packs
        assert len({p.id for p in all_packs})==len(all_packs)==count
        energy_used=fsum(u.used_j for u in self.vehicles.values())
        incoming=fsum(e["added_j"] for e in self.log.rows if e["event"]=="charge_done")
        assert isclose(fsum(p.joules for p in all_packs),count*c.capacity_j-energy_used+incoming,
                       rel_tol=1e-11,abs_tol=1e-7)
        assert all(p.holder is None for p in self.positions.values())
        for p in self.positions.values():
            remaining=[t for t in self.world.tasks.values() if t.grid==p.grid.id and t.id not in self.completed]
            assert len(remaining)==p.remaining_tasks
            assert isclose(fsum(t.weight_wu for t in remaining),p.remaining_wu,rel_tol=1e-11,abs_tol=1e-7)
        assert all(t<=c.deadline_s+EPS for t,_,_ in self.completed.values())
