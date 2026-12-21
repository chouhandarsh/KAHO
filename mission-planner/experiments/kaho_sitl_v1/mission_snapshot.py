"""Static workload accounting and allocation checks for the marked KAHO manuscript."""
import argparse
from collections import defaultdict
from itertools import product
import math
from pathlib import Path

from common import DEFAULT_RUN, HERE, read_json, save_csv, save_json


class Infeasible(ValueError):
    """A joint action violates a resource or distinct-route constraint."""


def grid_cell_work(area_m2, speed_m_s, strip_m, task_density_m2=0., follow_up_wu=0., turns_wu=0.):
    if area_m2 < 0 or speed_m_s <= 0 or strip_m <= 0 or min(task_density_m2,follow_up_wu,turns_wu) < 0:
        raise ValueError("Invalid G2 inputs")
    return area_m2/(speed_m_s*strip_m)+follow_up_wu*area_m2*task_density_m2+turns_wu


def launch_capacity(energy_j, outbound_j, return_j, upload_j, safe_j, survey_w,
                    deadline_s, ready_s, rate_wu_s, return_s=0.):
    if min(energy_j,outbound_j,return_j,upload_j,safe_j,deadline_s,ready_s,rate_wu_s,return_s)<0 or survey_w<=0:
        raise ValueError("Invalid launch budget")
    by_energy=max(0.,energy_j-outbound_j-return_j-upload_j-safe_j)/survey_w
    return rate_wu_s * min(by_energy,max(0.,deadline_s-ready_s-return_s))


def active_count(work_wu, capacity_wu):
    if min(work_wu,capacity_wu)<0:
        raise ValueError("Invalid workload or capacity")
    return 0 if work_wu == 0 else math.ceil(work_wu/capacity_wu) if capacity_wu else None


def retirement(energy_j, return_j, safe_j, uplink_bytes, uplink_bps, upload_w,
               serialize_j, cached, interval_s, survey_w, next_return_extra_j=0.):
    if not isinstance(cached,bool) or min(energy_j,return_j,safe_j,uplink_bytes,uplink_bps,upload_w,serialize_j,
                                         interval_s,survey_w,next_return_extra_j)<0:
        raise ValueError("Invalid retirement budget")
    staged_upload = not cached and uplink_bytes > 0 and uplink_bps > 0
    upload_s=8*uplink_bytes/uplink_bps if staged_upload else 0.
    upload_j=serialize_j+upload_w*upload_s if staged_upload else 0.
    threshold=return_j+safe_j+upload_j
    guard=interval_s*survey_w+next_return_extra_j
    return dict(upload_s=upload_s,upload_j=upload_j,threshold_j=threshold,guard_j=guard,
                retire=energy_j<=threshold+guard,
                upload_budget_available=staged_upload and energy_j>=threshold,
                uplink_available=cached or not uplink_bytes or uplink_bps>0)


def reserve_counts(active, total):
    if active < 0 or total < 0:
        raise ValueError("Invalid fleet size")
    ratios=(0.,.25,1/3,.5,1.)
    rows=[dict(comparison="fixed_active",active=active,reserve=math.ceil(active*r),ratio=r,
               total=active+math.ceil(active*r)) for r in ratios]
    rows.extend(dict(comparison="fixed_total",active=total-k,reserve=k,
                     ratio=k/(total-k),total=total) for k in range(total))
    return rows


def poisson_reserve(arrivals_per_unit, occupancy_units, exceedance, readiness_fraction, floor=0):
    from scipy.stats import poisson

    if (min(arrivals_per_unit,occupancy_units,floor)<0
            or not 0<exceedance<1 or not 0<readiness_fraction<=1):
        raise ValueError("Invalid conditional reserve model")
    mean=arrivals_per_unit*occupancy_units
    occupied=int(poisson.ppf(1-exceedance,mean))
    return dict(conditional_mean_occupied=mean,conditional_quantile=occupied,
                physical_reserves=max(floor,math.ceil(occupied/readiness_fraction)))


def readiness(request_s,departure_s,return_s,upload_s,select_s,load_s,travel_s,own_setup_s):
    return dict(waiting_s=departure_s+return_s+upload_s+load_s+travel_s,
                cached_s=request_s+select_s+load_s+travel_s,
                own_s=request_s+own_setup_s+travel_s)


def finish_service(start, duration, pauses):
    now=start
    for lo,hi in pauses:
        if hi<=now:
            continue
        if now<lo:
            until_pause=lo-now
            if duration<=until_pause:
                return now+duration
            duration-=until_pause
        now=max(now,hi)
    return now+duration


class Snapshot:
    def __init__(self, config):
        self.config=config
        self.cells=config["cells"]
        self.horizon=config["horizon_s"]
        self.work_ref=config["reference_work_wu"]
        self.weights=config["weights"]
        if (min(self.horizon,self.work_ref)<=0 or min(self.weights)<0
                or not math.isclose(sum(self.weights),1.) or len(self.weights)!=3):
            raise ValueError("Invalid Eq. 67 normalization")
        self.baseline, _, _ = self.schedule({})

    def schedule(self, profile):
        cfg=self.config
        links=[]
        pauses=defaultdict(list)
        ready={}
        free=0.
        scheduled = [(worker,action) for worker,action in profile.items() if action is not None]
        for worker,action in sorted(scheduled,key=lambda p:(p[1].get("link_release_s",0),p[0])):
            ready[worker]=action["ready_s"]
            if not action.get("bytes"):
                continue
            if cfg["link_bps"]<=0 or not action.get("checkpoint_verified",False):
                raise Infeasible("link unavailable or payload fails verification")
            if action["K_mode"]<cfg["threshold"]:
                raise Infeasible("absolute checkpoint threshold")
            start=max(free,action.get("link_release_s",0)+action.get("serialize_s",0))
            free=start+8*action["bytes"]*action.get("attempts",1)/cfg["link_bps"]
            ready[worker]=max(ready[worker],free+action.get("load_and_latency_s",0))
            links.append(dict(receiver=worker,donor=action.get("pause_incumbent"),start_s=start,end_s=free,
                              bits=action["bytes"]*8*action.get("attempts",1)))
            if action.get("pause_incumbent"):
                pauses[action["pause_incumbent"]].append((start,free))
        routes = [(name,item,False) for name,item in cfg["incumbents"].items()]
        routes.extend((name,item,True) for name,item in scheduled)
        occupied=set()
        finished={}
        energy={}
        team=defaultdict(int)
        for worker,action,helper in routes:
            now=ready.get(worker,action["ready_s"])
            limit=action.get("energy_available_j",math.inf)
            charge=action.get("travel_j",0)+action.get("return_j",0)+action.get("safe_j",0)
            charge+=action.get("fixed_communication_j",0)
            if charge>limit:
                raise Infeasible("cannot reach and preserve return reserve")
            cells=action["cells"]
            if len(set(cells))!=len(cells) or occupied.intersection(cells):
                raise Infeasible("cell committed to more than one route")
            occupied.update(cells)
            keys={self.cells[cell]["grid"] for cell in cells}
            if len(keys)!=1:
                raise Infeasible("one route must serve exactly one grid")
            grid=next(iter(keys))
            team[grid]+=1
            if team[grid]>cfg["route_limit"].get(grid,math.inf):
                raise Infeasible("grid route limit")
            wc=0.
            for cell in cells:
                duration=self.cells[cell]["work_wu"]/action["rate_wu_s"]
                end=finish_service(now,duration,pauses[worker])
                cost=(end-now)*action.get("survey_w",0)
                if end>min(self.horizon,cfg["deadlines_s"].get(grid,self.horizon)) or charge+cost>limit:
                    break
                charge+=cost
                wc+=self.cells[cell]["work_wu"]
                finished[cell]=dict(worker=worker,finish_s=end,helper=helper,
                                    delta_k=action.get("K_mode",0)-action.get("K_own",0))
                now=end
            if helper and wc==0:
                raise Infeasible("helper cannot finish a cell within its budget")
            energy[worker]=charge
        return finished,links,energy

    def evaluate(self,profile, knowledge=True):
        assisted,link,energy=self.schedule(profile)
        def completion(schedule):
            return sum(self.cells[k]["work_wu"] for k in schedule)
        def progress(schedule):
            return sum(self.cells[k]["work_wu"]*(self.horizon-v["finish_s"]) for k,v in schedule.items())
        delta_q=completion(assisted)-completion(self.baseline)
        delta_a=progress(assisted)-progress(self.baseline)
        delta_k=sum(self.cells[k]["work_wu"]*v["delta_k"] for k,v in assisted.items() if v["helper"])
        alpha,beta,gamma=self.weights
        value=(alpha*delta_q+beta*delta_a/self.horizon+(gamma*delta_k if knowledge else 0))/self.work_ref
        return dict(potential=value,delta_work_wu=delta_q,delta_progress_wu_s=delta_a,
                    workload_weighted_delta_k=delta_k,finished=assisted,link=link,
                    estimated_committed_energy_j=energy,remaining_cells=sorted(set(self.cells)-set(assisted)))


def solve(snapshot, options, fixed=None, knowledge=True, tolerance=1e-12):
    fixed=dict(fixed or {})
    start={**fixed,**dict.fromkeys(options)}
    state=start.copy()
    initial=snapshot.evaluate(state,knowledge)
    best=initial
    accepted=[]
    while True:
        changed=False
        for worker,actions in options.items():
            winner=state[worker]
            before=best["potential"]
            for action in [None,*actions]:
                candidate={**state,worker:action}
                try:
                    score=snapshot.evaluate(candidate,knowledge)
                except Infeasible:
                    continue
                if score["potential"]>best["potential"]+tolerance:
                    winner,best=action,score
            if winner!=state[worker]:
                state[worker]=winner
                accepted.append(dict(worker=worker,action=winner["id"] if winner else "withdraw",
                                     potential_before=before,potential_after=best["potential"]))
                changed=True
        if not changed:
            break
    enumerated=[]
    optimum=initial["potential"]
    for choices in product(*([None,*actions] for actions in options.values())):
        profile={**fixed,**dict(zip(options,choices))}
        action_ids={k:v["id"] if v else "withdraw" for k,v in profile.items()}
        try:
            score=snapshot.evaluate(profile,knowledge)
            optimum=max(optimum,score["potential"])
            enumerated.append(dict(actions=action_ids,potential=score["potential"],feasible=True))
        except Infeasible as exc:
            enumerated.append(dict(actions=action_ids,feasible=False,reason=str(exc)))
    for worker,actions in options.items():
        for action in [None,*actions]:
            try:
                score=snapshot.evaluate({**state,worker:action},knowledge)
            except Infeasible:
                continue
            if score["potential"]>best["potential"]+tolerance:
                raise AssertionError("Terminating allocation was not locally stable")
    return state,dict(**best,enumerated_profiles=enumerated,accepted=accepted,locally_stable=True,
                      stopping_reason="no feasible strict unilateral improvement",
                      optimum=optimum,global_gap=optimum-best["potential"],
                      choices={k:v["id"] if v else "withdraw" for k,v in state.items()})


def field_first(snapshot):
    cfg=snapshot.config
    _,field=solve(snapshot,cfg["field"])
    residual=defaultdict(float)
    for cell in field["remaining_cells"]:
        info=snapshot.cells[cell]
        residual[info["grid"]]+=info["work_wu"]
    demand={grid:value for grid,value in residual.items() if grid in cfg["requests"]
            and cfg["deadlines_s"].get(grid,snapshot.horizon)>0}
    reserves={worker:[a for a in actions if snapshot.cells[a["cells"][0]]["grid"] in demand]
              for worker,actions in cfg["reserve"].items()}
    eligible={k:v for k,v in reserves.items() if v}
    if set(eligible)&set(cfg["field"]):
        raise ValueError("A reserve may not be simultaneously assigned as a field helper")
    final=field
    if eligible:
        # The field trial is tentative. Recompute all field and reserve actions jointly.
        _,final=solve(snapshot,{**cfg["field"],**eligible})
    return dict(field_trial=field,reserve_options={k:[a["id"] for a in v] for k,v in reserves.items()},
                field_trial_committed=False,residual_demand_wu=demand,joint_resolve=bool(eligible),
                final=final,retained_unfinished=final["remaining_cells"])


def main(run, fixtures):
    out=run/"snapshot_checks"
    out.mkdir(parents=True,exist_ok=True)
    cases=read_json(fixtures)
    reports,rows={},[]
    for name,cfg in cases.items():
        snap=Snapshot(cfg)
        result=field_first(snap)
        _,control=solve(snap,cfg["field"],knowledge=False)
        _,own=solve(snap,{p:[a for a in actions if not a.get("bytes")] for p,actions in cfg["field"].items()},
                    knowledge=False)
        reports[name]={"full_snapshot":result,"knowledge_removed_field":control,"own_only_field":own}
        rows.append(dict(scenario=name,field_potential=result["field_trial"]["potential"],
                         field_global_gap=result["field_trial"]["global_gap"],
                         reserve_potential=result["final"]["potential"],reserve_global_gap=result["final"]["global_gap"],
                         fixture_unfinished_cells=len(result["retained_unfinished"])))
    save_json(out/"enumeration.json",reports)
    save_csv(out/"checks.csv",rows)
    save_csv(out/"fleet_options.csv",reserve_counts(3,4))
    save_json(out/"accounting_examples.json",dict(
        classification="declared static input examples; no flown mission",
        reserve_quantile=poisson_reserve(.5,2,.1,.8),
        readiness=readiness(0,3,2,1,.5,1,1,.2),
        energy_uncached=retirement(120,80,20,1000,8000,10,1,cached=False,interval_s=1,survey_w=15),
        energy_cached=retirement(120,80,20,1000,8000,10,1,cached=True,interval_s=1,survey_w=15)))
    print(f"Enumerated {len(rows)} static snapshot checks",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    parser.add_argument("--fixtures",type=Path,default=HERE/"snapshot_fixtures.json")
    args=parser.parse_args()
    main(args.run.resolve(),args.fixtures.resolve())
