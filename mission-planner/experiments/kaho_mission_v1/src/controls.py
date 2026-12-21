"""Small deterministic cases with explicit expected behaviours."""
from config import configuration, override
from geography import make_world
from metrics import measure
from mission import Mission


def cases(base):
    fixture=override(base,dict(
        area_m=[100,300],base_m=[50,0],grid_shape=[1,1],camera_footprint_m=[100,100],
        cross_overlap=0.,along_overlap=0.,survey_speed_mps=5,travel_speed_mps=10,
        turn_90_s=0.,status_report_s=0.,airborne_wait_s=0.,deadline_s=180,
        endurance_s=80.,initial_active=1,physical_fleet=1,
        power_w={key:100. for key in base["power_w"]},
        buildings={"layout":"uniform","density_per_km2":0},
        service={"mode":"charge","chargers":1,"spare_packs":0,"charge_s":30.,"turnaround_s":0.}))
    changes={
        "A":{"area_m":[100,200]},
        "B":{"physical_fleet":2},
        "C":{"deadline_s":100,"service":{"charge_s":600}},
        "D":{},
        "E":{"area_m":[200,300],"base_m":[100,0],"grid_shape":[2,1],"initial_active":2,
             "physical_fleet":3,"deadline_s":210},
        "F":{"endurance_s":5},
        "G":{"area_m":[100,100],"deadline_s":6},
    }
    return {name:configuration(override(fixture,settings)) for name,settings in changes.items()}


def check_control(name, mission, result):
    records=mission.log.rows
    done=[r for r in records if r["event"]=="task_done"]
    retired=[r for r in records if r["event"]=="battery_retirement"]
    dispatch=[r for r in records if r["event"]=="replacement_dispatch"]
    if name=="A":
        assert [r["time_s"] for r in done]==[5.,25.]
        assert result["completion_s"]==25. and result["all_recovered_s"]==40.
        assert result["energy_j"]==4000. and result["replacement_events"]==0
    elif name=="B":
        assert [(r["uav"],r["time_s"]) for r in done]==[(1,5.),(1,25.),(2,60.)]
        assert [r["time_s"] for r in retired]==[25.]
        assert result["completion_s"]==60. and result["all_recovered_s"]==85.
        assert result["energy_j"]==10000. and result["service_interruption_grid_s"]==35.
        assert result["replacement_events"]==1 and result["reserve_shortages"]==0
    elif name=="C":
        assert result["covered_cells"]==2 and result["completion_s"] is None
        assert result["replacement_events"]==0 and result["reserve_shortages"]==1
        assert result["censored_interruptions"]==1 and result["service_interruption_grid_s"]==75.
    elif name=="D":
        assert [(r["uav"],r["time_s"]) for r in dispatch]==[(1,70.)]
        assert result["completion_s"]==105. and result["reused_uavs"]==1
        assert result["sorties"]==2
    elif name=="E":
        assert len(retired)==2 and retired[0]["time_s"]==retired[1]["time_s"]
        assert result["reserve_shortages"]==1 and result["servicing_queue_waits"]>=1
        assert result["replacement_events"]==2 and result["completed"]
    elif name=="F":
        assert result["sorties"]==0 and result["failure_reason"]=="energy_range"
        assert not result["completed"]
    elif name=="G":
        assert result["completion_s"]==5. and result["replacement_requests"]==0
        assert result["replacement_events"]==0 and result["battery_retirements"]==0
    else:
        raise ValueError(name)
    assert result["energy_safety_violations"]==result["executed_late_tasks"]==0


def run_case(name,config):
    mission=Mission(config,make_world(config,0)).run()
    result=measure(mission)
    check_control(name,mission,result)
    return mission,result
