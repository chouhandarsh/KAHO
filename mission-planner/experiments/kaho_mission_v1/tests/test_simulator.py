from dataclasses import replace
from math import fsum
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

from cells import footprint, union_area
from config import configuration, load, override
from controls import cases, run_case
from geography import make_world
from metrics import measure
from mission import Mission

BASE=load(ROOT/"configs/default.yaml")
CASES=cases(BASE)


def execute(c,seed=0):
    mission=Mission(c,make_world(c,seed)).run()
    return mission,measure(mission)


class ControlledTimelines(unittest.TestCase):
    def test_a_single_sortie(self): run_case("A",CASES["A"])
    def test_b_natural_replacement_and_analytical_timeline(self): run_case("B",CASES["B"])
    def test_c_no_ready_replacement(self): run_case("C",CASES["C"])
    def test_d_same_aircraft_redeployed(self): run_case("D",CASES["D"])
    def test_e_simultaneous_requests_and_charger_queue(self): run_case("E",CASES["E"])
    def test_f_energy_infeasible(self): run_case("F",CASES["F"])
    def test_g_short_mission_zero_handoff(self): run_case("G",CASES["G"])

    def test_exact_deadline_capture_and_safe_recovery(self):
        m,r=execute(replace(CASES["A"],deadline_s=25.))
        self.assertEqual(r["completion_s"],25.)
        self.assertEqual(r["all_recovered_s"],40.)
        self.assertEqual(r["executed_late_tasks"],0)
        kinds=[e["event"] for e in m.log.rows if e["time_s"]==25.]
        self.assertLess(kinds.index("task_done"),kinds.index("mission_deadline"))


class ResourceAndWorkInvariants(unittest.TestCase):
    def test_fifo_swap_and_charge_are_finite(self):
        cfg=CASES["E"]
        cfg=replace(cfg,service=replace(cfg.service,mode="swap",swap_bays=1,spare_packs=1,
                                       chargers=1,swap_s=10.,charge_s=45.,turnaround_s=2.))
        m,r=execute(cfg)
        starts,charge={},{}
        for event in m.log.rows:
            t=event["time_s"]
            if event["event"]=="swap_start":
                self.assertLess(len(starts),cfg.service.swap_bays)
                self.assertGreaterEqual(event["charged_spares"],0)
                starts[event["uav"]]=t
            elif event["event"]=="swap_done":
                self.assertAlmostEqual(t-starts.pop(event["uav"]),10.)
            elif event["event"]=="charge_start":
                self.assertLess(len(charge),cfg.service.chargers)
                charge[event["charging_pack"]]=t
            elif event["event"]=="charge_done":
                self.assertAlmostEqual(t-charge.pop(event["charging_pack"]),45.)
        self.assertGreater(r["servicing_queue_waits"],0)
        self.assertEqual(len(starts)+len(charge),0)
        for done in (e for e in m.log.rows if e["event"]=="swap_done"):
            release=next(e for e in m.log.rows[done["seq"]+1:] if e["event"]=="ready" and e["uav"]==done["uav"])
            self.assertAlmostEqual(release["time_s"]-done["time_s"],2.)

    def test_no_unlimited_batteries(self):
        c=CASES["D"]
        c=replace(c,service=replace(c.service,mode="swap",spare_packs=0))
        m,r=execute(c)
        self.assertEqual(r["sorties"],1)
        self.assertFalse(r["completed"])
        self.assertTrue(any(e["event"]=="service_blocked" for e in m.log.rows))

    def test_operation_intervals_and_energy(self):
        m,r=execute(CASES["E"])
        pending={}
        for e in m.log.rows:
            if e["event"]=="op_start":
                self.assertNotIn(e["uav"],pending)
                pending[e["uav"]]=e
            if e["event"]=="op_end":
                previous=pending.pop(e["uav"])
                self.assertAlmostEqual(e["time_s"]-previous["time_s"],previous["duration_s"])
                self.assertAlmostEqual(previous["battery_j"]-e["battery_j"],e["used_j"])
                self.assertGreaterEqual(e["battery_j"],m.config.safe_j-1e-8)
        self.assertFalse(pending)
        self.assertAlmostEqual(r["energy_j"],fsum(u.used_j for u in m.vehicles.values()))
        charged=fsum(e["added_j"] for e in m.log.rows if e["event"]=="charge_done")
        packs=[u.pack for u in m.vehicles.values()]+list(m.service.all_uninstalled())
        self.assertAlmostEqual(fsum(p.joules for p in packs),len(packs)*m.config.capacity_j+charged-r["energy_j"])

    def test_work_and_continuation(self):
        m,r=execute(CASES["B"])
        tasks=[e["task"] for e in m.log.rows if e["event"]=="task_done"]
        self.assertEqual(len(tasks),len(set(tasks)))
        self.assertEqual(set(tasks),set(m.world.tasks))
        [retirement]=[e for e in m.log.rows if e["event"]=="battery_retirement"]
        [next_dispatch]=[e for e in m.log.rows if e["event"]=="replacement_dispatch"]
        self.assertEqual(retirement["cursor"],next_dispatch["cursor"])
        self.assertEqual(r["unfinished_wu"],0.)

    def test_overlapping_cameras_cover_partial_edges(self):
        c=configuration(override(BASE,{"area_m":[181,173],"base_m":[60,90],"grid_shape":[2,2],
            "camera_footprint_m":[73,51],"cross_overlap":.25,"along_overlap":.4,
            "buildings":{"density_per_km2":0}}))
        m,r=execute(c)
        cells=m.world.cells
        self.assertEqual(len({x.id for x in cells}),len(cells))
        self.assertAlmostEqual(fsum(x.area_m2 for x in cells),181*173)
        self.assertAlmostEqual(union_area([footprint(x.center,c) for x in cells]),181*173)
        self.assertEqual(r["covered_cells"],len(cells))
        self.assertAlmostEqual(r["independent_footprint_area_pct"],100.)

    def test_seed_and_event_reproduction(self):
        c=configuration(override(BASE,{"area_m":[230,250],"base_m":[115,125],
                           "buildings":{"layout":"clustered","density_per_km2":2000}}))
        a,ra=execute(c,8)
        b,rb=execute(c,8)
        different=make_world(c,9)
        self.assertEqual(a.world.buildings,b.world.buildings)
        self.assertNotEqual(a.world.buildings,different.buildings)
        self.assertEqual(a.log.rows,b.log.rows)
        self.assertEqual(ra,rb)

    def test_zero_physically_available_aircraft_is_infeasible(self):
        _,r=execute(replace(CASES["F"],initial_active=0,physical_fleet=0))
        self.assertEqual(r["sorties"],0)
        self.assertEqual(r["failure_reason"],"no_initial_positions")

    def test_preparation_communication_and_airborne_wait_use_distinct_power(self):
        c=replace(CASES["A"],status_report_s=2.,airborne_wait_s=3.,
                  power_w={**CASES["A"].power_w,"communication":120.,"waiting":90.})
        m,r=execute(c)
        charges={e["kind"]:e["used_j"] for e in m.log.rows if e["event"]=="op_end"}
        self.assertEqual(charges["status"],240.)
        self.assertEqual(charges["entry_wait"],270.)
        self.assertEqual(r["completion_s"],30.)


if __name__=="__main__":
    unittest.main()
