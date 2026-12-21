from dataclasses import replace
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from versioned import PHASE0
from config import load
from controls import cases
from geography import make_world
from analytical import analytical_rows
from integration import RetirementMission,execute
from policies import POLICIES
from preservation import Link,retirement_j,retirement_pct,transmission_s,upload_j
from retirement_metrics import score

BASE=load(PHASE0/"configs/default.yaml")
DATA=load(ROOT/"configs/protocol.yaml")
CASES=cases(BASE)
LINK=Link(**DATA["link"])


def go(policy="Dynamic-KAHO",case="B",link=LINK):
    c=CASES[case]
    mission=execute(c,make_world(c,0),POLICIES[policy],link,0)
    return mission,score(mission)[0]


class Retirement(unittest.TestCase):
    def test_reference_equations_and_monotonicity(self):
        small=transmission_s(137825,10e6)
        full=transmission_s(44872481,10e6)
        self.assertAlmostEqual(small,.11026)
        self.assertAlmostEqual(upload_j(0,small,160),17.6416)
        self.assertAlmostEqual(full,35.8979848)
        self.assertAlmostEqual(upload_j(0,full,160),5743.677568)
        self.assertAlmostEqual(retirement_pct(retirement_j(18000,17.6416,54000),270000),
                               26.67320059259259)
        self.assertLess(transmission_s(137825,20e6),small)
        self.assertGreater(full,small)
        self.assertEqual(len(analytical_rows()),3*6*7)
        self.assertLess(retirement_j(300*18,0,54000),retirement_j(1400*18,0,54000))

    def test_control_b_both_continuity_endpoints(self):
        _,r=go("Dynamic-NoKT")
        self.assertEqual(r["route_delay_grid_s"],15.)
        self.assertEqual(r["observation_interruption_grid_s"],35.)
        self.assertEqual(r["energy_j"],10000.)
        self.assertEqual(r["completion_s"],60.)

    def test_serialize_transmit_return_energy_conserved(self):
        m,r=go()
        self.assertEqual(r["uploads_succeeded"],1)
        self.assertAlmostEqual(r["energy_j"],10000+r["preservation_j"])
        log=m.log.rows
        retirement=next(e for e in log if e["event"]=="battery_retirement")
        outbound=next(e for e in log if e["event"]=="op_start" and e.get("kind")=="return" and e["uav"]==1)
        self.assertEqual((retirement["x_m"],retirement["y_m"]),(outbound["x_m"],outbound["y_m"]))
        self.assertAlmostEqual(outbound["time_s"]-retirement["time_s"],r["preservation_s"])
        self.assertEqual(r["energy_safety_violations"],0)

    def test_cached_current_avoids_both_costs(self):
        _,r=go("Dynamic-FullModel",link=replace(LINK,bandwidth_mbps=.1,cached_every_tasks=1))
        self.assertEqual(r["cached_skips"],1)
        self.assertEqual(r["preservation_j"],0.)
        self.assertEqual(r["completion_s"],60.)

    def test_stale_version_does_not_suppress_upload(self):
        c=CASES["B"]
        m=RetirementMission(c,make_world(c,0),POLICIES["Dynamic-KAHO"],LINK,0)
        m.bs_cache.add((1,1,1))
        m.run()
        row=score(m)[0]
        self.assertEqual(row["uploads_succeeded"],1)
        self.assertTrue(any(e["event"]=="upload_succeeded" and e["checkpoint"]==[1,1,2] for e in m.log.rows))

    def test_failed_transmission_does_not_cache_checkpoint(self):
        m,r=go(link=replace(LINK,drop_probability=1.))
        self.assertEqual(r["uploads_failed"],1)
        self.assertEqual(r["uploads_succeeded"],0)
        self.assertNotIn((1,1,2),m.bs_cache)
        self.assertGreater(r["preservation_j"],0.)
        self.assertLess(r["preservation_j"],go()[1]["preservation_j"])

    def test_unavailable_or_impossible_link_recovers(self):
        for cfg in (replace(LINK,availability=False),replace(LINK,bandwidth_mbps=.1)):
            _,r=go("Dynamic-FullModel",link=cfg)
            self.assertEqual(r["preservation_j"],0.)
            self.assertEqual(r["uploads_succeeded"],0)
            self.assertEqual(r["skipped_preservation"],1)
            self.assertEqual(r["energy_safety_violations"],0)
            self.assertEqual(r["completion_s"],60.)

    def test_retire_without_successor_and_report_censoring(self):
        _,r=go(case="C")
        self.assertEqual(r["battery_retirements"],1)
        self.assertEqual(r["replacement_events"],0)
        self.assertEqual(r["uploads_succeeded"],1)
        self.assertEqual((r["route_censored"],r["observation_censored"]),(1,1))
        self.assertEqual(r["energy_safety_violations"],0)

    def test_fixed_threshold_does_not_bypass_guard(self):
        _,r=go("Fixed-20-KAHO")
        self.assertEqual(r["safety_interventions"],1)
        self.assertEqual(r["energy_safety_violations"],0)


if __name__=="__main__":
    unittest.main()
