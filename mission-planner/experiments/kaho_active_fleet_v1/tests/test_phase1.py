import sys
import unittest
from dataclasses import replace
from math import fsum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from environment import Building, environment, grids, lanes, load_config
from equations import g1, g2, g3, g4, g5
from fleet import combine, enumerate_cuts, grid_plans, within_budget
from routes import Catalog, execute
from run import analytical_grid

BASE = load_config(ROOT / "configs" / "default.yaml")


class Equations(unittest.TestCase):
    def test_g1_exact_count_and_empty_region(self):
        self.assertEqual(g1(1000,1000,500), 4)
        self.assertEqual(g1(1050,750,500), 6)
        self.assertEqual(g1(0,750,500), 0)
        with self.assertRaises(ValueError):
            g1(1,1,0)

    def test_g2_area_task_terms_and_grid_additivity(self):
        self.assertAlmostEqual(g2(250_000,5,50,5,30/250_000), 1150)
        self.assertAlmostEqual(sum(g2(12_500,5,50,5,2/12_500) for _ in range(2)),
                               g2(25_000,5,50,5,4/25_000))
        self.assertEqual(g2(0,5,50,5,1), 0)
        with self.assertRaises(ValueError):
            g2(250,0,50,5,0)

    def test_g3_subtracts_each_cost_before_positive_part(self):
        self.assertEqual(g3(270_000,5400,7200,3600,54_000,150), 1332)
        self.assertEqual(g3(100,30,30,20,21,1), 0)

    def test_g4_uses_rate_and_both_capacity_limits(self):
        self.assertEqual(g4(1.5,600,800,100), 900)
        self.assertEqual(g4(1.5,600,500,100), 600)
        self.assertEqual(g4(1,600,100,120), 0)
        self.assertEqual(g4(0,600,500,100), 0)

    def test_g5_ceils_per_grid_and_flags_infeasibility(self):
        self.assertEqual(g5([101,101],[100,100]), ([2,2],4))
        self.assertEqual(g5([0,0],[0,100]), ([0,0],0))
        self.assertEqual(g5([0,1],[0,0]), ([0,None],None))
        self.assertEqual(g5([],[]), ([],0))


class Waypoints(unittest.TestCase):
    def test_clipped_grids_and_disjoint_boundary_assignment(self):
        c = replace(BASE, region_m=(1050,730), scan_axis="x")
        cells = grids(*c.region_m,c.grid_side_m)
        self.assertEqual(len(cells),6)
        self.assertEqual(sum(g.area for g in cells),1050*730)
        points = (Building(1,(500.,500.),True), Building(2,(1049.99,729.99),False))
        seen = []
        for g in cells:
            strip = lanes(g,points,c)
            self.assertAlmostEqual(sum(x.width*x.length for x in strip),g.area)
            self.assertTrue(all(0 < x.width <= c.strip_spacing_m for x in strip))
            seen.extend(b.id for x in strip for b in x.buildings)
        self.assertEqual(sorted(seen),[1,2])

    def test_waypoint_operations_coverage_and_battery_conservation(self):
        c = replace(BASE,region_m=(75,80),base_m=(0,0),upload_s=12,setup_s=3)
        grid = grids(*c.region_m,c.grid_side_m)[0]
        scans = lanes(grid,(Building(1,(19.,20.),True), Building(2,(65.,79.),True)),c)
        catalog = Catalog(scans,c)
        route = catalog.best[0,2]
        legs = catalog.legs(route)
        trace = execute(legs,c)
        self.assertTrue(trace["finished"])
        self.assertAlmostEqual(trace["area_m2"], 6000)
        self.assertEqual(set(trace["task_ids"]),{1,2})
        self.assertAlmostEqual(trace["energy_j"], fsum(leg.seconds*leg.watts for leg in legs))
        self.assertAlmostEqual(trace["remaining_j"]+trace["energy_j"],c.initial_j)
        self.assertAlmostEqual(fsum(leg.joules for leg in legs if leg.kind=="upload"), c.upload_j)
        self.assertTrue(all(e >= c.safety_j for _,_,e in trace["trace"]))
        self.assertEqual(trace["trace"][-1][0].end, c.base_m)
        self.assertAlmostEqual(sum(leg.distance_m for leg in legs if leg.kind=="survey"),160.)

    def test_turns_and_followup_detour_have_explicit_cost(self):
        c = replace(BASE,region_m=(100,80),base_m=(0,0))
        [g] = grids(*c.region_m,c.grid_side_m)
        scans = lanes(g, (Building(1,(35,20),True),), c)
        catalog = Catalog(scans,c)
        route = catalog.best[0,2]
        legs = catalog.legs(route)
        self.assertEqual(sum(s.seconds for s in legs if s.kind == "turn"),12)
        self.assertEqual(sum(s.distance_m for s in legs if s.kind == "observation_transit"),20)
        self.assertEqual(sum(s.distance_m for s in legs if s.kind == "transition"),50)
        row, _ = analytical_grid(g, scans, c)
        self.assertAlmostEqual(row["g2_wu"],37)
        self.assertAlmostEqual(row["corrected_wu"],route.survey_s)

    def test_infeasible_assignment_stops_without_spending_reserve(self):
        c = replace(BASE,battery_endurance_s=60)
        g = grids(*c.region_m,c.grid_side_m)[0]
        scans = lanes(g,(),c)
        catalog = Catalog(scans,c)
        route = catalog.options[0,10][0]
        self.assertFalse(route.feasible)
        result = execute(catalog.legs(route),c)
        self.assertEqual(result["stop"],"battery")
        self.assertFalse(result["reserve_violation"])
        self.assertEqual(enumerate_cuts(catalog)[0],set())

    def test_deadline_is_survey_finish_and_return_is_separate(self):
        c = replace(BASE,region_m=(40,100),base_m=(0,0),deadline_s=23)
        [g] = grids(*c.region_m,c.grid_side_m)
        cat = Catalog(lanes(g,(),c),c)
        route = cat.best[0,1]
        result = execute(cat.legs(route),c)
        self.assertTrue(result["finished"])
        self.assertAlmostEqual(result["last_work_s"],22.)
        self.assertGreater(result["returned_s"],c.deadline_s)
        c2 = replace(c,deadline_s=21)
        cat2 = Catalog(lanes(g,(),c2),c2)
        self.assertIsNone(cat2.best[0,1])
        route = cat2.options[0,1][0]
        self.assertEqual(execute(cat2.legs(route),c2)["stop"],"deadline")

    def test_safe_retreat_prefix_with_more_expensive_travel(self):
        c = replace(BASE,region_m=(100,500),base_m=(50,0),survey_power_w=10,travel_power_w=100,
                    travel_speed_mps=1,battery_endurance_s=1000)
        [g] = grids(*c.region_m,c.grid_side_m)
        cat = Catalog(lanes(g,(),c),c)
        route = cat.options[0,2][0]
        self.assertLess(route.joules+c.safety_j,c.initial_j)
        self.assertFalse(route.battery_ok)
        result = execute(cat.legs(route),c)
        self.assertEqual(result["stop"],"battery")
        self.assertFalse(result["reserve_violation"])

    def test_seeded_buildings_and_all_categories_are_reproducible(self):
        region = grids(*BASE.region_m,BASE.grid_side_m)
        from environment import CATEGORIES
        for category in (*CATEGORIES,"deterministic"):
            a = environment(BASE,region,category,0)
            self.assertEqual(a,environment(BASE,region,category,0))
            self.assertEqual(len(a),len({b.id for b in a}))


class Certification(unittest.TestCase):
    def test_exhaustive_masks_and_dynamic_program_agree(self):
        grid_options = []
        for grid in grids(*BASE.region_m,BASE.grid_side_m):
            scans = lanes(grid,(),BASE)
            cat = Catalog(scans,BASE)
            opts = grid_plans(grid.id,cat,[100.]*10)
            full_dp = {k for k,p in opts.items() if p.completed_wu==1000}
            full_exhaustive, checked = enumerate_cuts(cat)
            self.assertEqual(checked,512)
            self.assertEqual(full_dp,full_exhaustive)
            grid_options.append(opts)
        mission = combine(grid_options)
        self.assertLess(within_budget(mission,3).completed_wu,4000)
        self.assertEqual(within_budget(mission,4).completed_wu,4000)

    def test_zero_work_mission(self):
        p = combine([])
        self.assertEqual(within_budget(p,0).completed_wu,0)
        self.assertEqual(within_budget(p,0).routes,())
        self.assertEqual(execute((),BASE)["energy_j"],0)


if __name__ == "__main__":
    unittest.main()
