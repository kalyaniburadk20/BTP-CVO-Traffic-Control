import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROUTES = ROOT / "sumo" / "routes"
CONFIGS = ROOT / "sumo" / "configs"


class StressScenarioFileTests(unittest.TestCase):
    def read_routes(self, name):
        root = ET.parse(ROUTES / f"{name}.rou.xml").getroot()
        vehicles = root.findall("vehicle")
        ids = [vehicle.attrib["id"] for vehicle in vehicles]
        self.assertEqual(len(ids), len(set(ids)), f"duplicate vehicle IDs in {name}")
        return vehicles

    def test_uneven_scenario_concentrates_north_approach_demand(self):
        vehicles = self.read_routes("uneven")
        self.assertEqual(len(vehicles), 416)
        targeted = {"N1_to_J1", "N2_to_J2", "N3_to_J3"}
        targeted_count = sum(
            vehicle.find("route").attrib["edges"].split()[0] in targeted
            for vehicle in vehicles
        )
        self.assertGreaterEqual(targeted_count / len(vehicles), 0.60)

    def test_bursty_scenario_contains_four_arrival_waves(self):
        vehicles = self.read_routes("bursty")
        self.assertEqual(len(vehicles), 240)
        departures = [float(vehicle.attrib["depart"]) for vehicle in vehicles]
        windows = [(60, 75), (210, 225), (360, 375), (510, 525)]
        counts = [
            sum(start <= depart < end for depart in departures)
            for start, end in windows
        ]
        self.assertEqual(counts, [60, 60, 60, 60])

    def test_incident_scenario_uses_high_demand_routes(self):
        vehicles = self.read_routes("incident")
        self.assertEqual(len(vehicles), 240)

    def test_all_stress_sumocfg_files_reference_existing_routes(self):
        for name in ("uneven", "bursty", "incident"):
            root = ET.parse(CONFIGS / f"{name}_network.sumocfg").getroot()
            inputs = root.find("input")
            self.assertIsNotNone(inputs)
            net_file = inputs.find("net-file").attrib["value"]
            route_file = inputs.find("route-files").attrib["value"]
            config_dir = CONFIGS
            self.assertTrue((config_dir / net_file).resolve().is_file())
            self.assertTrue((config_dir / route_file).resolve().is_file())


if __name__ == "__main__":
    unittest.main()
