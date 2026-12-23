"""Audit configured inbound edges against SUMO topology and route demand.

Run from the repository root:
    python scripts/audit_network_edge_mapping.py

This is a read-only diagnostic. It does not modify SUMO files or simulations.
"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NETWORK_EDGE_FILE = PROJECT_ROOT / "sumo" / "network" / "edges.edg.xml"
ROUTE_DIR = PROJECT_ROOT / "sumo" / "routes"
SCENARIOS = ("low", "medium", "high", "uneven", "bursty", "incident")


def validate_edge_targets(
    intersection_edges: Mapping[str, Mapping[str, str]],
    edge_targets: Mapping[str, str],
) -> list[str]:
    """Return configured inbound edges missing from the network or targeting elsewhere."""
    errors = []
    for intersection_id, directions in intersection_edges.items():
        for direction, edge_id in directions.items():
            target = edge_targets.get(edge_id)
            if target is None:
                errors.append(
                    f"{intersection_id}.{direction}: mapped edge {edge_id} is absent from the network"
                )
            elif target != intersection_id:
                errors.append(
                    f"{intersection_id}.{direction}: edge {edge_id} targets {target}, "
                    f"expected {intersection_id}"
                )
    return errors


def load_edge_targets(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"SUMO edge definitions not found: {path}")
    targets = {}
    for element in ET.parse(path).getroot().findall("edge"):
        edge_id = element.get("id")
        target = element.get("to")
        if edge_id and target:
            targets[edge_id] = target
    return targets


def count_route_edge_usage(path: Path) -> Counter[str]:
    """Count route definitions that traverse each edge in one scenario file."""
    if not path.is_file():
        raise FileNotFoundError(f"SUMO route file not found: {path}")
    counts: Counter[str] = Counter()
    for element in ET.parse(path).getroot().iter("route"):
        edge_string = element.get("edges", "")
        for edge_id in edge_string.split():
            counts[edge_id] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=SCENARIOS,
        default=list(SCENARIOS),
        help="Scenarios to inspect (default: all six network scenarios).",
    )
    args = parser.parse_args()

    from src.perception.network_traffic_state import INTERSECTION_EDGES

    edge_targets = load_edge_targets(NETWORK_EDGE_FILE)
    errors = validate_edge_targets(INTERSECTION_EDGES, edge_targets)

    scenario_counts = {
        scenario: count_route_edge_usage(ROUTE_DIR / f"{scenario}.rou.xml")
        for scenario in args.scenarios
    }

    print("=" * 88)
    print("NETWORK INBOUND-EDGE / ROUTE-DEMAND AUDIT")
    print("=" * 88)
    if errors:
        print("TOPOLOGY VALIDATION: FAILED")
        for error in errors:
            print(f"  ERROR: {error}")
    else:
        print("TOPOLOGY VALIDATION: PASS (all configured edges exist and enter their mapped junction)")

    print()
    print(f"{'junction':<10}{'direction':<12}{'edge':<20}" +
          "".join(f"{scenario:>12}" for scenario in args.scenarios))
    for intersection_id, directions in INTERSECTION_EDGES.items():
        for direction, edge_id in directions.items():
            target = edge_targets.get(edge_id, "MISSING")
            status = " [TARGET MISMATCH]" if target != intersection_id else ""
            print(
                f"{intersection_id:<10}{direction:<12}{edge_id:<20}"
                + "".join(
                    f"{counts.get(edge_id, 0):>12}"
                    for counts in scenario_counts.values()
                )
                + status
            )

    print()
    print("Counts are route-definition occurrences, not observed vehicle counts.")
    print("A zero means the scenario route file does not use that inbound edge.")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
