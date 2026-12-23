"""Audit configured inbound edges against SUMO topology and route demand.

Run from the repository root:
    python scripts/audit_network_edge_mapping.py

This is a read-only diagnostic. It does not modify SUMO files or simulations.
"""
from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
NETWORK_EDGE_FILE = PROJECT_ROOT / "sumo" / "network" / "edges.edg.xml"
NETWORK_NODE_FILE = PROJECT_ROOT / "sumo" / "network" / "nodes.nod.xml"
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


def load_edge_endpoints(path: Path) -> dict[str, tuple[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"SUMO edge definitions not found: {path}")
    endpoints = {}
    for element in ET.parse(path).getroot().findall("edge"):
        edge_id = element.get("id")
        source = element.get("from")
        target = element.get("to")
        if edge_id and source and target:
            endpoints[edge_id] = (source, target)
    return endpoints


def load_node_coordinates(path: Path) -> dict[str, tuple[float, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"SUMO node definitions not found: {path}")
    coordinates = {}
    for element in ET.parse(path).getroot().findall("node"):
        node_id = element.get("id")
        x = element.get("x")
        y = element.get("y")
        if node_id and x is not None and y is not None:
            coordinates[node_id] = (float(x), float(y))
    return coordinates


def validate_edge_orientations(
    intersection_edges: Mapping[str, Mapping[str, str]],
    edge_endpoints: Mapping[str, tuple[str, str]],
    node_coordinates: Mapping[str, tuple[float, float]],
) -> list[str]:
    """Check that each configured inbound edge originates in its named cardinal direction."""
    errors = []
    for intersection_id, directions in intersection_edges.items():
        junction_xy = node_coordinates.get(intersection_id)
        if junction_xy is None:
            errors.append(f"{intersection_id}: junction node coordinates are missing")
            continue
        junction_x, junction_y = junction_xy
        for direction, edge_id in directions.items():
            endpoints = edge_endpoints.get(edge_id)
            if endpoints is None:
                continue  # Missing-edge errors are reported by validate_edge_targets.
            source, target = endpoints
            if target != intersection_id:
                continue  # Wrong-target errors are reported by validate_edge_targets.
            source_xy = node_coordinates.get(source)
            if source_xy is None:
                errors.append(
                    f"{intersection_id}.{direction}: source node {source} has no coordinates"
                )
                continue
            source_x, source_y = source_xy
            correctly_oriented = {
                "north": source_y > junction_y,
                "south": source_y < junction_y,
                "east": source_x > junction_x,
                "west": source_x < junction_x,
            }.get(direction, False)
            if not correctly_oriented:
                errors.append(
                    f"{intersection_id}.{direction}: edge {edge_id} source "
                    f"{source} at ({source_x:g}, {source_y:g}) is not {direction} "
                    f"of {intersection_id} at ({junction_x:g}, {junction_y:g})"
                )
    return errors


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

    edge_endpoints = load_edge_endpoints(NETWORK_EDGE_FILE)
    edge_targets = {
        edge_id: target
        for edge_id, (_, target) in edge_endpoints.items()
    }
    node_coordinates = load_node_coordinates(NETWORK_NODE_FILE)
    errors = (
        validate_edge_targets(INTERSECTION_EDGES, edge_targets)
        + validate_edge_orientations(
            INTERSECTION_EDGES, edge_endpoints, node_coordinates
        )
    )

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
        print("TOPOLOGY VALIDATION: PASS (edges exist, enter mapped junctions, and originate in named cardinal directions)")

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
