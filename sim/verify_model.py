"""Scientific verification checks for the SUMO corridor model.

Verification asks whether the model is internally consistent and reproducible.
It does not prove that the model represents the real corridor correctly; that
requires validation against independent observations.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "base.sumocfg"
DEFAULT_SMOKE_END = 600.0


@dataclass
class Finding:
    level: str
    check: str
    message: str


class Verifier:
    def __init__(self, root: Path, config: Path) -> None:
        self.root = root
        self.config = config
        self.findings: list[Finding] = []
        self.net_path: Path | None = None
        self.route_paths: list[Path] = []
        self.additional_paths: list[Path] = []
        self.net_tree: ET.ElementTree | None = None
        self.route_trees: dict[Path, ET.ElementTree] = {}
        self.additional_trees: dict[Path, ET.ElementTree] = {}
        self.edges: set[str] = set()
        self.regular_edges: set[str] = set()
        self.lanes: dict[str, dict[str, float | str]] = {}
        self.connections: set[tuple[str, str]] = set()

    def add(self, level: str, check: str, message: str) -> None:
        self.findings.append(Finding(level, check, message))

    def error(self, check: str, message: str) -> None:
        self.add("ERROR", check, message)

    def warn(self, check: str, message: str) -> None:
        self.add("WARN", check, message)

    def info(self, check: str, message: str) -> None:
        self.add("INFO", check, message)

    def parse_xml(self, path: Path, check: str) -> ET.ElementTree | None:
        if not path.exists():
            self.error(check, f"Missing file: {path}")
            return None
        try:
            return ET.parse(path)
        except ET.ParseError as exc:
            self.error(check, f"XML parse error in {path}: {exc}")
        except OSError as exc:
            self.error(check, f"Cannot read {path}: {exc}")
        return None

    def resolve_config_path(self, raw_value: str, base: Path) -> Path:
        path = Path(raw_value)
        if path.is_absolute():
            return path
        return (base / path).resolve()

    def split_path_list(self, raw_value: str | None) -> list[str]:
        if not raw_value:
            return []
        return [part.strip() for part in raw_value.split(",") if part.strip()]

    def load_config(self) -> ET.ElementTree | None:
        tree = self.parse_xml(self.config, "config-xml")
        if tree is None:
            return None

        cfg_dir = self.config.parent
        root = tree.getroot()
        net = root.find("./input/net-file")
        if net is None or not net.attrib.get("value"):
            self.error("config-inputs", "Configuration has no input/net-file value.")
        else:
            self.net_path = self.resolve_config_path(net.attrib["value"], cfg_dir)

        route = root.find("./input/route-files")
        self.route_paths = [
            self.resolve_config_path(value, cfg_dir)
            for value in self.split_path_list(route.attrib.get("value") if route is not None else None)
        ]
        if not self.route_paths:
            self.error("config-inputs", "Configuration has no input/route-files value.")

        additional = root.find("./input/additional-files")
        self.additional_paths = [
            self.resolve_config_path(value, cfg_dir)
            for value in self.split_path_list(
                additional.attrib.get("value") if additional is not None else None
            )
        ]

        begin = get_float(root.find("./time/begin"), "value")
        end = get_float(root.find("./time/end"), "value")
        step = get_float(root.find("./time/step-length"), "value")
        if begin is None or end is None or step is None:
            self.error("config-time", "Configuration must define numeric begin, end, and step-length.")
        else:
            if begin < 0:
                self.warn("config-time", f"Simulation begin is negative ({begin}).")
            if end <= begin:
                self.error("config-time", f"Simulation end ({end}) must be greater than begin ({begin}).")
            if step <= 0:
                self.error("config-time", f"Step length must be positive, got {step}.")
            elif step > 1.0:
                self.warn("config-time", f"Step length {step} s may be coarse for bicycle/pedestrian interactions.")

        seed = root.find("./random_number/seed")
        if seed is None or not seed.attrib.get("value"):
            self.warn("reproducibility", "Configuration has no fixed random_number/seed.")
        else:
            self.info("reproducibility", f"Fixed random seed: {seed.attrib['value']}.")

        ignore_route_errors = root.find(".//ignore-route-errors")
        if ignore_route_errors is not None and ignore_route_errors.attrib.get("value", "").lower() == "true":
            self.error("reproducibility", "ignore-route-errors=true can hide invalid demand/network relations.")

        return tree

    def load_network(self) -> None:
        if self.net_path is None:
            return
        tree = self.parse_xml(self.net_path, "network-xml")
        if tree is None:
            return
        self.net_tree = tree
        root = tree.getroot()
        for edge in root.findall("edge"):
            edge_id = edge.attrib.get("id")
            if not edge_id:
                self.error("network-structure", "Found edge without id.")
                continue
            self.edges.add(edge_id)
            if edge.attrib.get("function") not in {"internal", "walkingarea", "crossing"}:
                self.regular_edges.add(edge_id)
            for lane in edge.findall("lane"):
                lane_id = lane.attrib.get("id")
                if not lane_id:
                    self.error("network-structure", f"Edge {edge_id} has a lane without id.")
                    continue
                length = parse_float(lane.attrib.get("length"))
                speed = parse_float(lane.attrib.get("speed"))
                width = parse_float(lane.attrib.get("width"))
                self.lanes[lane_id] = {
                    "edge": edge_id,
                    "length": length if length is not None else math.nan,
                    "speed": speed if speed is not None else math.nan,
                    "width": width if width is not None else math.nan,
                }
                if length is None or length <= 0:
                    self.error("network-geometry", f"Lane {lane_id} has non-positive or missing length.")
                if speed is None or speed <= 0:
                    self.error("network-geometry", f"Lane {lane_id} has non-positive or missing speed.")
                if width is None or width <= 0:
                    self.error("network-geometry", f"Lane {lane_id} has non-positive or missing width.")

        for connection in root.findall("connection"):
            from_edge = connection.attrib.get("from")
            to_edge = connection.attrib.get("to")
            if from_edge and to_edge:
                self.connections.add((from_edge, to_edge))

        self.info(
            "network-structure",
            f"Network contains {len(self.regular_edges)} regular edges, {len(self.lanes)} lanes, "
            f"and {len(self.connections)} explicit connections.",
        )

    def load_routes_and_additional(self) -> None:
        for path in self.route_paths:
            tree = self.parse_xml(path, "routes-xml")
            if tree is not None:
                self.route_trees[path] = tree
        for path in self.additional_paths:
            tree = self.parse_xml(path, "additional-xml")
            if tree is not None:
                self.additional_trees[path] = tree

    def verify_routes(self) -> None:
        for path, tree in self.route_trees.items():
            root = tree.getroot()
            vtypes = {elem.attrib["id"] for elem in root.findall("vType") if "id" in elem.attrib}
            distributions = {
                elem.attrib["id"]: elem
                for elem in root.findall("vTypeDistribution")
                if "id" in elem.attrib
            }
            route_defs = {
                elem.attrib["id"]: elem.attrib.get("edges", "").split()
                for elem in root.findall("route")
                if "id" in elem.attrib
            }

            for dist_id, dist in distributions.items():
                dist_vtypes = dist.attrib.get("vTypes", "").split()
                probs = [parse_float(value) for value in dist.attrib.get("probabilities", "").split()]
                missing = [value for value in dist_vtypes if value not in vtypes]
                if missing:
                    self.error("demand-types", f"{path.name}: distribution {dist_id} references unknown vTypes {missing}.")
                if probs and any(value is None or value < 0 for value in probs):
                    self.error("demand-types", f"{path.name}: distribution {dist_id} has invalid probabilities.")
                elif probs and abs(sum(value for value in probs if value is not None) - 1.0) > 1e-6:
                    self.error("demand-types", f"{path.name}: probabilities for {dist_id} do not sum to 1.")
                if len(dist_vtypes) != len(probs):
                    self.error("demand-types", f"{path.name}: {dist_id} vTypes/probabilities length mismatch.")

            for elem in root.findall("vType"):
                self.verify_vtype(path, elem)

            for route_id, edges in route_defs.items():
                self.verify_edge_sequence(path, f"route {route_id}", edges, require_connected=True)

            known_types = vtypes | set(distributions)
            for flow in root.findall("flow"):
                flow_id = flow.attrib.get("id", "<unnamed>")
                flow_type = flow.attrib.get("type")
                route_id = flow.attrib.get("route")
                if flow_type not in known_types:
                    self.error("demand-flows", f"{path.name}: flow {flow_id} references unknown type {flow_type}.")
                if route_id not in route_defs:
                    self.error("demand-flows", f"{path.name}: flow {flow_id} references unknown route {route_id}.")
                self.verify_flow_timing(path, "flow", flow_id, flow, "vehsPerHour")

            for person_flow in root.findall("personFlow"):
                flow_id = person_flow.attrib.get("id", "<unnamed>")
                flow_type = person_flow.attrib.get("type")
                if flow_type not in known_types:
                    self.error("demand-person-flows", f"{path.name}: personFlow {flow_id} references unknown type {flow_type}.")
                self.verify_flow_timing(path, "personFlow", flow_id, person_flow, "personsPerHour")
                for walk in person_flow.findall("walk"):
                    edges = walk.attrib.get("edges", "").split()
                    if not edges:
                        edges = [value for value in (walk.attrib.get("from"), walk.attrib.get("to")) if value]
                    self.verify_edge_sequence(path, f"personFlow {flow_id}", edges, require_connected=False)

            self.info(
                "demand-summary",
                f"{path.name}: {len(vtypes)} vTypes, {len(distributions)} vType distributions, "
                f"{len(route_defs)} routes, {len(root.findall('flow'))} vehicle flows, "
                f"{len(root.findall('personFlow'))} person flows.",
            )

    def verify_vtype(self, path: Path, elem: ET.Element) -> None:
        vtype_id = elem.attrib.get("id", "<unnamed>")
        vclass = elem.attrib.get("vClass", "")
        for attr in ("length", "width", "maxSpeed", "accel", "decel", "emergencyDecel", "tau", "minGap"):
            if attr in elem.attrib:
                value = parse_float(elem.attrib.get(attr))
                if value is None or value <= 0:
                    self.error("demand-parameters", f"{path.name}: vType {vtype_id} has invalid {attr}={elem.attrib.get(attr)}.")
        decel = parse_float(elem.attrib.get("decel"))
        emergency = parse_float(elem.attrib.get("emergencyDecel"))
        if decel is not None and emergency is not None and emergency < decel:
            self.warn("demand-parameters", f"{path.name}: vType {vtype_id} emergencyDecel is below decel.")
        max_speed = parse_float(elem.attrib.get("maxSpeed"))
        if max_speed is not None:
            if vclass == "bicycle" and not 2.0 <= max_speed <= 15.0:
                self.warn("demand-parameters", f"{path.name}: bicycle vType {vtype_id} maxSpeed={max_speed} m/s is outside a broad plausible range.")
            if vclass == "pedestrian" and not 0.5 <= max_speed <= 3.0:
                self.warn("demand-parameters", f"{path.name}: pedestrian vType {vtype_id} maxSpeed={max_speed} m/s is outside a broad plausible range.")
            if vclass == "passenger" and max_speed > 40.0:
                self.warn("demand-parameters", f"{path.name}: passenger vType {vtype_id} maxSpeed={max_speed} m/s is unusually high for an urban model.")

    def verify_flow_timing(self, path: Path, tag: str, flow_id: str, elem: ET.Element, rate_attr: str) -> None:
        begin = parse_float(elem.attrib.get("begin"))
        end = parse_float(elem.attrib.get("end"))
        rate = parse_float(elem.attrib.get(rate_attr))
        if begin is None or end is None or end <= begin:
            self.error("demand-timing", f"{path.name}: {tag} {flow_id} has invalid begin/end.")
        if rate is None or rate < 0:
            self.error("demand-timing", f"{path.name}: {tag} {flow_id} has invalid {rate_attr}.")
        elif rate > 2500:
            self.warn("demand-timing", f"{path.name}: {tag} {flow_id} has very high demand rate {rate_attr}={rate}.")

    def verify_edge_sequence(self, path: Path, label: str, edges: list[str], require_connected: bool) -> None:
        if not edges:
            self.error("route-edges", f"{path.name}: {label} has no edges.")
            return
        missing = [edge for edge in edges if edge not in self.regular_edges]
        if missing:
            self.error("route-edges", f"{path.name}: {label} references unknown/non-regular edges {missing}.")
            return
        if require_connected:
            broken = [
                (left, right)
                for left, right in zip(edges, edges[1:])
                if (left, right) not in self.connections
            ]
            if broken:
                shown = ", ".join(f"{left}->{right}" for left, right in broken[:5])
                self.error("route-connectivity", f"{path.name}: {label} has missing network connections: {shown}.")

    def verify_detectors(self) -> None:
        detector_tags = {"e1Detector", "inductionLoop", "laneAreaDetector", "e2Detector"}
        total = 0
        for path, tree in self.additional_trees.items():
            for elem in tree.getroot().iter():
                if elem.tag not in detector_tags:
                    continue
                total += 1
                det_id = elem.attrib.get("id", "<unnamed>")
                lane_id = elem.attrib.get("lane")
                if not lane_id:
                    self.error("detectors", f"{path.name}: detector {det_id} has no lane.")
                    continue
                lane = self.lanes.get(lane_id)
                if lane is None:
                    self.error("detectors", f"{path.name}: detector {det_id} references unknown lane {lane_id}.")
                    continue
                lane_length = float(lane["length"])
                pos = parse_float(elem.attrib.get("pos"))
                length = parse_float(elem.attrib.get("length"))
                if pos is None:
                    self.error("detectors", f"{path.name}: detector {det_id} has invalid pos.")
                elif abs(pos) > lane_length:
                    self.error("detectors", f"{path.name}: detector {det_id} pos={pos} is outside lane {lane_id} length {lane_length:.2f}.")
                if length is not None and length <= 0:
                    self.error("detectors", f"{path.name}: detector {det_id} has non-positive length.")
                if pos is not None and length is not None and pos >= 0 and pos + length > lane_length + 1e-6:
                    self.warn("detectors", f"{path.name}: detector {det_id} extends beyond lane {lane_id}.")
                freq = parse_float(elem.attrib.get("freq"))
                if freq is not None and freq <= 0:
                    self.error("detectors", f"{path.name}: detector {det_id} has non-positive freq.")
        self.info("detectors", f"Checked {total} detector definitions.")

    def verify_reproducibility_outputs(self) -> None:
        output_nodes = []
        cfg_tree = self.parse_xml(self.config, "config-xml")
        if cfg_tree is not None:
            output_nodes = list(cfg_tree.getroot().findall("./output/*"))
        if not output_nodes:
            self.warn("outputs", "No standard output files are configured.")
            return
        names = [node.tag for node in output_nodes]
        required = {"tripinfo-output", "summary-output", "statistic-output"}
        missing = sorted(required - set(names))
        if missing:
            self.warn("outputs", f"Missing recommended output streams: {missing}.")
        self.info("outputs", f"Configured output streams: {', '.join(names)}.")

    def run_static_checks(self) -> None:
        self.load_config()
        self.load_network()
        self.load_routes_and_additional()
        self.verify_routes()
        self.verify_detectors()
        self.verify_reproducibility_outputs()

    def run_sumo_smoke(self, smoke_end: float) -> None:
        sumo_binary = find_sumo_binary()
        if sumo_binary is None:
            self.warn("sumo-smoke", "SUMO binary not found on PATH or under SUMO_HOME; skipped smoke run.")
            return
        if self.net_path is None or not self.route_paths:
            self.load_config()
        cfg_tree = self.parse_xml(self.config, "sumo-smoke-config")
        if cfg_tree is None or self.net_path is None or not self.route_paths:
            self.error("sumo-smoke", "Cannot run smoke test because configuration inputs are incomplete.")
            return

        with tempfile.TemporaryDirectory(prefix="sumo_verify_") as tmp:
            tmp_path = Path(tmp)
            smoke_config = self.write_smoke_config(cfg_tree, tmp_path, smoke_end)
            command = [sumo_binary, "-c", str(smoke_config), "--no-step-log", "true"]
            result = subprocess.run(
                command,
                cwd=self.root,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if result.returncode != 0:
                self.error(
                    "sumo-smoke",
                    f"SUMO smoke run failed with exit code {result.returncode}: {last_lines(result.stderr or result.stdout)}",
                )
                return
            stats_path = tmp_path / "statistics.xml"
            stats = self.parse_xml(stats_path, "sumo-smoke")
            if stats is None:
                self.error("sumo-smoke", "SUMO completed but did not write statistics.xml.")
                return
            root = stats.getroot()
            teleports = sum_ints(root.find("teleports"), ("total", "jam", "yield", "wrongLane"))
            person_teleports = sum_ints(root.find("personTeleports"), ("total", "abortWait", "wrongDest"))
            safety = root.find("safety")
            collisions = int(parse_float(safety.attrib.get("collisions")) or 0) if safety is not None else 0
            if teleports > 0:
                self.error("sumo-smoke", f"Smoke run produced {teleports} vehicle teleports.")
            if person_teleports > 0:
                self.error("sumo-smoke", f"Smoke run produced {person_teleports} person teleports.")
            if collisions > 0:
                self.warn("sumo-smoke", f"Smoke run produced {collisions} collisions; inspect whether these are expected stress-test behavior.")
            self.info("sumo-smoke", f"SUMO smoke run completed for {smoke_end:g} s using {Path(sumo_binary).name}.")

    def write_smoke_config(self, cfg_tree: ET.ElementTree, tmp_path: Path, smoke_end: float) -> Path:
        root = cfg_tree.getroot()
        net = root.find("./input/net-file")
        if net is not None and self.net_path is not None:
            net.set("value", str(self.net_path))
        route_files = root.find("./input/route-files")
        if route_files is not None:
            route_files.set("value", ",".join(str(path) for path in self.route_paths))
        additional_files = root.find("./input/additional-files")
        if additional_files is not None:
            rewritten_additional = [
                str(rewrite_additional_outputs(path, tmp_path))
                for path in self.additional_paths
                if path.exists()
            ]
            additional_files.set("value", ",".join(rewritten_additional))
        end = root.find("./time/end")
        if end is not None:
            end.set("value", str(smoke_end))
        for output_node in root.findall("./output/*"):
            output_node.set("value", str(tmp_path / Path(output_node.attrib.get("value", output_node.tag)).name))
        statistic = root.find("./output/statistic-output")
        if statistic is not None:
            statistic.set("value", str(tmp_path / "statistics.xml"))
        cfg_path = tmp_path / "verify_smoke.sumocfg"
        ET.indent(cfg_tree, space="    ")
        cfg_tree.write(cfg_path, encoding="UTF-8", xml_declaration=True)
        return cfg_path

    def summary(self) -> dict[str, int]:
        counts = {"ERROR": 0, "WARN": 0, "INFO": 0}
        for finding in self.findings:
            counts[finding.level] = counts.get(finding.level, 0) + 1
        return counts

    def write_report(self, report_path: Path | None) -> None:
        counts = self.summary()
        print("SUMO model verification report")
        print(f"Root: {self.root}")
        print(f"Config: {self.config}")
        print(f"Result: {counts['ERROR']} error(s), {counts['WARN']} warning(s), {counts['INFO']} info item(s)")
        print()
        for finding in self.findings:
            print(f"[{finding.level}] {finding.check}: {finding.message}")
        if report_path is not None:
            payload = {
                "root": str(self.root),
                "config": str(self.config),
                "summary": counts,
                "findings": [finding.__dict__ for finding in self.findings],
            }
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print()
            print(f"Wrote machine-readable report: {report_path}")


def parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def get_float(elem: ET.Element | None, attr: str) -> float | None:
    if elem is None:
        return None
    return parse_float(elem.attrib.get(attr))


def sum_ints(elem: ET.Element | None, attrs: tuple[str, ...]) -> int:
    if elem is None:
        return 0
    return sum(int(parse_float(elem.attrib.get(attr)) or 0) for attr in attrs)


def find_sumo_binary() -> str | None:
    binary = shutil.which("sumo")
    if binary:
        return binary
    if os.environ.get("SUMO_HOME"):
        sumo_home = Path(os.environ["SUMO_HOME"])
        candidate = sumo_home / "bin" / ("sumo.exe" if sys.platform.startswith("win") else "sumo")
        if candidate.exists():
            return str(candidate)
    return None


def rewrite_additional_outputs(path: Path, tmp_path: Path) -> Path:
    tree = ET.parse(path)
    changed = False
    for elem in tree.getroot().iter():
        if "file" in elem.attrib:
            elem.set("file", str(tmp_path / Path(elem.attrib["file"]).name))
            changed = True
    if not changed:
        return path
    rewritten = tmp_path / path.name
    ET.indent(tree, space="    ")
    tree.write(rewritten, encoding="UTF-8", xml_declaration=True)
    return rewritten


def last_lines(text: str, limit: int = 8) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(lines[-limit:])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify internal consistency and reproducibility prerequisites of the SUMO model. "
            "This is verification, not field-data validation."
        )
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="SUMO configuration to verify.",
    )
    parser.add_argument(
        "--run-sumo",
        action="store_true",
        help="Also run an isolated SUMO smoke test in a temporary directory.",
    )
    parser.add_argument(
        "--smoke-end",
        type=float,
        default=DEFAULT_SMOKE_END,
        help="End time for the optional smoke run.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        help="Optional path for a machine-readable JSON report.",
    )
    args = parser.parse_args(argv)

    verifier = Verifier(ROOT, Path(args.config).resolve())
    verifier.run_static_checks()
    if args.run_sumo:
        verifier.run_sumo_smoke(args.smoke_end)
    verifier.write_report(args.report_json)
    return 1 if verifier.summary()["ERROR"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
