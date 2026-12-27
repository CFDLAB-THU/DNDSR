"""Bounded executable integration: CLI, segmented history, output and restart.

Uses only the Python standard library. CTest launches this controller outside
MPI; its child solver processes use the configured MPI launcher and rank count.
This is a functionality check, not an IV accuracy or performance experiment.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile


def check_moving_cases(run, source, folder):
    """Exercise the production clock, stage coupling and accepted output."""
    def accepted_steps(name):
        with (folder / f"{name}-history.csv").open() as stream:
            rows = [row for row in csv.DictReader(stream)
                    if row["stage"] == "-1" and int(row["step"]) > 0]
        assert [int(row["step"]) for row in rows] == [1, 2]
        assert all(int(row["capped_stages"]) == 0 for row in rows)
        return rows

    pair = source / "cases/cauchy/cartesian/acm_immersed_pair.json"
    run(pair, "--no-control", "-k", "/time/steps", "-v", "2",
        "-k", "/time/tEnd", "-v", "0.0625",
        "-k", "/output/prefix", "-v", json.dumps(str(folder / "pair")))
    summary = json.loads((folder / "pair-summary.json").read_text())
    assert summary["status"] == "target-reached" and summary["steps"] == 2
    assert math.isclose(summary["time"], 0.0625)
    assert (folder / "pair-D0-final.vtkhdf").is_file()
    pair_steps = accepted_steps("pair-D0")
    assert any(int(row["mesh_fresh"]) > 0 for row in pair_steps)
    assert any(int(row["mesh_prolonged"]) > 0 for row in pair_steps)

    # A filled P1 patch needs no wall model. An interval of one dt forces
    # reassembly before the second DITR step.
    patch = folder / "moving.json"
    patch.write_text(json.dumps({
        "defaults": {
            "mesh": {"dimension": 2}, "initialPrimitive": [1, 0.05, 0, 0, 1],
            "numerics": {"reconstruction": "gradient", "flux": "rusanov",
                         "limiter": "none", "positivity": False},
            "implicit": {"iterations": 3, "minIterations": 2,
                         "diagonal": "block", "jacobianAction": "assembled",
                         "linear": {"method": "ilu", "iterations": 2}}},
        "domains": [
            {"name": "background", "overrides": {"mesh": {
                "kind": "cartesian", "cartesian": {
                    "origin": [-1.5, -1.5, 0], "side": 4, "height": 9,
                    "maximumLevel": 6, "baseSize": 0.125,
                    "periodicAxes": [True, True, False]}}}},
            {"name": "patch", "overrides": {
                "mesh": {"file": "data/mesh/UniformSquare_10.cgns",
                         "boundaryIds": {"bc-2": 102}},
                "motion": {"center": [0.5, 0.5, 0], "exprtk": {
                    "maxTranslationSpeed": 0.1,
                    "exprs": ["x := x0 + 0.1*t; vx := 0.1; 0;"]}}}}],
        "treeOverset": {
            "background": "background", "placement": "weightedSFC",
            "forceCuts": True, "overlap": 0.05, "motionInterval": 0.002,
            "foreground": [{"domain": "patch", "farZones": [102],
                            "motionRadius": 0.72, "displacement": 0.0003}]},
        "time": {"method": "ditr", "dt": 0.002, "steps": 2},
        "output": {"prefix": str(folder / "moving"), "historyInterval": 1},
    }))
    run(patch, "--no-control")
    summary = json.loads((folder / "moving-summary.json").read_text())
    assert summary["status"] == "target-reached" and summary["steps"] == 2
    assert math.isclose(summary["time"], 0.004)
    for domain in range(2):
        steps = accepted_steps(f"moving-D{domain}")
        assert [int(row["overset_epoch"]) for row in steps] == [0, 1]
        assert all(int(row["rank_linear_solves"]) > 0 for row in steps)
        assert all(0 < int(row["mesh_active"]) < int(row["mesh_owned"]) for row in steps)
        assert (folder / f"moving-D{domain}-final.vtkhdf").is_file()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mpi", required=True)
    parser.add_argument("--np", type=int, required=True)
    args = parser.parse_args()

    def run(*arguments, success=True):
        result = subprocess.run(
            [args.mpi, "-np", str(args.np), str(args.exe),
             *map(str, arguments)],
            cwd=args.source, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=60,
        )
        assert (result.returncode == 0) == success, result.stdout
        return result.stdout

    if args.np == 1:
        assert "--overwrite_key" in run("--help")
    with tempfile.TemporaryDirectory(prefix="cauchy-frontend-") as directory:
        folder = Path(directory)
        if args.np == 2:
            check_moving_cases(run, args.source, folder)
        # Independent tiny input, not a rewrite of any maintained case.
        config = folder / "case.json"
        config.write_text(json.dumps({
            "defaults": {
                "mesh": {"file": "data/mesh/IV10_20.cgns", "dimension": 2,
                         "periodicLengths": [10, 10, 0],
                         "boundaryIds": {"PERIODIC_1": -1, "PERIODIC_1_DONOR": -4,
                                         "PERIODIC_2": -2, "PERIODIC_2_DONOR": -5}},
                "initialPrimitive": [1, 1, 1, 0, 1],
                "initialProfile": {"kind": "isentropicVortex", "strength": 1},
                "numerics": {"reconstruction": "constant", "limiter": "none"},
            },
            "domains": [{"name": "fluid", "overrides": {"execution": {"overlap": True}}}],
            "time": {"method": "ssprk3", "steps": 2, "dt": 1e-5},
            "output": {"prefix": str(folder / "first"), "interval": 0,
                       "historyInterval": 1, "historySegmentRows": 2},
        }))
        if args.np == 1:
            resolved = json.loads(run(config, "--check-config", "-k", "/time/dt", "-v", "2e-5",
                                      "-k", "/domains/0/settings/execution/overlap", "-v", "false"))
            assert resolved["time"]["dt"] == 2e-5
            assert not resolved["domains"][0]["settings"]["execution"]["overlap"]
            assert "paired" in run(
                config, "--check-config", "-k", "/time/dt", success=False)
        run(config)
        first = json.loads((folder / "first-summary.json").read_text())
        assert first["steps"] == 2 and math.isclose(first["time"], 2e-5)
        assert first["status"] == "target-reached"
        rows = []
        header = None
        segments = sorted(folder.glob("first-D0-history*.csv"),
                          key=lambda path: ("_" in path.stem, path.stem))
        assert len(segments) > 1
        for segment in segments:
            with segment.open() as stream:
                reader = csv.DictReader(stream)
                if header is None:
                    header = reader.fieldnames
                assert reader.fieldnames == header
                assert {"step", "stage", "coupled_stage", "iteration", "status",
                        "res_rho", "res_rhoE", "min_rho", "max_rho",
                        "min_rhoE", "max_rhoE"} <= set(header)
                data = list(reader)
                assert 0 < len(data) <= 2
                rows.extend(data)
        accepted = [int(row["step"]) for row in rows
                    if int(row["stage"]) == -1 and int(row["iteration"]) == -1]
        assert accepted == [0, 1, 2] and len(rows) == len(accepted)
        assert all(0 < float(row["min_rho"]) < float(
            row["max_rho"]) for row in rows)
        for row in rows:
            assert None not in row
            for column, value in row.items():
                if row["step"] == "0" and column == "residual_l2":
                    # No residual has been computed at initialization.
                    assert math.isnan(float(value))
                else:
                    assert not value or math.isfinite(
                        float(value)), (row["step"], column, value)
        assert (folder / "first-D0-final.vtkhdf").exists()
        assert (folder / "first-D0-final_bnd.vtkhdf").exists()
        snapshot = json.loads(
            (folder / "first-final-manifest.json").read_text())
        boundary, = (
            item for item in snapshot["artifacts"] if item["kind"] == "boundary")
        assert Path(boundary["path"]).name == "first-D0-final_bnd.vtkhdf"
        assert not boundary["facialFluxes"]["available"]
        run(config, "--restart", folder / "first-D0-final.h5", "-k", "/output/prefix",
            "-v", json.dumps(str(folder / "resumed")
                             ), "-k", "/time/steps", "-v", "1",
            "-k", "/output/boundaryFacialFluxes", "-v", "true")
        resumed = json.loads((folder / "resumed-summary.json").read_text())
        assert resumed["steps"] == 3 and math.isclose(resumed["time"], 3e-5)
        assert resumed["status"] == "target-reached"
        snapshot = json.loads(
            (folder / "resumed-final-manifest.json").read_text())
        surface, = (
            item for item in snapshot["artifacts"] if item["kind"] == "boundary")
        assert surface["facialFluxes"]["available"]
        assert math.isclose(surface["facialFluxes"]["observationTime"], resumed["time"])
        exact = json.loads(config.read_text())
        exact["time"].update({"method": "bdf2", "steps": 1})
        exact["output"].update({
            "prefix": str(folder / "exact"),
            # Exercise the detached writer and restart at two ranks.
            "asynchronous": args.np == 2,
            "implicit": {"exactCheckpoint": True, "checkpointInterval": 1, "visualizationInterval": 1,
                         "consoleInterval": 5},
        })
        exact_config = folder / "exact.json"
        exact_config.write_text(json.dumps(exact))
        exact_stdout = run(exact_config)
        with (folder / "exact-D0-history.csv").open() as history:
            observed = [row for row in csv.DictReader(
                history) if row["status"] == "0"]
            assert observed and all(float(row["min_rho"]) < float(
                row["max_rho"]) for row in observed)
        internal = sorted(folder.glob("exact-D0-S1_0_*.h5"))
        assert internal
        for path in internal:
            iteration = int(path.stem.rsplit("_", 1)[1])
            announcement = f"Writing checkpoint and visualization {path.stem.removeprefix('exact-')}"
            before_write, found, _ = exact_stdout.partition(announcement)
            assert found
            assert re.search(
                rf"Internal === Step \[\s*1,\s*0,\s*{iteration}\]", before_write)
        assert all(path.with_name(path.stem + "-manifest.json").is_file()
                   for path in internal)
        run(exact_config, "--restart", internal[0], "-k", "/output/prefix", "-v",
            json.dumps(str(folder / "exact_resumed")))
        exact_resumed = json.loads(
            (folder / "exact_resumed-summary.json").read_text())
        assert exact_resumed["steps"] == 1 and math.isclose(
            exact_resumed["time"], 1e-5)
        assert exact_resumed["status"] == "target-reached"
        selected = json.loads(exact_config.read_text())
        selected["defaults"]["implicit"] = {
            "minIterations": 3, "iterations": 3}
        selected["output"].update({
            "prefix": str(folder / "selected"),
            "implicit": {"checkpointInterval": 2, "visualizationInterval": 0},
            "checkpointSnapshots": [{"step": 1, "stage": 0, "iteration": 1},
                                    {"step": 1, "stage": 0, "iteration": 2}],
            "visualizationSnapshots": [{"step": 1, "stage": 0, "iteration": 2},
                                       {"step": 1, "stage": -1, "iteration": -1}],
        })
        selected_config = folder / "selected.json"
        selected_config.write_text(json.dumps(selected))
        run(selected_config)
        assert {path.name for path in folder.glob("selected-D0-S*.h5")} == {
            "selected-D0-S1_0_1.h5", "selected-D0-S1_0_2.h5"}
        assert {path.name for path in folder.glob("selected-D0-S*.vtkhdf")} == {
            "selected-D0-S1_0_2.vtkhdf", "selected-D0-S1_0_2_bnd.vtkhdf",
            "selected-D0-S1.vtkhdf", "selected-D0-S1_bnd.vtkhdf"}
        for iteration, kinds in ((1, ["checkpoint"]), (2, ["checkpoint", "volume", "boundary"])):
            manifest = json.loads(
                (folder / f"selected-D0-S1_0_{iteration}-manifest.json").read_text())
            assert (manifest["step"], manifest["stage"],
                    manifest["iteration"]) == (1, 0, iteration)
            assert manifest["restartScope"] == "latest_iterate"
            assert [artifact["kind"]
                    for artifact in manifest["artifacts"]] == kinds
        if args.np == 1:
            invalid = run(selected_config, "--check-config",
                          "-k", "/output/checkpointSnapshots/0/iteration",
                          "-v", "0", success=False)
            assert "output.checkpointSnapshots" in invalid
        # Exercise the same physical frontend with all-rank sharing followed by
        # disjoint rank groups. The existing single-domain files remain valid.
        multi = json.loads(config.read_text())
        multi["domains"] = [{"name": "left"}, {"name": "right"}]
        multi["time"]["method"] = "bdf2"
        multi["time"]["steps"] = 1
        multi["output"]["prefix"] = str(folder / "multi")
        multi["output"]["implicit"] = {"visualizationInterval": 1}
        multi_config = folder / "multi.json"
        multi_config.write_text(json.dumps(multi))
        run(multi_config)
        for i_domain in range(2):
            assert (folder / f"multi-D{i_domain}-final.vtkhdf").exists()
            internal = sorted(path for path in folder.glob(f"multi-D{i_domain}-S1_0_*.vtkhdf")
                              if not path.stem.endswith("_bnd"))
            assert internal
            assert all(path.with_name(path.stem + "-manifest.json").is_file()
                       for path in internal)
            assert all(path.with_name(path.stem + "_bnd.vtkhdf").is_file()
                       for path in internal)
            with (folder / f"multi-D{i_domain}-history.csv").open() as stream:
                assert len(list(csv.DictReader(stream))) == 2
        if args.np > 1:
            multi["domains"][0]["ranks"] = list(range(0, args.np, 2))
            multi["domains"][1]["ranks"] = list(range(1, args.np, 2))
        multi["output"]["prefix"] = str(folder / "multi_resumed")
        multi_config.write_text(json.dumps(multi))
        run(multi_config, "--restart", folder / "multi-final.h5")
        continued = json.loads(
            (folder / "multi_resumed-summary.json").read_text())
        assert continued["steps"] == 2 and math.isclose(
            continued["time"], 2e-5)
        assert continued["status"] == "target-reached"
        for i_domain in range(2):
            assert (
                folder / f"multi_resumed-D{i_domain}-final.vtkhdf").exists()
    print(
        f"Cauchy frontend np={args.np}: CLI, histories, output and single/multi-domain restart passed")


if __name__ == "__main__":
    main()
