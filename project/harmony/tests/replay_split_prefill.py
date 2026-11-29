"""Exercise the packaged prefill adapter against live ORT reference stages."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_qwen3_vl_split_prefill import compiled_outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("driver", "model", "work", "image", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--kind", choices=("reference", "simulated"), default="simulated")
    parser.add_argument("--max-layer-relative-l2", type=float, default=0.02)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    package = args.model / "prefill/config.json"
    stages = {s["name"]: s for s in json.loads(package.read_text())["stages"]}
    plan = json.loads((args.work / "plan.json").read_text())
    reference_ports = {}
    for stage in plan:
        name = stage["name"]
        descriptors = compiled_outputs(args.work / name / "model.onnx",
                                       package.parent / name / "external.omc", stage)
        if stages[name]["inputs"] != stage["inputs"] or stages[name]["outputs"] != descriptors:
            raise ValueError(f"{name}: packaged ports differ from the compiled graph")
        reference_ports[name] = {p["tensor"]: p["port"] for p in stage["outputs"]}
    req_r, req_w = os.pipe()
    reply_r, reply_w = os.pipe()
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    options.log_severity_level = 3
    last, session = None, None
    metrics = {}
    with (args.output / "run.log").open("w", encoding="utf-8") as log, subprocess.Popen([
            "stdbuf", "-oL", str(args.driver.resolve()), str(args.model / "config_cpu.json"),
            str(args.work / "plan.json"), str(args.output), str(args.image), str(package),
            str(req_w), str(reply_r), str(args.output)], pass_fds=(req_w, reply_r), stdout=log,
            stderr=subprocess.STDOUT) as process:
        os.close(req_w)
        os.close(reply_r)
        with os.fdopen(req_r) as request, os.fdopen(reply_w, "w", buffering=1) as reply:
            try:
                for line in request:
                    stage = stages[line.strip().removeprefix("prefill_")]
                    if stage["name"] != last:
                        session = None
                        session = ort.InferenceSession(str(args.work / stage["name"] / (args.kind + ".onnx")),
                                                       options, providers=["CPUExecutionProvider"])
                        last = stage["name"]
                    input_shapes = {p.name: p.shape for p in session.get_inputs()}
                    feeds = {p["port"]: np.fromfile(args.output / f"input_{i}.bin", "<f4")
                             .reshape(input_shapes[p["port"]]) for i, p in enumerate(stage["inputs"])}
                    names = [reference_ports[last][p["tensor"]] for p in stage["outputs"]]
                    results = session.run(names, feeds)
                    if args.kind == "simulated" and last not in metrics:
                        reference = ort.InferenceSession(str(args.work / last / "reference.onnx"), options,
                                                         providers=["CPUExecutionProvider"])
                        diffs = []
                        for expected, actual in zip(reference.run(names, feeds), results):
                            error = np.linalg.norm((actual - expected).reshape(-1))
                            base = np.linalg.norm(expected.reshape(-1))
                            diffs.append(float(error / max(base, 1e-12)))
                        metrics[last] = dict(zip(names, diffs))
                        del reference
                    for i, value in enumerate(results):
                        value.astype("<f4", copy=False).tofile(args.output / f"output_{i}.bin")
                    reply.write("ok\n")
            except Exception:
                process.kill()
                raise
        if process.wait() != 0:
            raise RuntimeError("Prefill replay failed. See " + str(args.output / "run.log"))
    (args.output / "layer_errors.json").write_text(json.dumps(metrics, indent=2) + "\n")
    outliers = [(stage, port, error) for stage, ports in metrics.items() for port, error in ports.items()
                if not np.isfinite(error) or error > args.max_layer_relative_l2]
    if outliers:
        raise RuntimeError(f"Layer output error exceeds gate: {outliers}")


if __name__ == "__main__":
    main()
