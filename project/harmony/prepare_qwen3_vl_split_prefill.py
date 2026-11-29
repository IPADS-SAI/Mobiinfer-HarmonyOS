"""Compile Qwen3-VL-2B stateless prefill segments from the existing MNN W4 model."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from kirin_omc_ports import read_f32_ports
from prepare_qwen_offline_vision import digest, write_json

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "transformers/llm/export/kirin_llm_offline"
HIDDEN, GROUP, HEAD_DIM, LAYERS, VOCAB = 2048, 64, 128, 28, 151936


class Source:
    def __init__(self, graph, weight):
        self.tensors = graph["tensorName"]
        self.ops = graph["oplists"]
        self.by_name = {op["name"]: op for op in self.ops}
        self.producer = {name: op for op in self.ops for name in self.names(op, "output")}
        self.weight = weight
        self.attentions = [i for i, op in enumerate(self.ops) if op["type"] == "Attention"]
        if len(self.attentions) != LAYERS or any(
                not self.ops[i]["main"]["kv_cache"] for i in self.attentions):
            raise ValueError("Expected 28 CPU attention operators with KV cache")
        self.pre = [self.one_norm(i, "input_layernorm") for i in range(LAYERS)]
        self.post = [self.one_norm(i, "post_attention_layernorm") for i in range(LAYERS)]
        self.q_norm = [self.one_norm(i, "q_norm") for i in range(LAYERS)]
        self.k_norm = [self.one_norm(i, "k_norm") for i in range(LAYERS)]
        self.residual = [self.names(op, "input")[0] for op in self.pre]
        self.residual[1:] = [self.names(self.producer[name], "input")[0] for name in self.residual[1:]]
        self.head_norm = self.by_name["/norm/Mul_1_output_0"]
        self.last_row = self.names(self.head_norm, "input")[0]
        self.residual.append(self.names(self.producer[self.last_row], "input")[0])
        self.deep = []
        for name in self.residual[1:4]:
            op = self.producer[name]
            sources = self.names(op, "input")
            candidates = [value for value in sources if self.producer[value]["type"] == "GatherV2"]
            if op["type"] != "BinaryOp" or len(candidates) != 1:
                raise ValueError("Unexpected DeepStack residual contract")
            self.deep.append(candidates[0])
        self.rope = ["/Gather_3_output_0", "/Gather_4_output_0"]

    def names(self, op, direction):
        return [self.tensors[i] for i in op.get(direction + "Indexes", [])]

    def one_norm(self, index, key):
        start = 0 if index == 0 else self.attentions[index - 1] + 1
        end = self.attentions[index]
        if key == "post_attention_layernorm":
            start, end = end + 1, self.attentions[index + 1] if index + 1 < LAYERS else len(self.ops)
        [result] = [op for op in self.ops[start:end]
                    if op["type"] == "LayerNorm" and op["name"].startswith("/" + key)]
        return result

    def norm(self, op, width):
        main = op["main"]
        start, gamma, beta = main["external"]
        if not main["useRMSNorm"] or gamma != 4 * width:
            raise ValueError("Unexpected RMSNorm " + op["name"])
        self.weight.seek(start)
        w = np.frombuffer(self.weight.read(gamma + beta), "<f4")
        if not np.all(w[width:] == 0):
            raise ValueError("Expected zero RMSNorm bias")
        return w[:width], main["epsilon"]

    def linear(self, name):
        main = self.by_name[name]["main"]
        rows, cols = (main["common"][key] for key in ("outputCount", "inputCount"))
        start, packed, alpha, bias, *_ = main["external"]
        q = main["quanParameter"]
        bits = 8 if name == "/lm/lm_head/Linear" else 4
        levels = 1 << bits
        per_row = cols * bits // 8
        dim_size = 4 if q.get("shapeInt32") else 2
        header = 2 + 2 * dim_size + levels
        groups = rows * (cols // GROUP)
        if (q["type"] != 1 or q["aMaxOrBits"] != bits or q["quantScale"] != 1 or bias or
                q["readType"] != groups or cols % GROUP or alpha != groups * 8 or
                packed != header + rows * per_row or q["aMin"] != 1):
            raise ValueError("Unexpected asymmetric MNN group64 matrix " + name)
        self.weight.seek(start)
        meta = self.weight.read(header)
        center = levels // 2
        if (meta[0] != 2 or meta[1 + 2 * dim_size] != levels % 256 or
                meta[-levels:] != bytes(range(256 - center, 256)) + bytes(range(center))):
            raise ValueError("Unexpected MNN IDST codebook")
        shape = tuple(np.frombuffer(meta[1:1 + 2 * dim_size], "<u" + str(dim_size)))
        if shape != (rows, cols):
            raise ValueError("Unexpected INT4 matrix shape")
        raw = np.frombuffer(self.weight.read(rows * per_row), np.uint8).reshape(rows, per_row)
        code = raw
        if bits == 4:
            code = np.empty((rows, cols), np.uint8)
            code[:, ::2] = raw >> 4
            code[:, 1::2] = raw & 15
        params = np.frombuffer(self.weight.read(alpha), "<f4").reshape(rows, -1, 2)
        if not np.all(np.isfinite(params)) or np.any(params[:, :, 1] <= 0):
            raise ValueError("Invalid INT4 parameters")
        offset, scale = params[:, :, 0], params[:, :, 1]
        if bits == 8:
            # The CPU package uses an 8-bit head. Requantize only the NPU
            # head on the original group boundaries. The CPU asset is unchanged.
            grouped = code.reshape(rows, -1, GROUP).astype(np.int16)
            minimum, maximum = grouped.min(axis=-1), grouped.max(axis=-1)
            span = np.maximum(maximum - minimum, 1).astype(np.float32) / 15
            indices = np.rint((grouped - minimum[..., None]) / span[..., None])
            code = indices.clip(0, 15).astype(np.uint8).reshape(rows, cols)
            offset = (minimum - 128) * scale + offset + 8 * span * scale
            scale = span * scale
        return code, offset, scale

    def plan(self, tile):
        def port(name, tensor, shape):
            return {"port": name, "tensor": tensor, "shape": shape}

        hidden = [1, -1, HIDDEN]
        stages = []
        for i in range(LAYERS + 2):
            inputs, outputs = [], []
            if i == LAYERS + 1:
                inputs.append(port("last_hidden", self.last_row, [1, 1, HIDDEN]))
                outputs.append(port("logits_out", "logits", [1, 1, VOCAB]))
            else:
                layer = max(0, i - 1)
                inputs.append(port("residual", self.residual[layer], hidden))
                if i:
                    inputs.append(port("attended", self.names(self.ops[self.attentions[layer]], "output")[0], hidden))
                    if layer < len(self.deep):
                        inputs.append(port("deep", self.deep[layer], [-1, HIDDEN]))
                    outputs.append(port("residual_out", self.residual[i], hidden))
                if i < LAYERS:
                    a = self.names(self.ops[self.attentions[i]], "input")
                    inputs.extend(port(name, tensor, [1, -1, 1, HEAD_DIM])
                                  for name, tensor in zip(("cosine", "sine"), self.rope))
                    outputs.extend(port(name, tensor, [1, -1, heads, HEAD_DIM])
                                   for name, tensor, heads in zip(("query", "key", "value"), a, (16, 8, 8)))
            stages.append({"name": f"stage_{i}", "tile": 1 if i == LAYERS + 1 else tile,
                           "inputs": inputs, "outputs": outputs})
        return stages


def shape(port, tile):
    return [1, 1, tile, int(np.prod([x for x in port["shape"] if x > 0]))]


class Graph:
    def __init__(self, source, stage, calibration=None, simulate=False):
        self.source, self.stage, self.calibration = source, stage, calibration
        self.simulate = simulate
        self.nodes, self.consts, self.quant = [], [], []
        self.tile = stage["tile"]
        self.linear_ports = {}

    def constant(self, value, dtype=np.float32):
        name = f"constant_{len(self.consts)}"
        self.consts.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(self, kind, *inputs, name=None, result=None, **attrs):
        result = result or f"tensor_{len(self.nodes)}"
        self.nodes.append(helper.make_node(kind, inputs, [result], name=name or result, **attrs))
        return result

    def reshape(self, x, dims, result=None):
        return self.op("Reshape", x, self.constant(dims, np.int64), result=result)

    def norm(self, x, norm, width):
        gamma, epsilon = self.source.norm(norm, width)
        # Scaling before squaring also protects the native FP16 path.
        if self.calibration is not None:
            peak = self.op("ReduceMax", self.op("Abs", x), axes=[-1], keepdims=1)
            scale = self.op("Max", peak, self.constant(1.0))
            x = self.op("Div", x, scale)
            eps = self.op("Div", self.op("Div", self.constant(epsilon), scale), scale)
        else:
            eps = self.constant(epsilon)
        variance = self.op("ReduceMean", self.op("Mul", x, x), axes=[-1], keepdims=1)
        return self.op("Mul", self.op("Div", x, self.op("Sqrt", self.op("Add", variance, eps))),
                       self.constant(gamma))

    def linear(self, x, name, key):
        codes, offset, scales = self.source.linear(name)
        oc, ic = codes.shape
        # A single outlier in layer 2's gated product can exceed 18,000.
        # Normalize each token before INT16 quantization to preserve the
        # ordinary rows, then restore the scale after the affine correction.
        row_scale = None
        if key == "layer_2_down_proj":
            row_scale = self.op("Max", self.op("ReduceMax", self.op("Abs", x), axes=[-1], keepdims=1),
                                self.constant(1.0))
            x = self.op("Div", x, row_scale)
        def symmetric():
            return (codes.reshape(oc, -1, GROUP).astype(np.float32) - 8) * scales[..., None]
        if self.calibration is None:
            weight = (symmetric() + offset[..., None]).reshape(oc, ic)
            out = self.op("MatMul", x, self.constant(weight.T.copy()), name=key)
            self.linear_ports[key] = (x, ic, out, oc)
            return self.op("Mul", out, row_scale) if row_scale else out

        # The DDK's symmetric UINT4 LUT consumes the original MNN nibbles.
        # The asymmetric affine term is exactly W_offset * sum(X per group).
        input_scale, output_scale = self.calibration[key]
        if self.simulate:
            weight = symmetric().reshape(oc, ic)
            packed = self.op("MatMul", self.simulate_int16(x, input_scale),
                             self.constant(weight.T.copy()), name=key)
            packed = self.simulate_int16(packed, output_scale)
        else:
            self.quant.append(quant_parameters(key, scales, input_scale, output_scale))
            packed = self.op("MatMul", x, self.constant(codes.T.copy()), name=key)
        grouped = self.reshape(x, [1, self.tile, ic // GROUP, GROUP])
        group_sums = self.op("ReduceSum", grouped, axes=[-1], keepdims=0)
        group_sums = self.reshape(group_sums, [1, 1, self.tile, ic // GROUP])
        correction = self.op("MatMul", group_sums, self.constant(offset.T.copy()))
        out = self.op("Add", packed, correction)
        return self.op("Mul", out, row_scale) if row_scale else out

    def simulate_int16(self, value, scale):
        scale = self.constant(scale)
        rounded = self.op("Round", self.op("Div", value, scale))
        return self.op("Mul", self.op("Clip", rounded, self.constant(-32768), self.constant(32767)), scale)

    def layer_linear(self, x, layer, family, op):
        return self.linear(x, f"/layers.{layer}/{family}/{op}/Linear", f"layer_{layer}_{op}")

    def rotate(self, x, cos, sin, heads):
        x = self.reshape(x, [1, self.tile, heads, HEAD_DIM])
        def half(start, end):
            return self.op("Slice", x, *(self.constant([value], np.int64) for value in (start, end, 3)))
        y = self.op("Concat", self.op("Neg", half(64, 128)), half(0, 64), axis=3)
        return self.op("Add", self.op("Mul", x, cos), self.op("Mul", y, sin))

    def build(self, index):
        if index == LAYERS + 1:
            x = self.norm("last_hidden", self.source.head_norm, HIDDEN)
            logits = self.linear(x, "/lm/lm_head/Linear", "head_projection")
            self.op("Identity", logits, result="logits_out")
        else:
            x = "residual"
            if index:
                l = index - 1
                x = self.op("Add", x, self.layer_linear("attended", l, "self_attn", "o_proj"))
                norm = self.norm(x, self.source.post[l], HIDDEN)
                gate = self.layer_linear(norm, l, "mlp", "gate_proj")
                up = self.layer_linear(norm, l, "mlp", "up_proj")
                product = self.op("Mul", self.op("Mul", gate, self.op("Sigmoid", gate)), up)
                x = self.op("Add", x, self.layer_linear(product, l, "mlp", "down_proj"),
                            result="residual_out" if l >= 3 else None)
                if l < 3:
                    x = self.op("Add", x, "deep", result="residual_out")
            if index < LAYERS:
                norm = self.norm(x, self.source.pre[index], HIDDEN)
                cos, sin = [self.reshape(name, [1, self.tile, 1, HEAD_DIM]) for name in ("cosine", "sine")]
                for letter, name, heads, norms in (("q", "query", 16, self.source.q_norm),
                                                   ("k", "key", 8, self.source.k_norm)):
                    x = self.layer_linear(norm, index, "self_attn", letter + "_proj")
                    x = self.reshape(x, [1, self.tile, heads, HEAD_DIM])
                    x = self.norm(x, norms[index], HEAD_DIM)
                    self.reshape(self.rotate(x, cos, sin, heads), [1, 1, self.tile, heads * HEAD_DIM], name)
                value = self.layer_linear(norm, index, "self_attn", "v_proj")
                self.op("Identity", value, result="value")
        def infos(direction):
            return [helper.make_tensor_value_info(p["port"], TensorProto.FLOAT, shape(p, self.tile))
                    for p in self.stage[direction]]
        graph = helper.make_graph(self.nodes, self.stage["name"], infos("inputs"), infos("outputs"), self.consts)
        return helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 12)])


def quant_parameters(name, scales, input_scale, output_scale):
    def param(dtype, scale, index=0, kind="Quantize", **extra):
        return {"index": index, "quantType": kind, "dataType": dtype,
                "scale": json.dumps(scale.reshape(-1).tolist()),
                "offset": json.dumps(np.zeros_like(scale).reshape(-1).tolist()), **extra}

    accumulation = scales * input_scale
    return {"name": name, "quant": {
        "input": [{"index": 0, "QuantParam": [param("INT16", np.asarray(input_scale))]},
                  {"index": 1, "QuantParam": [param("UINT4", scales, lutMode=True)]},
                  {"index": 2, "QuantParam": [param("INT32", accumulation.flatten()[:len(scales)])]}],
        "output": [{"index": 0, "QuantParam": [
            param("FLOAT", accumulation, kind="DeQuantize"),
            param("INT16", output_scale, index=1),
            param("FLOAT", output_scale, index=2, kind="AntiQuantize")]}],
        "quantInfoExt": f"version:2;group_number:{scales.shape[1]};group_size:{GROUP};"
                        "lut_table:-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7"}}


def save_onnx(model, path):
    for file in (path, path.with_suffix(".pb")):
        if file.exists():
            file.unlink()
    onnx.save(model, path, save_as_external_data=True, all_tensors_to_one_file=True,
              location=path.with_suffix(".pb").name, size_threshold=1024)


def export(args, source, stages):
    if not args.reference_only:
        sys.path.insert(0, str(args.ddk / "tools/tools_dopt/dopt_pytorch_py3"))
        from dopt.dopt_lm.do_opt import save_encrypt_file
    manifest_path = args.work / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"graphs": []}
    for index, stage in enumerate(stages):
        if args.stage is not None and index not in args.stage:
            continue
        if any(g["name"] == stage["name"] for g in manifest["graphs"]):
            continue
        folder = args.work / stage["name"]
        folder.mkdir(exist_ok=True)
        reference = Graph(source, stage)
        model = reference.build(index)
        save_onnx(model, folder / "reference.onnx")
        del model
        if args.reference_only:
            continue
        # Calibrated on real CPU stage inputs. Each layer has one activation
        # scale with headroom for quantization drift and unseen prompts.
        scales = calibrate(args.calibration, folder, stage, reference.linear_ports)
        native = Graph(source, stage, scales)
        graph_path = folder / "model.onnx"
        save_onnx(native.build(index), graph_path)
        params_path = folder / "quant_params_file"
        save_encrypt_file({"Version": "2.0", "ModelLightWeightParameter": native.quant}, str(params_path))
        record = {"name": stage["name"], "onnx": str(graph_path.relative_to(args.work)),
                  "onnx_sha256": digest(graph_path), "external_data_sha256": {"model.pb": digest(folder / "model.pb")},
                  "inputs": [{"name": p["port"], "shape": shape(p, stage["tile"])} for p in stage["inputs"]],
                  "quantization": {"parameters": str(params_path.relative_to(args.work)),
                                   "parameters_sha256": digest(params_path),
                                   "weight_bit": 4,
                                   "group_size": GROUP, "activation_bit": 16}}
        manifest["graphs"].append(record)
        write_json(manifest_path, manifest)


def simulate(args, source, stages):
    for index, stage in enumerate(stages):
        if args.stage is not None and index not in args.stage:
            continue
        folder = args.work / stage["name"]
        if (folder / "simulated.onnx").is_file():
            continue
        # Derive the calibration outputs without rebuilding the large constants.
        model = onnx.load(folder / "reference.onnx", load_external_data=False)
        dims = {v.name: v.dims for v in model.graph.initializer}
        ports = {}
        for node in model.graph.node:
            if node.op_type == "MatMul" and node.name.startswith(("layer_", "head_")):
                ic, oc = dims[node.input[1]]
                ports[node.name] = (node.input[0], ic, node.output[0], oc)
        scales = calibrate(args.calibration, folder, stage, ports)
        save_onnx(Graph(source, stage, scales, simulate=True).build(index), folder / "simulated.onnx")


def calibrate(samples, folder, stage, linears):
    import onnxruntime as ort
    reference = onnx.load(folder / "reference.onnx", load_external_data=False)
    ports = dict(pair for spec in linears.values() for pair in (spec[:2], spec[2:]))
    seen = {v.name for v in reference.graph.output}
    for name, width in ports.items():
        if name in seen:
            continue
        reference.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT,
                                                                     [1, 1, stage["tile"], width]))
    path = folder / "calibrate.onnx"
    onnx.save(reference, path)
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    maxima = {name: 0.0 for name in ports}
    inputs = stage["inputs"]
    tile = stage["tile"]
    for sample in samples:
        values = [np.fromfile(sample / stage["name"] / (p["port"] + ".bin"), "<f4")
                  .reshape(-1, shape(p, tile)[-1]) for p in inputs]
        if not values or any(len(v) != len(values[0]) for v in values):
            raise ValueError("Inconsistent calibration token count")
        for pos in range(0, len(values[0]), tile):
            feed = {}
            for port, matrix in zip(inputs, values):
                batch = np.zeros(shape(port, tile), dtype=np.float32)
                rows = matrix[pos:pos + tile]
                batch[0, 0, :len(rows)] = rows
                feed[port["port"]] = batch
            outputs = session.run(list(ports), feed)
            for key, value in zip(ports, outputs):
                maxima[key] = max(maxima[key], float(np.max(np.abs(value))))
    path.unlink()
    if not samples or any(not np.isfinite(v) or v <= 0 for v in maxima.values()):
        raise ValueError("Real CPU calibration samples are required for every linear")
    return {key: (maxima[x] * 2 / 32767, np.full(oc, maxima[y] * 4 / 32767, np.float32))
            for key, (x, _ic, y, oc) in linears.items()}


def compiled_outputs(onnx_path, omc_path, stage):
    inputs, outputs = read_f32_ports(omc_path)
    tile = stage["tile"]
    if inputs != {p["port"]: shape(p, tile) for p in stage["inputs"]}:
        raise ValueError(f"{omc_path}: compiled inputs differ from the stage plan")
    graph = onnx.load(onnx_path, load_external_data=False).graph
    if {p.name for p in graph.output} != {p["port"] for p in stage["outputs"]}:
        raise ValueError(f"{onnx_path}: exported outputs differ from the stage plan")
    producers = {name: node for node in graph.node for name in node.output}
    result = []
    for port in stage["outputs"]:
        name = port["port"]
        aliases = {name}
        node = producers.get(name)
        # DDK can remove an output Identity and export its producer name.
        # Follow only these exact ONNX edges; K and V have identical shapes.
        while node is not None and node.op_type == "Identity" and not node.domain:
            [name] = node.input
            if name in aliases:
                raise ValueError(f"{onnx_path}: cyclic output Identity at {name!r}")
            aliases.add(name)
            node = producers.get(name)
        matches = aliases.intersection(outputs)
        if len(matches) != 1:
            raise ValueError(f"{omc_path}: no unique compiled output for {port['port']!r}: {sorted(matches)}")
        [physical] = matches
        if outputs[physical] != shape(port, tile):
            raise ValueError(f"{omc_path}: compiled output shape differs for {physical!r}")
        result.append(dict(port, port=physical))
    if len(result) != len(outputs) or {port["port"] for port in result} != outputs.keys():
        raise ValueError(f"{omc_path}: unexpected or shared compiled output")
    return result


def package(args, stages, manifest):
    if args.output.exists():
        raise ValueError("Use a new output directory")
    by_name = {g["name"]: g for g in manifest["graphs"]}
    if len(by_name) != len(stages) or not all(by_name[s["name"]].get("pure_npu") for s in stages):
        raise ValueError("All 30 external-weight NPU stages must be compiled")
    def copy(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    packaged_stages = []
    for stage in stages:
        entry = by_name[stage["name"]]
        ports = [{"name": p["port"], "shape": shape(p, stage["tile"])} for p in stage["inputs"]]
        onnx_path, omc_path = (args.work / entry[key] for key in ("onnx", "omc"))
        if (entry["inputs"] != ports or digest(omc_path) != entry["omc_sha256"] or
                digest(onnx_path) != entry["compiled_onnx_sha256"] or
                entry["compiled_onnx_sha256"] != entry["onnx_sha256"]):
            raise ValueError("Invalid compiled graph or shape " + stage["name"])
        outputs = compiled_outputs(onnx_path, omc_path, stage)
        size = entry["omc_bytes"]
        for pair in entry["external_weights"]:
            if digest(args.work / pair["file"]) != pair["sha256"]:
                raise ValueError("Invalid external weight " + pair["file"])
            size += pair["bytes"]
        if size > (1 << 30):
            raise ValueError("One stage exceeds the 1 GiB file budget")
        packaged_stages.append(dict(stage, outputs=outputs,
                                    weights=[Path(pair["file"]).name for pair in entry["external_weights"]]))

    args.output.mkdir(parents=True)
    for item in args.base.iterdir():
        if item.name == "vision":
            shutil.copytree(item, args.output / item.name, copy_function=copy)
        elif item.suffix in (".mnn", ".weight", ".txt") or item.name in ("llm_config.json", "LICENSE"):
            copy(item, args.output / item.name)
        elif item.name in ("config_online.json", "config_online_ar.json", "config_cpu_ar.json"):
            shutil.copy2(item, args.output / item.name)
    prefill = args.output / "prefill"
    prefill.mkdir()
    for stage in packaged_stages:
        entry = by_name[stage["name"]]
        target = prefill / stage["name"]
        target.mkdir()
        copy(args.work / entry["omc"], target / "external.omc")
        for pair in entry["external_weights"]:
            src = args.work / pair["file"]
            copy(src, target / src.name)
    write_json(prefill / "config.json", {"format": "qwen3_vl_split_prefill_v1", "stages": packaged_stages})
    cfg = json.loads((args.base / "config_offline.json").read_text())
    cfg["offline_npu2"]["prefill_config"] = "prefill/config.json"
    write_json(args.output / "config.json", cfg)
    write_json(args.output / "config_cpu.json", json.loads((args.base / "config_cpu.json").read_text()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "dump", "work"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--ddk", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--compiler-work-dir", type=Path, default=Path("/temp/models/compiler_work"))
    p.add_argument("--calibration", type=Path, nargs="+", default=[])
    p.add_argument("--steps", default="plan,export,compile,package")
    p.add_argument("--stage", type=int, choices=range(30), action="append")
    p.add_argument("--compile-jobs", type=int, default=1)
    p.add_argument("--tile", type=int, choices=(32, 64, 128, 256, 512), default=256)
    p.add_argument("--reference-only", action="store_true")
    args = p.parse_args()
    steps = args.steps.split(",")
    if "package" in steps and args.output is None:
        p.error("Packaging requires --output")
    if ("compile" in steps or ("export" in steps and not args.reference_only)) and args.ddk is None:
        p.error("Native graph build requires --ddk")
    if ("simulate" in steps or ("export" in steps and not args.reference_only)) and not args.calibration:
        p.error("Provide CPU traces with --calibration")
    for key in ("base", "dump", "work", "ddk", "output", "compiler_work_dir"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
    args.work.mkdir(parents=True, exist_ok=True)
    dump_path = args.work / "source.json"
    if not dump_path.exists():
        subprocess.run([str(args.dump), str(args.base / "llm.mnn"), str(dump_path)], check=True)
    with (args.base / "llm.mnn.weight").open("rb") as weights:
        source = Source(json.loads(dump_path.read_text()), weights)
        stages = source.plan(args.tile)
        if "plan" in steps:
            write_json(args.work / "plan.json", stages)
        if "export" in steps:
            export(args, source, stages)
        if "simulate" in steps:
            simulate(args, source, stages)
    if "compile" in steps or "package" in steps:
        path = args.work / "manifest.json"
        manifest = json.loads(path.read_text())
        if "compile" in steps:
            sys.path.insert(0, str(TOOLS))
            from external_weights import compile_external
            def compile_one(record):
                compiled = dict(record)
                compile_external(SimpleNamespace(output=args.work, manifest={"graphs": [compiled]},
                    args=SimpleNamespace(ddk=args.ddk, platform="kirin9030", compiler_work_dir=args.compiler_work_dir),
                    save=lambda: None))
                return compiled
            with ThreadPoolExecutor(max_workers=args.compile_jobs) as pool:
                jobs = {pool.submit(compile_one, record): record for record in manifest["graphs"]
                        if args.stage is None or int(record["name"][6:]) in args.stage}
                for job in as_completed(jobs):
                    jobs[job].update(job.result())
                    write_json(path, manifest)
        if "package" in steps:
            package(args, stages, manifest)


if __name__ == "__main__":
    main()
