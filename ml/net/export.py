"""Writes a trained network as ONNX for an NPU, and checks what each precision costs.

    python -m net.export runs/net/load.pt        # -> runs/net/load.onnx and load_int8.onnx
    python -m net.export runs/net/load.pt --bench NPU   # time it on an OpenVINO device (needs `openvino`)

The graph has one fixed shape, [1, features, 2048], so an NPU compiler can plan
it ahead. NPUs run it as fp16 (converted when the model is loaded) or int8.
"""
import argparse
import os
import time

import numpy as np
import torch

from . import evaluate, features, model
from .train import dataset

ALLOWED = {"Conv", "Relu", "AveragePool", "Resize", "Concat", "Clip", "Sub", "Add", "Mul", "Div", "Slice", "Identity"}


def to_onnx(net, path):
    import onnx
    torch.onnx.export(net, (torch.zeros(1, features.N_FEATURES, model.WINDOW),), path, input_names=["features"], output_names=["travel"],
                      opset_version=17, dynamo=False)
    m = onnx.load(path)
    m.graph.doc_string = "in: " + ",".join(features.NAMES) + "; out: front m, rear m, log sigma front, log sigma rear; 200 Hz"
    onnx.save(m, path)
    ops = {n.op_type for n in m.graph.node}
    return ops - {"Constant"}


def to_int8(path, windows, out):
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"features": w[None]} for w in windows])

        def get_next(self):
            return next(self.it, None)

    quant_pre_process(path, out + ".tmp")
    # the first scaling of raw features and the last step to metres stay in float: one scale cannot hold both ends
    quantize_static(out + ".tmp", out, Reader(), quant_format=QuantFormat.QDQ, per_channel=True, weight_type=QuantType.QInt8,
                    activation_type=QuantType.QUInt8, op_types_to_quantize=["Conv", "Relu", "Concat", "Resize", "MaxPool"],
                    calibrate_method=CalibrationMethod.Percentile, extra_options={"CalibPercentile": 99.99})
    os.remove(out + ".tmp")


def bench(path, device, runs=200):
    """Median milliseconds for one 10.24 s window on an OpenVINO device."""
    import openvino as ov
    core = ov.Core()
    print("devices:", {d: core.get_property(d, "FULL_DEVICE_NAME") for d in core.available_devices})
    compiled = core.compile_model(path, device, {"PERFORMANCE_HINT": "LATENCY"})
    x = np.random.default_rng(0).standard_normal((1, features.N_FEATURES, model.WINDOW)).astype(np.float32)
    ms = []
    for _ in range(runs):
        t = time.perf_counter()
        y = compiled([x])[0]
        ms.append(1e3 * (time.perf_counter() - t))
    print(f"{os.path.basename(path)} on {device}: median {np.median(ms):.2f} ms, 95 % {np.percentile(ms, 95):.2f} ms for 10.24 s of riding")
    return np.median(ms), x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("--bench", metavar="DEVICE", help="CPU, GPU or NPU")
    a = ap.parse_args()
    import onnxruntime as ort
    net = evaluate.load_net(a.net)
    fp, q8 = a.net[:-3] + ".onnx", a.net[:-3] + "_int8.onnx"
    ops = to_onnx(net, fp)
    print("operators:", sorted(ops), "" if ops <= ALLOWED else f"UNEXPECTED {sorted(ops - ALLOWED)}")
    x, y = dataset(40, 0.7, 4, first_seed=30_000_000)
    x, y = x[:, :, 3000:3000 + model.WINDOW], y[:, :, 3000:3000 + model.WINDOW]
    to_int8(fp, x[:24].numpy(), q8)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    with torch.no_grad():
        outs = {"torch fp32": net(x[24:]).numpy(), "torch fp16": net.half()(x[24:].half()).float().numpy()}
    for name, p in (("onnx fp32", fp), ("onnx int8", q8)):
        s = ort.InferenceSession(p, opt, providers=["CPUExecutionProvider"])
        t = time.perf_counter()
        outs[name] = np.concatenate([s.run(None, {"features": w[None]})[0] for w in x[24:].numpy()])
        print(f"{name}: {os.path.getsize(p) / 1e6:.2f} MB, {1e3 * (time.perf_counter() - t) / 16:.1f} ms per 10.24 s window on one CPU thread")
    ref = outs["torch fp32"]
    for name, o in outs.items():
        rms = lambda v: 1e3 * np.sqrt((v**2).mean((0, 2)))
        print(f"{name:11s} against truth {rms(o[:, :2] - y[24:].numpy()).round(2)} mm, against fp32 {rms(o[:, :2] - ref[:, :2]).round(3)} mm")
    if a.bench:
        bench(fp, a.bench)


if __name__ == "__main__":
    main()
