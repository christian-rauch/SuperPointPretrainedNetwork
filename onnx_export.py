#!/usr/bin/env python3
import argparse
import time

import numpy as np
import torch
from torch.export import Dim
from demo_superpoint import SuperPointNet


def time_ms(fn, x, warmup=5, runs=50):
    for _ in range(warmup):
        fn(x)
    t = []
    for _ in range(runs):
        start = time.perf_counter()
        fn(x)
        t.append((time.perf_counter() - start) * 1e3)
    return np.median(t)


def verify(net, device, onnx_path):
    """Compare outputs and inference time of PyTorch and ONNX Runtime."""
    import onnxruntime as ort

    providers = ["CPUExecutionProvider"]
    if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")
    session = ort.InferenceSession(onnx_path, providers=providers)
    print(f"PyTorch on {device}, ONNX Runtime with {session.get_providers()[0]}")

    def run_torch(x):
        with torch.no_grad():
            out = net(x)
        if device == "cuda":
            torch.cuda.synchronize()
        return out

    def run_onnx(x):
        return session.run(None, {"image": x})

    # different sizes than the export example, to check the dynamic input
    for shape in [(1, 1, 480, 640), (1, 1, 240, 320), (4, 1, 120, 160)]:
        x = torch.rand(*shape, device=device)
        x_np = x.cpu().numpy()

        for e, a in zip(run_torch(x), run_onnx(x_np)):
            torch.testing.assert_close(torch.from_numpy(a), e.cpu(), atol=1e-4, rtol=1e-4)

        t_torch = time_ms(run_torch, x)
        t_onnx = time_ms(run_onnx, x_np)
        print(f"{shape}: outputs match, PyTorch {t_torch:.2f} ms, ONNX {t_onnx:.2f} ms")


parser = argparse.ArgumentParser(description="Export SuperPointNet to ONNX.")
parser.add_argument("--verify", action="store_true",
                    help="compare outputs and inference time with ONNX Runtime "
                         "(requires onnxruntime)")
args = parser.parse_args()

# use the GPU if there is one, otherwise the CPU
device = "cuda" if torch.cuda.is_available() else "cpu"

example = torch.rand(1, 1, 480, 640, device=device)

net = SuperPointNet().to(device)
net.load_state_dict(torch.load("superpoint_v1.pth", map_location=device))
net.eval()

# dynamic batch size, height and width; H and W must be multiples of 8
# because the encoder pools three times by 2
onnx_program = torch.onnx.export(
    net, (example,), dynamo=True,
    input_names=["image"], output_names=["semi", "desc"],
    dynamic_shapes=({0: Dim("N"), 2: 8 * Dim("Hc"), 3: 8 * Dim("Wc")},),
    external_data=False,
)
assert onnx_program is not None
onnx_program.save("SuperPoint.onnx")

if args.verify:
    verify(net, device, "SuperPoint.onnx")
