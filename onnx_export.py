#!/usr/bin/env python3
import argparse
import time

import numpy as np
import torch
from torch.export import Dim
from demo_superpoint import POST_OUTPUT_NAMES, SuperPointFrontendGraph, SuperPointNet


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


def verify_post(post, device, onnx_path, conf_thresh=0.015):
    """Compare outputs and inference time of PyTorch and ONNX Runtime for the
    model with post-processing, and the keypoints with SuperPointFrontend.run."""
    import onnxruntime as ort
    from demo_superpoint import SuperPointFrontend

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    print(f"PyTorch on {device}, ONNX Runtime with {session.get_providers()[0]}")
    fe = SuperPointFrontend("superpoint_v1.pth", post.nms_dist, conf_thresh, 0.7, cuda=False)
    fe.border_remove = post.border_remove

    def run_torch(x):
        with torch.no_grad():
            out = post(x)
        if device == "cuda":
            torch.cuda.synchronize()
        return out

    def run_onnx(x):
        return session.run(None, {"image": x})

    # a smooth random image has more realistic keypoints than noise
    for H, W in [(480, 640), (240, 320)]:
        img = torch.nn.functional.interpolate(torch.rand(1, 1, H // 8, W // 8), (H, W),
                                              mode="bilinear").numpy()
        x = torch.from_numpy(img).to(device)
        (k, s, d), (ko, so, do) = run_torch(x), run_onnx(img)
        n = int((so[0] >= conf_thresh).sum())
        k, s, d = k[0, :n].cpu().numpy(), s[0, :n].cpu().numpy(), d[0, :, :n].cpu().numpy()
        # keypoints with equal scores may come in a different order
        i, io = np.lexsort(k.T), np.lexsort(ko[0, :n].T)
        np.testing.assert_array_equal(ko[0, io], k[i])
        np.testing.assert_allclose(so[0, io], s[i], atol=1e-5)
        np.testing.assert_allclose(do[0][:, io], d[:, i], atol=1e-4)
        pts, desc, _ = fe.run(img[0, 0])
        # the max-pooling NMS approximates the greedy NMS of SuperPointFrontend.run
        ref = set(map(tuple, pts[:2].T.astype(int)))
        common = len(ref & set(map(tuple, ko[0, :n].astype(int))))
        print(f"{(1, 1, H, W)}: outputs match; {n} keypoints, SuperPointFrontend.run "
              f"{pts.shape[1]}, {common} in common; "
              f"PyTorch {time_ms(run_torch, x):.2f} ms, ONNX {time_ms(run_onnx, img):.2f} ms")


parser = argparse.ArgumentParser(description="Export SuperPointNet to ONNX.")
parser.add_argument("--verify", action="store_true",
                    help="compare outputs and inference time with ONNX Runtime "
                         "(requires onnxruntime)")
parser.add_argument("--postprocess", action="store_true",
                    help="include the post-processing (NMS, top-k keypoints, descriptor "
                         "sampling) in the graph, see SuperPointFrontendGraph in demo_superpoint.py, and write "
                         "SuperPointPost.onnx instead of SuperPoint.onnx")
parser.add_argument("--nms_dist", type=int, default=4,
                    help="with --postprocess: NMS distance (default: 4)")
parser.add_argument("--border_remove", type=int, default=4,
                    help="with --postprocess: border without keypoints [px] (default: 4)")
parser.add_argument("--max_keypoints", type=int, default=2048,
                    help="with --postprocess: number of keypoints the model returns "
                         "(default: 2048)")
args = parser.parse_args()

# use the GPU if there is one, otherwise the CPU
device = "cuda" if torch.cuda.is_available() else "cpu"

# a batch of 2: PyTorch fixes dimensions of size 1 of the example in the graph
example = torch.rand(2, 1, 480, 640, device=device)

if args.postprocess:
    # forward() of SuperPointFrontendGraph is the network with post-processing;
    # the confidence and matching thresholds are not part of it
    model = SuperPointFrontendGraph("superpoint_v1.pth", args.nms_dist, conf_thresh=0.015,
                                    nn_thresh=0.7, cuda=device == "cuda",
                                    max_keypoints=args.max_keypoints)
    model.border_remove = args.border_remove
    onnx_path, output_names = "SuperPointPost.onnx", POST_OUTPUT_NAMES
else:
    model = SuperPointNet().to(device)
    model.load_state_dict(torch.load("superpoint_v1.pth", map_location=device))
    model.eval()
    onnx_path, output_names = "SuperPoint.onnx", ["semi", "desc"]

# dynamic batch size, height and width; H and W must be multiples of 8
# because the encoder pools three times by 2
onnx_program = torch.onnx.export(
    model, (example,), dynamo=True,
    input_names=["image"], output_names=output_names,
    dynamic_shapes=({0: Dim("N"), 2: 8 * Dim("Hc"), 3: 8 * Dim("Wc")},),
    external_data=False,
)
assert onnx_program is not None
if args.postprocess:
    # the settings fixed in the graph, for the demo to check against its options
    for key in ("nms_dist", "border_remove", "max_keypoints"):
        onnx_program.model.metadata_props[key] = str(getattr(model, key))
onnx_program.save(onnx_path)
print(f"wrote {onnx_path}")

if args.verify:
    if args.postprocess:
        verify_post(model, device, onnx_path)
    else:
        verify(model, device, onnx_path)
