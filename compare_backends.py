#!/usr/bin/env python3
"""Compare the ONNX backends against the PyTorch baseline on the repo assets.

For every backend, at the resolution of the source, this reports the average
Euclidean error of the keypoints compared to the baseline (original PyTorch
network with superpoint_v1.pth, on PyTorch's native GPU if there is one)
and how long inference takes. Backends that
are not installed or have no device are skipped.

  ./onnx_export.py          # writes SuperPoint.onnx
  ./compare_backends.py     # see --help for options

With --graph_postprocessing, the backends do the post-processing on their
device: the PyTorch backends with SuperPointFrontendGraph, the ONNX backends with
SuperPointPost.onnx (./onnx_export.py --postprocess). The baseline still
post-processes on the CPU, so the errors show the difference to the original.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import torch

from demo_superpoint import VideoStreamer
from demo_superpoint_onnx import (BACKENDS, BackendUnavailable, make_frontend,
                                  torch_device, torch_device_name)


def source_size(path):
    """Height and width of the source images, rounded down to multiples of 8."""
    if os.path.isdir(path):
        H, W = cv2.imread(sorted(glob.glob(os.path.join(path, '*.png')))[0], 0).shape
    else:
        cap = cv2.VideoCapture(path)
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    return H // 8 * 8, W // 8 * 8


def load_frames(path):
    """All frames of an image directory or video, read as in the demo."""
    vs = VideoStreamer(path, 0, *source_size(path), 1, '*.png')
    frames = []
    while True:
        img, ok = vs.next_frame()
        if not ok:
            return frames
        frames.append(img)


class TimedNet:
    """Wraps the network of a frontend and records how long each forward pass
    takes, so that one call of the frontend's run() gives both the network
    time and the time with post-processing."""

    def __init__(self, net):
        self.net = net
        self.times = []

    def forward(self, x):
        start = time.perf_counter()
        out = self.net.forward(x)
        self.times.append((time.perf_counter() - start) * 1e3)
        return out

    __call__ = forward


def run_timed(fe, frames):
    """Outputs of all frames, the time [s] of the first (warm-up) frame and
    the mean network and total times [ms] per frame."""
    timed_net = fe.net = TimedNet(fe.net)
    try:
        start = time.perf_counter()
        fe.run(frames[0])  # warm-up, e.g. compiling for the image size
        t_warmup = time.perf_counter() - start
        timed_net.times.clear()
        outputs, total = [], []
        for img in frames:
            start = time.perf_counter()
            outputs.append(fe.run(img))
            total.append((time.perf_counter() - start) * 1e3)
    finally:
        fe.net = timed_net.net
    return outputs, t_warmup, float(np.mean(timed_net.times)), float(np.mean(total))


def keypoint_errors(ref_pts, pts):
    """Euclidean distance [px] from each baseline keypoint to the nearest
    keypoint of the backend."""
    if ref_pts.shape[1] == 0:
        return np.zeros(0)
    if pts.shape[1] == 0:
        return np.full(ref_pts.shape[1], np.inf)
    d = np.linalg.norm(ref_pts[:2, :, None] - pts[:2, None, :], axis=0)
    return d.min(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--inputs', default='assets/icl_snippet,assets/nyu_snippet.mp4',
                        help='comma separated image directories or videos '
                             '(default: assets/icl_snippet,assets/nyu_snippet.mp4)')
    parser.add_argument('--backends', default=','.join(['torch-compile', *BACKENDS]),
                        help='comma separated backends (default: all)')
    parser.add_argument('--onnx_path', default='SuperPoint.onnx')
    parser.add_argument('--graph_postprocessing', action='store_true',
                        help='post-process on the device of each backend (see above)')
    parser.add_argument('--post_onnx_path', default='SuperPointPost.onnx',
                        help='ONNX model with post-processing for --graph_postprocessing '
                             '(default: SuperPointPost.onnx)')
    parser.add_argument('--no_io_binding', action='store_true',
                        help='run the ONNX Runtime sessions without IO binding')
    args = parser.parse_args()

    device = torch_device_name(torch_device())
    graph = args.graph_postprocessing
    backends = args.backends.split(',')
    if graph and 'torch' not in backends:
        backends.insert(0, 'torch')
    # the baseline "torch" with the original post-processing on the CPU first
    runs = [('torch', 'torch', False)] + [
        (f'{b} (graph)' if graph else b, b, graph) for b in backends if graph or b != 'torch']
    frontends, t_load, t_compile = {}, {}, {}
    for key, backend, graph_post in runs:
        start = time.perf_counter()
        try:
            frontends[key] = make_frontend(
                backend, args.post_onnx_path if graph_post else args.onnx_path,
                graph_postprocessing=graph_post, io_binding=not args.no_io_binding)
        except (BackendUnavailable, FileNotFoundError) as e:
            print(f'skipped {key}: {e}')
        t_load[key] = time.perf_counter() - start
    print(f'torch {torch.__version__} on {device}, '
          f'{torch.get_num_threads()} CPU threads'
          f'{", ONNX Runtime without IO binding" if args.no_io_binding else ""}')

    for path in args.inputs.split(','):
        frames = load_frames(path)
        H, W = frames[0].shape
        print(f'\n{path}: {len(frames)} frames of {H}x{W}, mean time per frame\n')
        print('| backend | keypoints | mean error [px] | load [s] | warm-up/compile [s] '
              '| network [ms] | + post-processing [ms] | speed-up |')
        print('|---|---:|---:|---:|---:|---:|---:|---:|')

        with torch.no_grad():
            reference = t_ref = None
            for backend, fe in list(frontends.items()):  # the baseline "torch" first
                try:
                    outputs, t_warmup, t_net, t_run = run_timed(fe, frames)
                except Exception as e:  # e.g. torch.compile failing on the first frame
                    if backend == 'torch':
                        raise
                    print(f'| {backend} | failed: {type(e).__name__}: {str(e).splitlines()[0][:200]} |')
                    del frontends[backend]
                    continue
                # the first frame the backend ever sees includes the compilation, which
                # later inputs of the same size reuse: report that one for every input
                t_compile.setdefault(backend, t_warmup)
                reference = reference or outputs  # the baseline runs first
                errors = np.concatenate([keypoint_errors(ref[0], out[0])
                                         for ref, out in zip(reference, outputs)])
                t_ref = t_ref or t_run
                name, _, suffix = backend.partition(' ')
                if name in ('torch', 'torch-compile', 'onnx2torch'):
                    name += f' [{device}]'
                label = f'{name} {suffix}'.strip()
                keypoints = np.mean([out[0].shape[1] for out in outputs])
                print(f'| {label} | {keypoints:.1f} | {errors.mean():.3f} | {t_load[backend]:.2f} '
                      f'| {t_compile[backend]:.2f} | {t_net:.1f} | {t_run:.1f} | {t_ref / t_run:.2f}x |')


if __name__ == '__main__':
    main()
