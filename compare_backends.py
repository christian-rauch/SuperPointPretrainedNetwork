#!/usr/bin/env python3
"""Compare the ONNX backends against the PyTorch baseline on the repo assets.

For every backend, at the resolution of the source, this reports the average
Euclidean error of the keypoints compared to the baseline (original PyTorch
network with superpoint_v1.pth, on PyTorch's native GPU if there is one)
and how long inference takes. Backends that
are not installed or have no device are skipped.

  ./onnx_export.py          # writes SuperPoint.onnx
  ./compare_backends.py     # see --help for options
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
    takes, so that one call of SuperPointFrontend.run gives both the network
    time and the time with post-processing."""

    def __init__(self, net):
        self.net = net
        self.times = []

    def forward(self, x):
        start = time.perf_counter()
        out = self.net.forward(x)
        self.times.append((time.perf_counter() - start) * 1e3)
        return out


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
    args = parser.parse_args()

    device = torch_device_name(torch_device())
    frontends, t_load, t_compile = {}, {}, {}
    for backend in ['torch', *args.backends.split(',')]:
        start = time.perf_counter()
        try:
            frontends[backend] = make_frontend(backend, args.onnx_path)
        except BackendUnavailable as e:
            print(f'skipped {backend}: {e}')
        t_load[backend] = time.perf_counter() - start
    print(f'torch {torch.__version__} on {device}, '
          f'{torch.get_num_threads()} CPU threads')

    for path in args.inputs.split(','):
        frames = load_frames(path)
        H, W = frames[0].shape
        print(f'\n{path}: {len(frames)} frames of {H}x{W}, mean time per frame\n')
        print('| backend | mean error [px] | load [s] | warm-up/compile [s] | network [ms] '
              '| + post-processing [ms] | speed-up |')
        print('|---|---:|---:|---:|---:|---:|---:|')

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
                label = f'{backend} [{device}]' if backend in ('torch', 'torch-compile', 'onnx2torch') else backend
                print(f'| {label} | {errors.mean():.3f} | {t_load[backend]:.2f} '
                      f'| {t_compile[backend]:.2f} | {t_net:.1f} | {t_run:.1f} | {t_ref / t_run:.2f}x |')


if __name__ == '__main__':
    main()
