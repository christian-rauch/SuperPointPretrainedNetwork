#!/usr/bin/env python3
"""ONNX version of demo_superpoint.py.

Runs the exported SuperPoint.onnx (see onnx_export.py) on one of several
backends. The image loading, point post-processing (softmax, NMS, descriptor
sampling) and tracking are the original classes from demo_superpoint.py, so
only the network inference differs from the PyTorch demo.

SuperPointPost.onnx (onnx_export.py --postprocess) also contains the
post-processing, which then runs on the backend's device as well; it is the
export of SuperPointFrontendGraph in demo_superpoint.py, which then replaces
SuperPointFrontend. The demo recognises such a model by its outputs.

Backends (see ONNX.md for how to install each one):
  torch             baseline: original PyTorch network with superpoint_v1.pth
  torch-compile     the original network compiled with torch.compile
  onnx2torch        the ONNX model converted back to PyTorch with onnx2torch
                    (all three on PyTorch's native GPU if there is one: CUDA
                    on Nvidia, ROCm on AMD, XPU on Intel; otherwise the CPU)
  ort-cpu           ONNX Runtime, default CPU execution provider
  ort-openvino-cpu  ONNX Runtime, OpenVINO on the Intel CPU
  ort-openvino-gpu  ONNX Runtime, OpenVINO on the Intel GPU
  ort-cuda          ONNX Runtime, CUDA on an Nvidia GPU
  ort-tensorrt      ONNX Runtime, TensorRT on an Nvidia GPU
  ort-migraphx      ONNX Runtime, MIGraphX on an AMD GPU
  ort-webgpu        ONNX Runtime, WebGPU on any GPU with a Vulkan driver
"""
import argparse
import ctypes
import json
import os
import time

import cv2
import numpy as np
import torch

from demo_superpoint import (POST_OUTPUT_NAMES, PointTracker, SuperPointFrontend,
                             SuperPointFrontendGraph, SuperPointNet, VideoStreamer, myjet)


class BackendUnavailable(RuntimeError):
    """The package, driver or device that a backend needs is missing."""


class OnnxRuntimeNet:
    """Runs an ONNX Runtime session behind the interface of SuperPointNet:
    takes and returns CPU tensors.

    With io_binding, ONNX Runtime writes the outputs straight into arrays that
    are allocated once per image size, instead of into new arrays for every
    image. The returned tensors are then overwritten by the next call.
    """

    def __init__(self, session, io_binding=True):
        self.session = session
        self.providers = session.get_providers()
        self.output_names = [o.name for o in session.get_outputs()]
        self.metadata = session.get_modelmeta().custom_metadata_map
        self.io_binding = io_binding
        self._binding = None
        self._bound_shape = None
        self._outputs = {}  # input shape -> output arrays

    def forward(self, x):
        x = np.ascontiguousarray(x.detach().cpu().numpy())
        if self.io_binding:
            outputs = self._run_with_binding(x)
        else:
            outputs = self.session.run(None, {"image": x})
        return tuple(torch.from_numpy(o) for o in outputs)

    __call__ = forward

    def _run_with_binding(self, x):
        from onnxruntime import OrtValue
        if self._binding is None:
            self._binding = self.session.io_binding()
        binding = self._binding
        if x.shape not in self._outputs:
            # the output shapes of a new image size, from a normal run
            self._outputs[x.shape] = [np.empty_like(o) for o in self.session.run(None, {"image": x})]
        if x.shape != self._bound_shape:
            for name, array in zip(self.output_names, self._outputs[x.shape]):
                binding.bind_ortvalue_output(name, OrtValue.ortvalue_from_numpy(array))
            self._bound_shape = x.shape
        binding.bind_cpu_input("image", x)
        self.session.run_with_iobinding(binding)
        return self._outputs[x.shape]


def torch_device():
    """PyTorch's native GPU if the installed build supports one: CUDA on Nvidia
    and ROCm on AMD (both appear as "cuda"), XPU on Intel; otherwise the CPU."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')
    return torch.device('cpu')


def torch_device_name(device):
    """"cuda", "rocm", "xpu" or "cpu"."""
    if device.type == 'cuda' and torch.version.hip:
        return 'rocm'
    return device.type


class TorchDeviceNet:
    """Runs a PyTorch network on a device, taking and returning CPU tensors."""

    def __init__(self, net, device, compile=False):
        self.device = device
        self.net = net.to(device).eval()
        if compile:
            # compiled lazily on the first input, and again for each new image size
            self.net = torch.compile(self.net)

    def forward(self, x):
        # copying to the CPU also waits for the device to finish
        return tuple(o.cpu() for o in self.net(x.to(self.device)))

    __call__ = forward


def _full_fp32():
    # TF32 for convolutions is on by default for Ampere and newer; use full FP32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _import_ort():
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise BackendUnavailable("onnxruntime is not installed") from e
    return ort


def _check_session(session, provider):
    # ONNX Runtime silently falls back to the CPU if a provider fails to load
    if provider not in session.get_providers():
        raise BackendUnavailable(
            f"{provider} could not be initialised (missing driver or libraries?), "
            f"ONNX Runtime fell back to {session.get_providers()}")
    return OnnxRuntimeNet(session)


def _preload_nvidia_libraries(ort):
    """Load CUDA, cuDNN and TensorRT libraries installed with pip, which
    ONNX Runtime does not find on its own."""
    if hasattr(ort, "preload_dlls"):  # onnxruntime >= 1.21
        ort.preload_dlls()
    try:
        import tensorrt_libs  # pip install tensorrt-cu13-libs
    except ImportError:
        return
    lib_dir = os.path.dirname(tensorrt_libs.__file__)
    for lib in ["libnvinfer.so.10", "libnvinfer_plugin.so.10", "libnvonnxparser.so.10"]:
        path = os.path.join(lib_dir, lib)
        if os.path.exists(path):
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


def ort_net(onnx_path, provider, options=None, extra_providers=()):
    ort = _import_ort()
    if provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
        _preload_nvidia_libraries(ort)
    if provider not in ort.get_available_providers():
        raise BackendUnavailable(
            f"{provider} is not part of this onnxruntime installation "
            f"(available: {ort.get_available_providers()})")
    providers = [(provider, options or {}), *extra_providers]
    if provider != "CPUExecutionProvider":
        providers.append("CPUExecutionProvider")
    try:
        session = ort.InferenceSession(onnx_path, providers=providers)
    except Exception as e:
        raise BackendUnavailable(f"{provider} failed to create a session: {e}") from e
    return _check_session(session, provider)


_registered_plugins = set()


def plugin_net(onnx_path, plugin, device_filter=lambda d: True, options=None):
    """Run on an execution provider from a plugin package (onnxruntime >= 1.23),
    such as onnxruntime_ep_openvino or onnxruntime_ep_webgpu."""
    ort = _import_ort()
    ep_name = plugin.get_ep_name()
    if ep_name not in _registered_plugins:
        try:
            ort.register_execution_provider_library(ep_name, plugin.get_library_path())
        except Exception as e:
            raise BackendUnavailable(f"failed to register {ep_name}: {e}") from e
        _registered_plugins.add(ep_name)
    devices = [d for d in ort.get_ep_devices() if d.ep_name == ep_name and device_filter(d)]
    if not devices:
        raise BackendUnavailable(f"{ep_name} found no matching device")
    sess_options = ort.SessionOptions()
    sess_options.add_provider_for_devices(devices[:1], options or {})
    try:
        session = ort.InferenceSession(onnx_path, sess_options=sess_options)
    except Exception as e:
        raise BackendUnavailable(f"{ep_name} failed to create a session: {e}") from e
    return _check_session(session, ep_name)


def openvino_net(onnx_path, device):
    """OpenVINO on an Intel "CPU" or "GPU".

    Uses the OpenVINO plugin package (onnxruntime-ep-openvino) if it is
    installed, otherwise the legacy onnxruntime-openvino build.
    """
    # OpenVINO runs in FP16 on GPUs by default; use FP32 to match PyTorch
    options = {"load_config": json.dumps({device: {"INFERENCE_PRECISION_HINT": "f32"}})}
    try:
        import onnxruntime_ep_openvino as ov_plugin
    except ImportError:
        # legacy onnxruntime-openvino package with a built-in OpenVINO provider
        return ort_net(onnx_path, "OpenVINOExecutionProvider",
                       {"device_type": device, **options})
    return plugin_net(onnx_path, ov_plugin,
                      lambda d: d.ep_metadata.get("ov_device") == device, options)


def migraphx_net(onnx_path):
    """MIGraphX on an AMD GPU.

    Uses the MIGraphX plugin package (onnxruntime-ep-migraphx) if it is
    installed, otherwise the onnxruntime-migraphx build.
    """
    try:
        import onnxruntime_ep_migraphx as migraphx_plugin
    except ImportError:
        return ort_net(onnx_path, "MIGraphXExecutionProvider")
    return plugin_net(onnx_path, migraphx_plugin)


def webgpu_net(onnx_path):
    """WebGPU, which uses Vulkan on Linux, D3D12 on Windows and Metal on macOS."""
    try:
        import onnxruntime_ep_webgpu as webgpu_plugin
    except ImportError as e:
        raise BackendUnavailable("onnxruntime-ep-webgpu is not installed") from e
    return plugin_net(onnx_path, webgpu_plugin)


def _add_onnx2torch_reduce_l2_v18():
    """onnx2torch has no converter for ReduceL2 from opset 18 on, where the
    reduced axes became an input instead of an attribute. The exporter uses it
    for the descriptor normalisation, so register one for constant axes."""
    from onnx2torch.node_converters.reduce import OnnxReduceStaticAxes
    from onnx2torch.node_converters.registry import (
        OperationDescription, _CONVERTER_REGISTRY, add_converter)
    from onnx2torch.utils.common import OnnxMapping, OperationConverterResult, get_const_value

    if OperationDescription('', 'ReduceL2', 18) in _CONVERTER_REGISTRY:
        return

    @add_converter(operation_type='ReduceL2', version=18)
    def _(node, graph):
        if node.attributes.get('noop_with_empty_axes', 0):
            raise NotImplementedError('ReduceL2 with noop_with_empty_axes')
        axes = None
        if len(node.input_values) == 2 and node.input_values[1]:
            axes = get_const_value(node.input_values[1], graph).tolist()
        return OperationConverterResult(
            torch_module=OnnxReduceStaticAxes('ReduceL2', axes, node.attributes.get('keepdims', 1)),
            onnx_mapping=OnnxMapping(inputs=(node.input_values[0],), outputs=node.output_values),
        )


def onnx2torch_net(onnx_path):
    try:
        import onnx2torch
    except ImportError as e:
        raise BackendUnavailable("onnx2torch is not installed") from e
    _add_onnx2torch_reduce_l2_v18()
    _full_fp32()
    try:
        model = onnx2torch.convert(onnx_path)
    except NotImplementedError as e:  # e.g. for the model with post-processing
        raise BackendUnavailable(f"onnx2torch cannot convert {onnx_path}: {e}") from e
    return TorchDeviceNet(model, torch_device())


BACKENDS = {
    "onnx2torch": onnx2torch_net,
    "ort-cpu": lambda p: ort_net(p, "CPUExecutionProvider"),
    "ort-openvino-cpu": lambda p: openvino_net(p, "CPU"),
    "ort-openvino-gpu": lambda p: openvino_net(p, "GPU"),
    # TF32 is on by default for Ampere and newer; use full FP32 to match PyTorch
    "ort-cuda": lambda p: ort_net(p, "CUDAExecutionProvider", {"use_tf32": 0}),
    "ort-tensorrt": lambda p: ort_net(p, "TensorrtExecutionProvider",
                                      extra_providers=["CUDAExecutionProvider"]),
    "ort-migraphx": migraphx_net,
    "ort-webgpu": webgpu_net,
}


class SuperPointFrontendNet(SuperPointFrontend):
    """SuperPointFrontend with a given network, which takes and returns CPU tensors.

    Pre- and post-processing are inherited unchanged from SuperPointFrontend.
    """

    def __init__(self, net, nms_dist, conf_thresh, nn_thresh):
        # Same settings as SuperPointFrontend.__init__, which is not called
        # because it loads the PyTorch weights.
        self.name = 'SuperPoint'
        self.cuda = False  # the networks take and return CPU tensors
        self.nms_dist = nms_dist
        self.conf_thresh = conf_thresh
        self.nn_thresh = nn_thresh
        self.cell = 8
        self.border_remove = 4
        self.net = net

    def run(self, img):
        with torch.no_grad():
            return super().run(img)


class SuperPointFrontendGraphNet(SuperPointFrontendGraph):
    """SuperPointFrontendGraph with a given network that also does the
    post-processing, such as SuperPointPost.onnx, and takes and returns CPU
    tensors. run() is inherited and only applies the confidence threshold.
    The number of keypoints is fixed in the network, so it is not needed here.
    """

    def __init__(self, net, nms_dist, conf_thresh, nn_thresh):
        super().__init__(None, nms_dist, conf_thresh, nn_thresh)
        self.max_keypoints = None  # given by the network
        self.net = net

    def infer(self, x):
        return self.net(x)


def check_graph_settings(metadata, fe):
    """The NMS distance and border are fixed in a model with post-processing."""
    for key in ('nms_dist', 'border_remove'):
        if key in metadata and int(metadata[key]) != getattr(fe, key):
            raise ValueError(f'the model was exported with {key}={metadata[key]}, not '
                             f'{getattr(fe, key)}; export it again with '
                             f'./onnx_export.py --postprocess --{key} {getattr(fe, key)}')


def onnx_frontend(onnx_path, backend, nms_dist, conf_thresh, nn_thresh, io_binding=True):
    """Frontend for an ONNX model on an ONNX backend.

    A model exported with onnx_export.py --postprocess (recognised by its
    outputs) also does the post-processing: SuperPointFrontendGraphNet.
    Otherwise SuperPointFrontendNet, with the pre- and post-processing of
    SuperPointFrontend.
    """
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"{onnx_path} not found, create it with ./onnx_export.py")
    net = BACKENDS[backend](onnx_path)
    if isinstance(net, OnnxRuntimeNet):
        net.io_binding = io_binding
        output_names, metadata = net.output_names, net.metadata
    else:  # onnx2torch
        import onnx
        model = onnx.load(onnx_path)
        output_names = [o.name for o in model.graph.output]
        metadata = {p.key: p.value for p in model.metadata_props}
    if output_names != POST_OUTPUT_NAMES:
        return SuperPointFrontendNet(net, nms_dist, conf_thresh, nn_thresh)
    fe = SuperPointFrontendGraphNet(net, nms_dist, conf_thresh, nn_thresh)
    check_graph_settings(metadata, fe)
    return fe


def make_frontend(backend, onnx_path='SuperPoint.onnx', weights_path='superpoint_v1.pth',
                  nms_dist=4, conf_thresh=0.015, nn_thresh=0.7,
                  graph_postprocessing=False, max_keypoints=2048, io_binding=True):
    """Frontend for any backend, including the PyTorch baseline "torch".

    With graph_postprocessing, the PyTorch backends run SuperPointFrontendGraph;
    the ONNX backends do the post-processing in the graph if onnx_path is a
    model exported with it (onnx_export.py --postprocess).
    """
    if backend in ('torch', 'torch-compile'):
        device = torch_device()
        if backend == 'torch-compile':
            from torch.utils._triton import has_triton
            if not torch._dynamo.is_dynamo_supported():
                raise BackendUnavailable("torch.compile is not supported by this Python")
            if device.type != 'cpu' and not has_triton():
                raise BackendUnavailable(f"torch.compile on {device.type} needs Triton")
        _full_fp32()
        compile = backend == 'torch-compile'
        if graph_postprocessing:
            # forward() of SuperPointFrontendGraph is the network with post-processing
            graph = SuperPointFrontendGraph(weights_path, nms_dist, conf_thresh, nn_thresh,
                                            max_keypoints=max_keypoints)
            return SuperPointFrontendGraphNet(TorchDeviceNet(graph, device, compile),
                                              nms_dist, conf_thresh, nn_thresh)
        net = SuperPointNet()
        net.load_state_dict(torch.load(weights_path, map_location='cpu'))
        return SuperPointFrontendNet(TorchDeviceNet(net, device, compile),
                                     nms_dist, conf_thresh, nn_thresh)
    return onnx_frontend(onnx_path, backend, nms_dist, conf_thresh, nn_thresh, io_binding)


if __name__ == '__main__':

    # Parse command line arguments.
    parser = argparse.ArgumentParser(description='ONNX SuperPoint Demo.')
    parser.add_argument('input', type=str, default='',
        help='Image directory or movie file or "camera" (for webcam).')
    parser.add_argument('--onnx_path', type=str, default='SuperPoint.onnx',
        help='Path to the exported ONNX model (default: SuperPoint.onnx); '
             'SuperPointPost.onnx includes the post-processing.')
    parser.add_argument('--backend', type=str, default='ort-cpu',
        choices=sorted(BACKENDS),
        help='Inference backend (default: ort-cpu).')
    parser.add_argument('--img_glob', type=str, default='*.png',
        help='Glob match if directory of images is specified (default: \'*.png\').')
    parser.add_argument('--skip', type=int, default=1,
        help='Images to skip if input is movie or directory (default: 1).')
    parser.add_argument('--show_extra', action='store_true',
        help='Show extra debug outputs (default: False).')
    parser.add_argument('--H', type=int, default=120,
        help='Input image height (default: 120).')
    parser.add_argument('--W', type=int, default=160,
        help='Input image width (default:160).')
    parser.add_argument('--display_scale', type=int, default=2,
        help='Factor to scale output visualization (default: 2).')
    parser.add_argument('--min_length', type=int, default=2,
        help='Minimum length of point tracks (default: 2).')
    parser.add_argument('--max_length', type=int, default=5,
        help='Maximum length of point tracks (default: 5).')
    parser.add_argument('--nms_dist', type=int, default=4,
        help='Non Maximum Suppression (NMS) distance (default: 4).')
    parser.add_argument('--conf_thresh', type=float, default=0.015,
        help='Detector confidence threshold (default: 0.015).')
    parser.add_argument('--nn_thresh', type=float, default=0.7,
        help='Descriptor matching threshold (default: 0.7).')
    parser.add_argument('--camid', type=int, default=0,
        help='OpenCV webcam video capture ID, usually 0 or 1 (default: 0).')
    parser.add_argument('--waitkey', type=int, default=1,
        help='OpenCV waitkey time in ms (default: 1).')
    parser.add_argument('--no_display', action='store_true',
        help='Do not display images to screen. Useful if running remotely (default: False).')
    parser.add_argument('--write', action='store_true',
        help='Save output frames to a directory (default: False)')
    parser.add_argument('--write_dir', type=str, default='tracker_outputs/',
        help='Directory where to write output frames (default: tracker_outputs/).')
    opt = parser.parse_args()
    print(opt)

    # This class helps load input images from different sources.
    vs = VideoStreamer(opt.input, opt.camid, opt.H, opt.W, opt.skip, opt.img_glob)

    print('==> Loading ONNX network.')
    # This class runs the SuperPoint network and processes its outputs.
    fe = onnx_frontend(onnx_path=opt.onnx_path,
                       backend=opt.backend,
                       nms_dist=opt.nms_dist,
                       conf_thresh=opt.conf_thresh,
                       nn_thresh=opt.nn_thresh)
    print('==> Successfully loaded ONNX network on %s.' % opt.backend)

    # This class helps merge consecutive point matches into tracks.
    tracker = PointTracker(opt.max_length, nn_thresh=fe.nn_thresh)

    # Create a window to display the demo.
    if not opt.no_display:
        win = 'SuperPoint Tracker'
        cv2.namedWindow(win)
    else:
        print('Skipping visualization, will not show a GUI.')

    # Font parameters for visualizaton.
    font = cv2.FONT_HERSHEY_DUPLEX
    font_clr = (255, 255, 255)
    font_pt = (4, 12)
    font_sc = 0.4

    # Create output directory if desired.
    if opt.write:
        print('==> Will write outputs to %s' % opt.write_dir)
        if not os.path.exists(opt.write_dir):
            os.makedirs(opt.write_dir)

    print('==> Running Demo.')
    while True:

        start = time.time()

        # Get a new image.
        img, status = vs.next_frame()
        if status is False:
            break

        # Get points and descriptors.
        start1 = time.time()
        pts, desc, heatmap = fe.run(img)
        end1 = time.time()

        # Add points and descriptors to the tracker.
        tracker.update(pts, desc)

        # Get tracks for points which were match successfully across all frames.
        tracks = tracker.get_tracks(opt.min_length)

        # Primary output - Show point tracks overlayed on top of input image.
        out1 = (np.dstack((img, img, img)) * 255.).astype('uint8')
        tracks[:, 1] /= float(fe.nn_thresh)  # Normalize track scores to [0,1].
        tracker.draw_tracks(out1, tracks)
        if opt.show_extra:
            cv2.putText(out1, 'Point Tracks', font_pt, font, font_sc, font_clr, lineType=16)

        # Extra output -- Show current point detections.
        out2 = (np.dstack((img, img, img)) * 255.).astype('uint8')
        for pt in pts.T:
            pt1 = (int(round(pt[0])), int(round(pt[1])))
            cv2.circle(out2, pt1, 1, (0, 255, 0), -1, lineType=16)
        cv2.putText(out2, 'Raw Point Detections', font_pt, font, font_sc, font_clr, lineType=16)

        # Extra output -- Show the point confidence heatmap.
        if heatmap is not None:
            min_conf = 0.001
            heatmap[heatmap < min_conf] = min_conf
            heatmap = -np.log(heatmap)
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + .00001)
            out3 = myjet[np.round(np.clip(heatmap*10, 0, 9)).astype('int'), :]
            out3 = (out3*255).astype('uint8')
        else:
            out3 = np.zeros_like(out2)
        cv2.putText(out3, 'Raw Point Confidences', font_pt, font, font_sc, font_clr, lineType=16)

        # Resize final output.
        if opt.show_extra:
            out = np.hstack((out1, out2, out3))
            out = cv2.resize(out, (3*opt.display_scale*opt.W, opt.display_scale*opt.H))
        else:
            out = cv2.resize(out1, (opt.display_scale*opt.W, opt.display_scale*opt.H))

        # Display visualization image to screen.
        if not opt.no_display:
            cv2.imshow(win, out)
            key = cv2.waitKey(opt.waitkey) & 0xFF
            if key == ord('q'):
                print('Quitting, \'q\' pressed.')
                break

        # Optionally write images to disk.
        if opt.write:
            out_file = os.path.join(opt.write_dir, 'frame_%05d.png' % vs.i)
            print('Writing image to %s' % out_file)
            cv2.imwrite(out_file, out)

        end = time.time()
        net_t = (1. / float(end1 - start))
        total_t = (1. / float(end - start))
        if opt.show_extra:
            print('Processed image %d (net+post_process: %.2f FPS, total: %.2f FPS).'
                  % (vs.i, net_t, total_t))

    # Close any remaining windows.
    cv2.destroyAllWindows()

    print('==> Finshed Demo.')
