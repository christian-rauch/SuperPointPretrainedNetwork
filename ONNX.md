# SuperPoint with ONNX

These scripts export SuperPoint to ONNX and run it with several inference backends, on the CPU and on Intel, Nvidia and AMD GPUs.

| File | Purpose |
|---|---|
| `onnx_export.py` | Exports `superpoint_v1.pth` to `SuperPoint.onnx`. Batch size, height and width are dynamic; height and width must be multiples of 8. With `--postprocess`, it exports `SuperPointPost.onnx` instead, which also contains the post-processing (see [Post-processing in the graph](#post-processing-in-the-graph)). |
| `demo_superpoint_onnx.py` | The demo from `demo_superpoint.py` with the ONNX model. It takes the same input options, including webcam, video and image folder, and shows the same visualisation. |
| `compare_backends.py` | Runs every installed backend on the bundled assets. It reports keypoint differences from the PyTorch baseline and the inference time. |

`demo_superpoint_onnx.py` reuses the image loading, post-processing (softmax, NMS, descriptor sampling) and tracking of `demo_superpoint.py`. Only the network inference is different, so keep both files together. With `SuperPointPost.onnx`, the post-processing runs in the model instead.

## Quick start

```sh
pip install torch opencv-python onnx onnxscript onnxruntime
./onnx_export.py                                   # writes SuperPoint.onnx
./demo_superpoint_onnx.py assets/icl_snippet/      # ONNX Runtime on the CPU
./demo_superpoint_onnx.py camera --camid=0 --backend ort-openvino-gpu
./compare_backends.py                              # compare all installed backends
```

`onnx_export.py --verify` also compares the exported model with PyTorch in ONNX Runtime.

With the post-processing in the model, which is faster on GPUs:

```sh
./onnx_export.py --postprocess                     # writes SuperPointPost.onnx
./demo_superpoint_onnx.py assets/icl_snippet/ --onnx_path SuperPointPost.onnx --backend ort-webgpu
./compare_backends.py --graph_postprocessing
```

## Backends

Choose a backend with `--backend`. `compare_backends.py` tries them all.

| Backend | Runs on | Packages |
|---|---|---|
| `torch` | PyTorch with `superpoint_v1.pth` (the baseline, `compare_backends.py` only), on PyTorch's native GPU | `torch` |
| `torch-compile` | PyTorch with `superpoint_v1.pth` compiled with `torch.compile`, on PyTorch's native GPU (`compare_backends.py` only) | `torch` (with Triton on GPUs) |
| `onnx2torch` | PyTorch with the ONNX model converted by onnx2torch, on PyTorch's native GPU | `onnx2torch` |
| `ort-cpu` | ONNX Runtime, CPU | `onnxruntime` |
| `ort-openvino-cpu` | ONNX Runtime with OpenVINO, Intel CPU | `onnxruntime` + `onnxruntime-ep-openvino` |
| `ort-openvino-gpu` | ONNX Runtime with OpenVINO, Intel GPU | `onnxruntime` + `onnxruntime-ep-openvino` |
| `ort-webgpu` | ONNX Runtime with WebGPU, any GPU with a Vulkan driver | `onnxruntime` + `onnxruntime-ep-webgpu` |
| `ort-cuda` | ONNX Runtime with CUDA, Nvidia GPU | `onnxruntime-gpu` |
| `ort-tensorrt` | ONNX Runtime with TensorRT, Nvidia GPU | `onnxruntime-gpu` + `tensorrt-cu13-libs` 10 |
| `ort-migraphx` | ONNX Runtime with MIGraphX, AMD GPU | AMD's `rocm/onnxruntime` Docker image |

A backend whose package, driver or device is missing is skipped by `compare_backends.py`. In the demo it stops with the reason. ONNX Runtime falls back to the CPU without an error when a GPU provider cannot load. The scripts detect this and report the backend as unavailable, so a run on the CPU is never reported as a GPU result.

### Which ONNX Runtime package

`onnxruntime`, `onnxruntime-gpu`, `onnxruntime-migraphx` and the legacy `onnxruntime-openvino` all install the same Python module, `onnxruntime`. Install exactly one of them per environment, and uninstall the others first. All of them include the CPU backend.

The OpenVINO, WebGPU and MIGraphX plugin packages (`onnxruntime-ep-*`) install on top of any of them, from ONNX Runtime 1.23 on.

Use a separate virtual environment for each GPU vendor, for example:

```sh
python3 -m venv ~/venvs/superpoint-intel
source ~/venvs/superpoint-intel/bin/activate
pip install torch opencv-python onnx onnxscript onnxruntime onnxruntime-ep-openvino onnxruntime-ep-webgpu onnx2torch
```

## Installing the backends

### PyTorch on the GPU

`torch`, `torch-compile` and `onnx2torch` run on PyTorch's native GPU if the installed PyTorch build supports one, and on the CPU otherwise. `compare_backends.py` shows the device next to the backend name, for example `torch [rocm]`.

| GPU | PyTorch build | Device |
|---|---|---|
| Nvidia | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132` | `cuda` |
| AMD | the ROCm build, for example in AMD's `rocm/onnxruntime` Docker image (see below) | `rocm` |
| Intel | `pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu` | `xpu` |
| none | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` | `cpu` |

Install the GPU build of PyTorch in its own environment if the pip-installed CUDA libraries of PyTorch and `onnxruntime-gpu` conflict. As for ONNX Runtime with CUDA, the scripts turn off TF32 in PyTorch so that the keypoints match full FP32.

`torch-compile` compiles the network with TorchInductor on the first frame, and again for every new image size. On GPUs it needs Triton, which the CUDA, ROCm and XPU builds of PyTorch install with it (`triton`, `pytorch-triton-rocm`, `triton-xpu`); on the CPU it needs a C++ compiler.

These problems may need a workaround:

- `InductorError: RuntimeError: Attempting to use a closed pool`, seen in AMD's ROCm Docker image: compile in the main process with `TORCHINDUCTOR_COMPILE_THREADS=1`, for example `docker run -e TORCHINDUCTOR_COMPILE_THREADS=1 ...`.
- `fatal error: 'cstddef' file not found` on XPU: Triton builds its launcher with clang, which uses the newest GCC installation even if its C++ headers are missing. Install the matching `libstdc++-<version>-dev`, or use GCC with `CXX=g++`.
- With both `triton` (Nvidia) and `triton-xpu` installed, the Nvidia one may shadow the XPU one; install `triton-xpu` into the environment of the XPU build of PyTorch.

### onnx2torch

```sh
pip install onnx2torch
```

onnx2torch (1.5.15) has no converter for the `ReduceL2` operator at opset 18, which the exporter uses to normalise the descriptors. `demo_superpoint_onnx.py` adds one when it loads onnx2torch.

### CPU

```sh
pip install onnxruntime
```

### Intel CPU and GPU (OpenVINO)

```sh
pip install onnxruntime onnxruntime-ep-openvino
```

`onnxruntime-ep-openvino` is the OpenVINO plugin for ONNX Runtime 1.23 and later, with wheels for Python 3.10 to 3.14. It bundles the OpenVINO runtime, so you don't need a separate OpenVINO installation.

The plugin only offers Intel devices. On an AMD CPU it finds no device, and both OpenVINO backends are skipped. On a machine with an Intel CPU, `ort-openvino-gpu` uses the Intel integrated GPU if it is enabled, even when another GPU is installed.

The Intel GPU additionally needs the Intel GPU compute runtime (Level Zero and OpenCL), and your user must have access to the GPU. On Ubuntu:

```sh
sudo apt install intel-opencl-icd libze-intel-gpu1 libze1
sudo usermod -aG render $USER     # then log out and in again
```

The older `onnxruntime-openvino` package, which replaces `onnxruntime`, also works. The ONNX Runtime documentation marks it as deprecated, and its latest release (1.24.1) has no wheel for Python 3.14.

OpenVINO runs in FP16 on GPUs by default. The demo switches it to FP32 (`INFERENCE_PRECISION_HINT=f32`) so that the keypoints match PyTorch.

### Any GPU through Vulkan (WebGPU)

```sh
pip install onnxruntime onnxruntime-ep-webgpu
```

On Linux, the WebGPU backend uses Vulkan through Dawn, Google's WebGPU engine. It needs the Vulkan loader and a Vulkan driver for your GPU. Use Mesa for Intel and AMD, and the proprietary driver for Nvidia. On Ubuntu:

```sh
sudo apt install libvulkan1 mesa-vulkan-drivers vulkan-tools
vulkaninfo --summary              # should list your GPU
```

### Nvidia GPU (CUDA and TensorRT)

```sh
pip uninstall onnxruntime
pip install "onnxruntime-gpu[cuda,cudnn]"
```

`onnxruntime-gpu` replaces `onnxruntime`. The `[cuda,cudnn]` extra installs the CUDA and cuDNN libraries from pip, so the system only needs an Nvidia driver that supports CUDA 13. According to the ONNX Runtime documentation, packages from 1.27 on are built for CUDA 13 and cuDNN 9. ONNX Runtime does not find these pip-installed libraries on its own, so the demo loads them with `onnxruntime.preload_dlls()`, as the ONNX Runtime documentation describes. Without the extra, install a matching CUDA toolkit and cuDNN and add their `lib` directories to `LD_LIBRARY_PATH`.

CUDA uses TF32 for convolutions by default on Ampere and newer GPUs. The demo turns it off (`use_tf32=0`) so that the keypoints match PyTorch.

TensorRT also needs the TensorRT 10 libraries:

```sh
pip install "tensorrt-cu13-libs==10.*"
```

The TensorRT backend in `onnxruntime-gpu` 1.32 needs TensorRT 10 (`libnvinfer.so.10`). TensorRT 11, which `pip install tensorrt-cu13` installs by default, does not work. The demo loads the TensorRT libraries from this pip package itself. With a TensorRT from Nvidia's apt repository or tarball instead, add its `lib` directory to `LD_LIBRARY_PATH`; see the [ONNX Runtime TensorRT requirements](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html#requirements). Building the TensorRT engine takes a while on the first frame of each new image size. TensorRT can also select reduced-precision kernels, so check the keypoint differences with `compare_backends.py`.

### AMD GPU (MIGraphX)

The simplest way is AMD's `rocm/onnxruntime` Docker image. It contains ROCm, MIGraphX, ONNX Runtime and the MIGraphX plugin (`onnxruntime-ep-migraphx`), so the host only needs the AMD GPU driver (`amdgpu`, part of the Linux kernel) and Docker. Choose a tag with your Python version from [Docker Hub](https://hub.docker.com/r/rocm/onnxruntime/tags), for example:

```sh
sudo apt install docker.io
sudo usermod -aG docker $USER     # then log out and in again

IMAGE=rocm/onnxruntime:rocm10.2.0_ub24.04_ort1.29_torch2.14.0_py3.14
docker run --rm -it \
    --device=/dev/kfd --device=/dev/dri \
    --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
    --security-opt seccomp=unconfined \
    -v "$PWD":/work -w /work $IMAGE \
    bash -c "pip install opencv-python-headless && pip install --no-deps onnx2torch && ./compare_backends.py --backends onnx2torch,ort-cpu,ort-migraphx"
```

The packages `onnxruntime-ep-migraphx` and `migraphx-libs` on PyPI are only placeholders; AMD distributes the working versions in its images.

Without Docker, the older `onnxruntime-migraphx` package (which replaces `onnxruntime`) needs a system ROCm 7 with MIGraphX: `libamdhip64.so.7` and `libmigraphx_c.so.3`. Ubuntu 26.04 packages the HIP runtime (`libamdhip64-7`) but not MIGraphX, so on Ubuntu 26.04 use the Docker image. See the [MIGraphX requirements](https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html) for the matching versions.

The older ROCm backend (`ROCMExecutionProvider`, package `onnxruntime-rocm`) was removed in ONNX Runtime 1.23, and AMD recommends MIGraphX instead. These scripts therefore don't support it.

## Post-processing in the graph

`SuperPoint.onnx` only contains the network. The demo copies its outputs, the 65-channel keypoint scores and the 256-channel descriptor map, to the CPU and post-processes them there with NumPy and PyTorch: softmax, non-maximum suppression (NMS), border removal and descriptor sampling. On a fast GPU, this takes as long as the network or longer.

`./onnx_export.py --postprocess` writes `SuperPointPost.onnx`, which also contains the post-processing, so it runs on the same device as the network. The model returns, for each image, a fixed number of keypoints sorted by score:

| Output | Shape | Content |
|---|---|---|
| `keypoints` | N x K x 2 | x and y in pixels |
| `scores` | N x K | confidence, sorted in descending order; 0 for suppressed points |
| `descriptors` | N x 256 x K | descriptors of unit length |

The demo keeps the keypoints with a score of at least `--conf_thresh`, so the threshold can still be changed at run time. These settings are fixed in the model by `onnx_export.py`:

| Option | Default | Meaning |
|---|---|---|
| `--nms_dist` | 4 | NMS distance; the demo stops if its `--nms_dist` differs |
| `--border_remove` | 4 | border without keypoints, in pixels |
| `--max_keypoints` | 2048 | K, the number of keypoints the model returns; for fewer keypoints, the rest have a score of 0 |

If all K keypoints are above the threshold, the demo prints a warning: there may be more, so export the model with a larger `--max_keypoints`.

The PyTorch demo runs the same post-processing with `./demo_superpoint.py --graph_postprocessing` (on the GPU with `--cuda`); without the option, it uses the original post-processing on the CPU. In code, it is `SuperPointFrontendGraph(weights_path, nms_dist, conf_thresh, nn_thresh, cuda, max_keypoints=2048)` instead of `SuperPointFrontend(weights_path, nms_dist, conf_thresh, nn_thresh, cuda)`; both have the same `run(img)`.

The ONNX demo recognises `SuperPointPost.onnx` by its outputs, so select it with `--onnx_path`. It does not show the heatmap (`--show_extra`), which the model does not return. `onnx2torch` cannot convert this model.

The post-processing in the model differs from the original in two ways:

- **NMS**: the original greedily keeps the strongest point and suppresses its neighbours, one point after the other. This cannot run in parallel. The model uses max-pooling instead, as SuperGlue does: it keeps the points that are the maximum within the NMS distance, then twice adds the maxima among the points not yet suppressed. This gives the same keypoints as the original on the bundled assets. Points with exactly equal scores within the NMS distance are all kept, where the original keeps one.
- **Descriptor sampling**: the model interpolates the descriptors bilinearly with a `Gather` instead of `grid_sample`, because not all execution providers support `GridSample`. The descriptors differ from the original by about 1e-6.

The model selects the keypoints with a top-k per 8x8 cell first, then a top-k over the image, because MIGraphX cannot compile a top-k over the whole image and OpenVINO is slow with it on Intel GPUs.

### IO binding

The ONNX Runtime backends use IO binding: ONNX Runtime writes the outputs directly into arrays that are allocated once per image size, instead of allocating new arrays for every image. `compare_backends.py --no_io_binding` turns it off, to measure the difference.

## Comparing the backends

```sh
./compare_backends.py                          # both assets, all backends
./compare_backends.py --backends ort-cpu,ort-openvino-gpu --inputs assets/nyu_snippet.mp4
./compare_backends.py --graph_postprocessing   # post-processing in the model, see above
```

With `--graph_postprocessing`, the PyTorch backends run `SuperPointFrontendGraph` from `demo_superpoint.py` and the ONNX Runtime backends run `SuperPointPost.onnx` (`--post_onnx_path`). Their rows are marked `(graph)`. The baseline `torch` still post-processes on the CPU, so the errors show the difference from the original post-processing.

For each input, at the resolution of the source, the script prints:

- **keypoints**: mean number of keypoints per frame
- **mean error**: average Euclidean distance in pixels from each keypoint of the PyTorch baseline (`torch`) to the nearest keypoint of the backend, over all frames
- **load**: time to load the model and create the session, once per backend
- **warm-up/compile**: time of the first frame the backend processes, which includes compiling the model for the device and image size, as TensorRT, MIGraphX and OpenVINO do. Like load, it is measured once per backend and shown for every input
- **network**: mean time per frame of the network alone, including copies to and from the GPU; with `--graph_postprocessing`, this includes the post-processing in the model
- **+ post-processing**: mean time per frame of `SuperPointFrontend.run`, which adds NMS and descriptor sampling on the CPU; with `--graph_postprocessing`, `SuperPointFrontendGraph.run`, which only adds the confidence threshold
- **speed-up**: relative to the baseline

Each backend processes every frame once, after one warm-up frame per input. The per-frame times exclude loading and the warm-up frame.
