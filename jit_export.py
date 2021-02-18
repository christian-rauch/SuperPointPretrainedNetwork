#!/usr/bin/env python3
import torch
from demo_superpoint import SuperPointNet

# example data to propagate dimensions
example = torch.rand(1, 1, 640, 480).cuda()

# create network and import data
net = SuperPointNet().cuda()
net.load_state_dict(torch.load("superpoint_v1.pth"))

# export TorchScript vit JIT trace
traced_script_module = torch.jit.trace(net, example)
traced_script_module.save("SuperPointNet.pt")
