#!/usr/bin/env python3
import torch
from demo_superpoint import SuperPointNet

example = torch.rand(1, 1, 480, 640).cuda()

net = SuperPointNet().cuda()
net.load_state_dict(torch.load("superpoint_v1.pth"))

torch.onnx.export(net, example, "SuperPoint.onnx")
