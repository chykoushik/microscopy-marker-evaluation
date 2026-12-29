import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SmallUNet(nn.Module):

    def __init__(self, inputs, outputs, width=8):
        super().__init__()

        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1), nn.ReLU())
        self.a = block(inputs, width)
        self.b = block(width, width * 2)
        self.c = block(width * 2, width * 4)
        self.d = block(width * 6, width * 2)
        self.e = block(width * 3, width)
        self.out = nn.Conv2d(width, outputs, 1)

    def forward(self, x):
        a = self.a(x)
        b = self.b(F.avg_pool2d(a, 2))
        c = self.c(F.avg_pool2d(b, 2))
        d = self.d(torch.cat([F.interpolate(c, scale_factor=2, mode='bilinear', align_corners=False), b], 1))
        e = self.e(torch.cat([F.interpolate(d, scale_factor=2, mode='bilinear', align_corners=False), a], 1))
        return torch.sigmoid(self.out(e))


def predict(model, x, batch=64):
    device = next(model.parameters()).device
    output = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch):
            output.append(model(torch.as_tensor(x[start:start + batch], device=device, dtype=torch.float32)).cpu().numpy())
    return np.concatenate(output)
