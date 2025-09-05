import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
import numpy as np
from model1.winnie_attention import Multimodal_Fussion
def onnx_AdaptiveAvgPool2d(x, output_size):
    stride_size = np.floor(np.array(x.shape[-2:]) / output_size).astype(np.int32)
    kernel_size = np.array(x.shape[-2:]) - (output_size - 1) * stride_size
    avg = nn.AvgPool2d(kernel_size=list(kernel_size), stride=list(stride_size))
    x = avg(x)
    return x

class SimFusion_4in(nn.Module):
    def __init__(self,dim,act_layer=nn.GELU,drop=0.):
        super().__init__()
        self.avg_pool = nn.functional.adaptive_avg_pool2d
        self.conv1=nn.Conv2d(1920,dim*2,kernel_size=1)

        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act1 = act_layer()
        self.drop = nn.Dropout(drop)
        self.Multimodal_Fussion=Multimodal_Fussion(dim,nhead=8,
        weight_fussion_ww1 = False)


    def forward(self, x):
        x_l, x_m, x_s, x_n = x
        B, C, H, W = x_s.shape
        output_size = np.array([H, W])

        if torch.onnx.is_in_onnx_export():
            self.avg_pool = onnx_AdaptiveAvgPool2d

        x_l = self.avg_pool(x_l, output_size)
        x_m = self.avg_pool(x_m, output_size)
        x_n = F.interpolate(x_n, size=(H, W), mode='bilinear', align_corners=False)

        out = torch.cat([x_l, x_m, x_s, x_n], 1)
        x=self.conv1(out)
        B, C, H, W = x.shape
        half_C = C // 2
        x1, x2 = torch.split(x, [half_C, C - half_C], dim=1)
        x=self.Multimodal_Fussion(x1,x2)


        return x

if __name__ == "__main__":
    model = SimFusion_4in(dim=512)

    # 模拟四个输入特征图，通道数分别为 64，64，64，64，尺寸各不相同
    x_l = torch.randn(1, 1024, 4, 4)  # large scale
    x_m = torch.randn(1, 256, 16, 16)  # medium scale
    x_s = torch.randn(1, 512, 8,8)  # small scale (target size)
    x_n = torch.randn(1, 128, 32, 32)  # needs upsampling

    # 前向调用
    output = model((x_l, x_m, x_s, x_n))

    print(output.shape)