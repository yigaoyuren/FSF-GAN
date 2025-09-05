import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torch.nn import Softmax
from model1.MEFFblock2D_2 import MEFFblock2D

def custom_complex_normalization(input_tensor, dim=-1):
    real_part = input_tensor.real
    imag_part = input_tensor.imag
    norm_real = F.softmax(real_part, dim=dim)
    norm_imag = F.softmax(imag_part, dim=dim)

    normalized_tensor = torch.complex(norm_real, norm_imag)

    return normalized_tensor


class PFAE(nn.Module):
    def __init__(self, dim,in_dim):
        super(PFAE, self).__init__()
        self.softmax = Softmax(dim=-1)
        down_dim = in_dim // 2
        self.norm = nn.BatchNorm2d(in_dim)
        self.relu = nn.ReLU(True)
        self.num_heads = 8
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_dim, down_dim, kernel_size=3, dilation=3, padding=3), nn.BatchNorm2d(down_dim), nn.ReLU(True)
        )
        self.temperature = nn.Parameter(torch.ones(8, 1, 1))
        self.MD=MEFFblock2D(down_dim)
    def forward(self, x):
        conv2=self.conv2(x)
        b, c, h, w = conv2.shape

        q_f_2 = torch.fft.fft2(conv2.float())
        # print(q_f_2.shape,"q_f_2.shape")
        q_f_2_amp= torch.abs(q_f_2)
        # print(q_f_2_amp.shape,"q_f_2_amp.shape")
        k_f_2 = torch.fft.fft2(conv2.float())
        k_f_2_phase = torch.angle(k_f_2)
        # print(k_f_2_phase.shape, "k_f_2_phase")
        v_f_2 = torch.fft.fft2(conv2.float())
        q_f_2 = rearrange(q_f_2, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k_f_2 = rearrange(k_f_2, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v_f_2 = rearrange(v_f_2, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q_f_2 = torch.nn.functional.normalize(q_f_2, dim=-1)
        k_f_2 = torch.nn.functional.normalize(k_f_2, dim=-1)
        attn_f_2 = (q_f_2 @ k_f_2.transpose(-2, -1)) * self.temperature

        attn_f_2 = custom_complex_normalization(attn_f_2, dim=-1)
        out_f_2 = torch.abs(torch.fft.ifft2(attn_f_2 @ v_f_2))
        out_f_2 = rearrange(out_f_2, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        # print(out_f_2.shape,"out_f_2.shape")
        conv2_2=self.MD(conv2)
        conv2=torch.cat([out_f_2,conv2_2],dim=1)


        return conv2
if __name__ == '__main__':
    batch_size = 128
    channels = 512
    height = 4
    width = 4
    N = height * width
    x = torch.randn(batch_size, N, channels).cuda()
    model = PFAE(512,512).cuda()
    sar = torch.randn(2, 256, 64, 64).cuda()
    opt1 = torch.randn(2, 128, 64, 64).cuda()
    opt2 = torch.randn(2, 256, 32, 32).cuda()
    opt3 = torch.randn(2, 512, 16, 16).cuda()
    # print("input:", sar.shape, opt.shape)
    print("output:", model(opt3).shape)