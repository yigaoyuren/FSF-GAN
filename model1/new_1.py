import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from model1.new_2 import Edge_CMF

class SelfCorAttention (nn.Module):
    def __init__(self, out_dim, dim, num_heads=8, type='qq+kk+vv', qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.type = type

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(out_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.Edge=Edge_CMF(dim,dim)
        self.Conv3 = nn.Conv2d(in_channels=dim * 2, out_channels=dim, kernel_size=3, padding=1).cuda()

    def _calc_attention_weights(self, k, q, scale=None):
        # print(k.shape,q.shape,"k.shape,q.shape")
        scale = scale or self.scale
        attn_w = (q @ k.transpose(-2, -1)) * scale
        # print(attn_w.shape,"attn_w.shape")
        # attn_w = attn_w.softmax(dim=-1)
        attn_w = F.relu(attn_w)
        attn_w = self.attn_drop(attn_w)

        return attn_w

    def _apply_attention_weights(self, attnw, v, B, N, C):
        # print(v.shape,"v.shape")
        x = (attnw @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj_drop(self.proj(x))
        return x

    def forward(self, x):
        b1,c1,h1,w1=x.shape
        x_local=x

        x=x.permute(0,3,2,1).reshape(b1,h1*w1,c1)

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # original self-attention for the original path
        attn_ori = self._calc_attention_weights(k, q)  # B, num_heads, N, N

        if self.type == 'vv':
            attn_s = self._calc_attention_weights(k=v, q=v)
        elif self.type == 'kk':
            attn_s = self._calc_attention_weights(k=k, q=k)
        elif self.type == 'qq':
            attn_s = self._calc_attention_weights(k=q, q=q)
        elif self.type == 'qq+kk':
            attn_s = self._calc_attention_weights(k=k, q=k) + self._calc_attention_weights(k=q, q=q)
        elif self.type == 'qq+kk+vv':
            attn_s = self._calc_attention_weights(k=v, q=v) + self._calc_attention_weights(k=k,q=k) + self._calc_attention_weights(k=q, q=q)

        elif self.type == '(q+k+v)^2':
            scale = self.scale * (3 ** -0.5)
            qkv_concat = torch.cat([q, k, v], dim=-1)
            attn_s = self._calc_attention_weights(k=qkv_concat, q=qkv_concat, scale=scale)
        else:
            raise ValueError(
                f"Unsupported attention type: {self.type}. Supported types are: 'vv', 'kk', 'qq', 'qq+kk', 'qq+kk+vv', '(q+k+v)^2'")

        # x_ori = self._apply_attention_weights(attn_ori, v, B, N, C)
        x = self._apply_attention_weights(attn_s, v, B, N, C)

        x=x.permute(0,2,1).reshape(b1,c1,h1,w1)

        x=torch.cat([self.Edge(x_local,x_local),x],dim=1)
        x=self.Conv3(x)


        return x


if __name__ == "__main__":
    batch_size = 2
    num_patches = 16
    embedding_dim = 64
    out_dim = 64

    # 输入张量
    x = torch.randn(batch_size, num_patches, embedding_dim).cuda()
    x1=torch.randn(batch_size, embedding_dim, 4,4).cuda()
    # 创建模块实例
    attention = SelfCorAttention(
        out_dim=out_dim,
        dim=embedding_dim,
        num_heads=8,
        type='(q+k+v)^2',  # 可以换成 'qq', 'kk', 'vv', 'qq+kk', 'qq+kk+vv'
    ).cuda()
    block = Edge_CMF(64, 64).cuda()
    x_1=block(x1,x1)
    print(x_1.shape,"x_1")

    # 前向传播
    x_selfcor = attention(x1)
    # x_2=x_selfcor.permute(0, 2, 1).reshape(batch_size, out_dim, 4, 4)
    # print(x_2.shape, "x_2")
    Conv3=nn.Conv2d(in_channels=embedding_dim*2,out_channels=embedding_dim,kernel_size=3,padding=1).cuda()
    x_3=Conv3(torch.cat([x_1,x_2],dim=1))
    # print(x_3.shape,"x_3.shape")
    # 输出形状
    print(f"x_selfcor shape: {x_selfcor.shape}")
    # print(f"x_ori shape: {x_ori.shape}")


