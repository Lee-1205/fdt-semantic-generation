"""Strict packet-only word decoder; both arms have identical parameter shapes."""
from torch import nn
import torch
class Parent(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.net=nn.Sequential(nn.LayerNorm(288),nn.Linear(288,768),nn.GELU(),
            nn.Linear(768,768),nn.GELU(),nn.LayerNorm(768),nn.Linear(768,5355))
    def forward(self,x):
        if self.arm=='graph':
            x=torch.cat((x[:,:192],torch.zeros_like(x[:,192:])),1)
        return self.net(x)
