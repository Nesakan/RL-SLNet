import torch
import torch.nn as nn


class RevIN(nn.Module):
    """
    Reversible Instance Normalization for mitigating distribution shift in time series.
    """
    def __init__(self, eps=1e-6):
        super(RevIN, self).__init__()
        self.mean = 0
        self.stdev = 1
        self.eps = eps

    def forward(self, x, mode: str):
        if mode == 'stats':
            self._get_statistics(x)
        elif mode == 'norm':
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise NotImplementedError(f"Unsupported mode: {mode}")
        return x

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        return (x - self.mean) / self.stdev

    def _denormalize(self, x):
        return x * self.stdev + self.mean
