# Coordinate network with Rational activations, adapted from the code released with
# Xu et al., "Generative discovery of partial differential equations by learning from
# math handbooks" (https://github.com/woshixuhao/EqGPT); see NOTICE in the repository root.

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.utils.data import Dataset, DataLoader
import math
import time
from tqdm import tqdm
import os


class Rational(nn.Module):

    def __init__(self, data_type=torch.float32, device=torch.device('cpu')):
        super(Rational, self).__init__()

        self.a = nn.Parameter(
            torch.tensor((1.1915, 1.5957, 0.5, 0.0218),
                        dtype=data_type, device=device)
        )
        self.a.requires_grad_(True)

        self.b = nn.Parameter(
            torch.tensor((2.3830, 0.0, 1.0),
                        dtype=data_type, device=device)
        )
        self.b.requires_grad_(True)

    def forward(self, x):
        a = self.a
        b = self.b
        n_x = a[0] + x * (a[1] + x * (a[2] + a[3] * x))
        d_x = b[0] + x * (b[1] + b[2] * x)
        return n_x / d_x


class RationalNetwork(nn.Module):

    def __init__(self,
                 num_hidden_layers: int = 5,
                 neurons_per_layer: int = 50,
                 input_dim: int = 2,
                 output_dim: int = 1,
                 data_type: torch.dtype = torch.float32,
                 device: torch.device = torch.device('cpu'),
                 activation_function: str = "Rational",
                 siren_w0: float = 30.0,
                 batch_norm: bool = False,
                 use_siren_linear_init: bool = False,
                 siren_linear_init_scope: str = "all"):

        assert num_hidden_layers > 0, f"num_hidden_layers must be positive, got {num_hidden_layers}"
        assert neurons_per_layer > 0, f"neurons_per_layer must be positive, got {neurons_per_layer}"
        assert input_dim > 0, f"input_dim must be positive, got {input_dim}"
        assert output_dim > 0, f"output_dim must be positive, got {output_dim}"

        super(RationalNetwork, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_hidden_layers = num_hidden_layers
        self.batch_norm = batch_norm
        self.activation_name = activation_function
        self.siren_w0 = float(siren_w0)
        self.use_siren_linear_init = bool(use_siren_linear_init)
        scope = str(siren_linear_init_scope or "all")
        if scope not in ("all", "first"):
            raise ValueError(f"siren_linear_init_scope must be 'all' or 'first', got {scope!r}")
        self.siren_linear_init_scope = scope
        self._coord_scale_target = None
        self._coord_scale_warmup_frac = 0.0
        self._coord_dual_channel = False
        self._coord_band_features = False
        self._coord_band_ks = []
        self._coord_band_warmup_frac = 0.0
        self.register_buffer(
            "coord_scale",
            torch.ones(int(input_dim), dtype=data_type, device=device),
        )
        self.register_buffer(
            "_band_amp",
            torch.zeros(1, dtype=data_type, device=device),
        )

        self.layers = nn.ModuleList()

        if batch_norm:
            self.norm_layer = nn.BatchNorm1d(
                num_features=input_dim,
                dtype=data_type,
                device=device
            )

        self.layers.append(
            nn.Linear(input_dim, neurons_per_layer, bias=True).to(dtype=data_type, device=device)
        )

        for _ in range(1, num_hidden_layers):
            self.layers.append(
                nn.Linear(neurons_per_layer, neurons_per_layer, bias=True).to(dtype=data_type, device=device)
            )

        self.layers.append(
            nn.Linear(neurons_per_layer, output_dim, bias=True).to(dtype=data_type, device=device)
        )

        self._init_weights(activation_function, neurons_per_layer, data_type, device)

        self.activation_functions = nn.ModuleList()
        if activation_function == "Rational":
            for _ in range(num_hidden_layers):
                self.activation_functions.append(Rational(data_type=data_type, device=device))
        else:
            raise ValueError(f"Unknown activation function: {activation_function}")


    def set_fourier_sigma(self, epoch: int, total_epochs: int):
        if self._coord_scale_target is None:
            return

    def _init_weights(self, activation_function, neurons_per_layer, data_type, device):


        if activation_function in ["Tanh", "Rational", "WeightedSum"]:
            gain = 5.0 / 3.0 if activation_function == "Tanh" else 1.41
            for layer in self.layers:
                nn.init.xavier_normal_(layer.weight, gain=gain)
                nn.init.zeros_(layer.bias)


    def forward(self, x):

        if self.batch_norm:
            x = self.norm_layer(x)
        if bool(getattr(self, "_coord_dual_channel", False)):
            x = torch.cat([x, x * self.coord_scale], dim=-1)
        else:
            x = x * self.coord_scale

        for i in range(self.num_hidden_layers):
            x = self.activation_functions[i](self.layers[i](x))

        return self.layers[self.num_hidden_layers](x)


