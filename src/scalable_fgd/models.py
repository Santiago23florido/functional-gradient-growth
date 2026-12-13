"""Pure-PyTorch growable MLP and ConvNet architectures (zero GroMo dependency).

Every expansion is strictly function-preserving: newly appended neurons or
channels enter with incoming weights `alpha` and outgoing weights `omega = 0`,
so `f(x)` is unchanged to machine precision and `torch.func.jvp` /
`torch.autograd.grad` operate cleanly without wrapper leaks.
"""

from __future__ import annotations

import copy
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


_ACTIVATIONS = {
    "selu": nn.SELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "relu": nn.ReLU,
}


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key not in _ACTIVATIONS:
        raise ValueError(f"Unsupported activation {name!r}; expected {sorted(_ACTIVATIONS)}")
    return _ACTIVATIONS[key]()


def count_parameters(model: nn.Module) -> int:
    """Count total trainable scalar parameters."""
    return sum(int(p.numel()) for p in model.parameters() if p.requires_grad)


class GrowableMLP(nn.Module):
    """Feedforward MLP supporting exact function-preserving hidden width growth.

    Growable locations `layer_idx in [0, len(hidden_widths) - 1]` correspond to
    widening the output of `self.layers[layer_idx]` (incoming weight `alpha`)
    and appending zero columns to `self.layers[layer_idx + 1]` (outgoing weight
    `omega = 0`).
    """

    def __init__(
        self,
        in_features: int,
        hidden_widths: Sequence[int],
        out_features: int,
        activation: str = "selu",
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if len(hidden_widths) < 1:
            raise ValueError("GrowableMLP requires at least one hidden layer.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.activation_name = activation.lower()
        self.activation = _make_activation(self.activation_name)

        dims = [self.in_features, *[int(w) for w in hidden_widths], self.out_features]
        if seed is not None:
            cpu_gen = torch.Generator().manual_seed(int(seed))
        else:
            cpu_gen = None

        layers: list[nn.Linear] = []
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            layer = nn.Linear(fan_in, fan_out, bias=True)
            if cpu_gen is not None:
                bound = fan_in ** -0.5
                with torch.no_grad():
                    layer.weight.uniform_(-bound, bound, generator=cpu_gen)
                    layer.bias.uniform_(-bound, bound, generator=cpu_gen)
            layers.append(layer)
        self.layers = nn.ModuleList(layers)

    @property
    def growable_layer_count(self) -> int:
        return len(self.layers) - 1

    @property
    def hidden_widths(self) -> tuple[int, ...]:
        return tuple(int(layer.out_features) for layer in self.layers[:-1])

    def architecture_summary(self) -> str:
        return "-".join(str(w) for w in self.hidden_widths)

    def layer_kind(self, layer_idx: int) -> str:
        if not 0 <= layer_idx < self.growable_layer_count:
            raise IndexError(f"Invalid layer_idx {layer_idx}")
        return "linear"

    def layer_parameter_cost(self, layer_idx: int, num_new: int = 1) -> int:
        in_layer = self.layers[layer_idx]
        out_layer = self.layers[layer_idx + 1]
        # Incoming row + incoming bias + outgoing column
        return int(num_new) * (int(in_layer.in_features) + 1 + int(out_layer.out_features))

    def incoming_layer(self, layer_idx: int) -> nn.Linear:
        return self.layers[layer_idx]

    def outgoing_layer(self, layer_idx: int) -> nn.Linear:
        return self.layers[layer_idx + 1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.reshape(x.shape[0], -1)
        for layer in self.layers[:-1]:
            h = self.activation(layer(h))
        return self.layers[-1](h)

    def forward_with_layer_cache(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Forward returning `(output, layer_inputs, post_activations)`.

        `layer_inputs[l]` is the input to `self.layers[l]`.
        `post_activations[l]` is the post-activation output entering `self.layers[l+1]`.
        """
        h = x.reshape(x.shape[0], -1)
        layer_inputs: list[torch.Tensor] = []
        post_activations: list[torch.Tensor] = []
        for layer in self.layers[:-1]:
            layer_inputs.append(h)
            h = self.activation(layer(h))
            post_activations.append(h)
        out = self.layers[-1](h)
        return out, layer_inputs, post_activations

    def expand_layer(
        self,
        layer_idx: int,
        alpha: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> tuple[int, int]:
        """Function-preservingly append `k = alpha.shape[0]` neurons at `layer_idx`.

        Returns `(old_width, new_width)`.
        """
        in_layer = self.layers[layer_idx]
        out_layer = self.layers[layer_idx + 1]
        device = in_layer.weight.device
        dtype = in_layer.weight.dtype

        alpha_t = alpha.detach().to(device=device, dtype=dtype)
        if alpha_t.ndim == 1:
            alpha_t = alpha_t.unsqueeze(0)
        k = int(alpha_t.shape[0])
        if alpha_t.shape[1] != in_layer.in_features:
            raise ValueError(
                f"alpha shape {tuple(alpha_t.shape)} incompatible with fan_in={in_layer.in_features}"
            )
        if bias is None:
            bias_t = torch.zeros(k, device=device, dtype=dtype)
        else:
            bias_t = bias.detach().to(device=device, dtype=dtype).reshape(k)

        old_width = int(in_layer.out_features)
        new_width = old_width + k

        new_in = nn.Linear(in_layer.in_features, new_width, bias=True, device=device, dtype=dtype)
        new_out = nn.Linear(new_width, out_layer.out_features, bias=True, device=device, dtype=dtype)
        with torch.no_grad():
            new_in.weight[:old_width].copy_(in_layer.weight)
            new_in.weight[old_width:].copy_(alpha_t)
            new_in.bias[:old_width].copy_(in_layer.bias)
            new_in.bias[old_width:].copy_(bias_t)

            new_out.weight[:, :old_width].copy_(out_layer.weight)
            new_out.weight[:, old_width:].zero_()
            new_out.bias.copy_(out_layer.bias)

        self.layers[layer_idx] = new_in
        self.layers[layer_idx + 1] = new_out
        return old_width, new_width

    def clone_with_expansion(
        self,
        layer_idx: int,
        alpha: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> tuple[GrowableMLP, int, int]:
        clone = copy.deepcopy(self)
        old_w, new_w = clone.expand_layer(layer_idx, alpha, bias=bias)
        return clone, old_w, new_w


class GrowableConvNet(nn.Module):
    """Compact growable ConvNet for image classification (e.g. MNIST / CIFAR-10).

    Structure:
      conv[0] -> act -> conv[1] -> act -> pool(2) -> conv[2] -> act -> global_avg_pool -> head_fc

    All 3 conv layers (`layer_idx in {0, 1, 2}`) are function-preservingly
    growable:
      - `layer_idx = 0`: appends output channels to `conv[0]` and zero input
        channels to `conv[1]`.
      - `layer_idx = 1`: appends output channels to `conv[1]` and zero input
        channels to `conv[2]` (pooling preserves channel dimension!).
      - `layer_idx = 2`: appends output channels to `conv[2]` and zero input
        features to `head_fc` (global average pooling preserves channel dim!).

    Notice: because `global_avg_pool` maps `(N, C_last, H, W) -> (N, C_last)`,
    EVERY conv layer has a direct growable consumer (zero topology-pinned
    bottlenecks like flatten-after-conv!).
    """

    def __init__(
        self,
        in_channels: int = 1,
        conv_channels: Sequence[int] = (4, 8, 8),
        num_classes: int = 10,
        kernel_size: int = 3,
        activation: str = "silu",
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if len(conv_channels) < 2:
            raise ValueError("GrowableConvNet requires at least 2 conv layers.")
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.activation_name = activation.lower()
        self.activation = _make_activation(self.activation_name)

        if seed is not None:
            cpu_gen = torch.Generator().manual_seed(int(seed))
        else:
            cpu_gen = None

        dims = [self.in_channels, *[int(c) for c in conv_channels]]
        convs: list[nn.Conv2d] = []
        for c_in, c_out in zip(dims[:-1], dims[1:]):
            conv = nn.Conv2d(
                c_in,
                c_out,
                kernel_size=self.kernel_size,
                padding=self.padding,
                bias=True,
            )
            if cpu_gen is not None:
                bound = (c_in * self.kernel_size * self.kernel_size) ** -0.5
                with torch.no_grad():
                    conv.weight.uniform_(-bound, bound, generator=cpu_gen)
                    conv.bias.uniform_(-bound, bound, generator=cpu_gen)
            convs.append(conv)
        self.convs = nn.ModuleList(convs)

        last_c = int(conv_channels[-1])
        self.head = nn.Linear(last_c, self.num_classes, bias=True)
        if cpu_gen is not None:
            bound = last_c ** -0.5
            with torch.no_grad():
                self.head.weight.uniform_(-bound, bound, generator=cpu_gen)
                self.head.bias.uniform_(-bound, bound, generator=cpu_gen)

    @property
    def growable_layer_count(self) -> int:
        return len(self.convs)

    @property
    def conv_channels(self) -> tuple[int, ...]:
        return tuple(int(c.out_channels) for c in self.convs)

    def architecture_summary(self) -> str:
        return "C" + "-".join(str(c) for c in self.conv_channels)

    def layer_kind(self, layer_idx: int) -> str:
        if not 0 <= layer_idx < self.growable_layer_count:
            raise IndexError(f"Invalid layer_idx {layer_idx}")
        return "conv2d"

    def layer_parameter_cost(self, layer_idx: int, num_new: int = 1) -> int:
        conv = self.convs[layer_idx]
        k2 = self.kernel_size * self.kernel_size
        in_cost = int(conv.in_channels) * k2 + 1
        if layer_idx + 1 < len(self.convs):
            nxt = self.convs[layer_idx + 1]
            out_cost = int(nxt.out_channels) * k2
        else:
            out_cost = int(self.head.out_features)
        return int(num_new) * (in_cost + out_cost)

    def incoming_layer(self, layer_idx: int) -> nn.Conv2d:
        return self.convs[layer_idx]

    def outgoing_layer(self, layer_idx: int) -> nn.Module:
        if layer_idx + 1 < len(self.convs):
            return self.convs[layer_idx + 1]
        return self.head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        n_convs = len(self.convs)
        for idx, conv in enumerate(self.convs):
            h = self.activation(conv(h))
            if idx < n_convs - 1:
                h = F.avg_pool2d(h, kernel_size=2, stride=2)
        pooled = h.mean(dim=(-2, -1))
        return self.head(pooled)

    def expand_layer(
        self,
        layer_idx: int,
        alpha: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> tuple[int, int]:
        """Function-preservingly append `k` channels at `self.convs[layer_idx]`."""
        conv = self.convs[layer_idx]
        device = conv.weight.device
        dtype = conv.weight.dtype
        c_in = int(conv.in_channels)
        kH, kW = conv.kernel_size

        alpha_t = alpha.detach().to(device=device, dtype=dtype)
        if alpha_t.ndim == 2:
            alpha_t = alpha_t.reshape(alpha_t.shape[0], c_in, kH, kW)
        elif alpha_t.ndim == 3:
            alpha_t = alpha_t.unsqueeze(0)
        k = int(alpha_t.shape[0])
        if tuple(alpha_t.shape[1:]) != (c_in, kH, kW):
            raise ValueError(
                f"alpha shape {tuple(alpha_t.shape)} incompatible with {(c_in, kH, kW)}"
            )
        if bias is None:
            bias_t = torch.zeros(k, device=device, dtype=dtype)
        else:
            bias_t = bias.detach().to(device=device, dtype=dtype).reshape(k)

        old_c = int(conv.out_channels)
        new_c = old_c + k

        new_conv = nn.Conv2d(
            c_in,
            new_c,
            kernel_size=conv.kernel_size,
            padding=conv.padding,
            bias=True,
            device=device,
            dtype=dtype,
        )
        with torch.no_grad():
            new_conv.weight[:old_c].copy_(conv.weight)
            new_conv.weight[old_c:].copy_(alpha_t)
            new_conv.bias[:old_c].copy_(conv.bias)
            new_conv.bias[old_c:].copy_(bias_t)
        self.convs[layer_idx] = new_conv

        if layer_idx + 1 < len(self.convs):
            nxt = self.convs[layer_idx + 1]
            new_nxt = nn.Conv2d(
                new_c,
                nxt.out_channels,
                kernel_size=nxt.kernel_size,
                padding=nxt.padding,
                bias=True,
                device=device,
                dtype=dtype,
            )
            with torch.no_grad():
                new_nxt.weight[:, :old_c].copy_(nxt.weight)
                new_nxt.weight[:, old_c:].zero_()
                new_nxt.bias.copy_(nxt.bias)
            self.convs[layer_idx + 1] = new_nxt
        else:
            new_head = nn.Linear(new_c, self.head.out_features, bias=True, device=device, dtype=dtype)
            with torch.no_grad():
                new_head.weight[:, :old_c].copy_(self.head.weight)
                new_head.weight[:, old_c:].zero_()
                new_head.bias.copy_(self.head.bias)
            self.head = new_head

        return old_c, new_c

    def clone_with_expansion(
        self,
        layer_idx: int,
        alpha: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> tuple[GrowableConvNet, int, int]:
        clone = copy.deepcopy(self)
        old_c, new_c = clone.expand_layer(layer_idx, alpha, bias=bias)
        return clone, old_c, new_c
