# SPDX-License-Identifier: Apache-2.0
"""High-level fixed-point neural-network layers and MLP container."""

from __future__ import annotations

import math

import numpy as np

from fpgatrain.quant.fixed_point import FixedPointConfig, quantize
from fpgatrain.quant.stochastic import LfsrPrng
from fpgatrain.reference.activation import relu as ref_relu
from fpgatrain.reference.activation import relu_grad as ref_relu_grad
from fpgatrain.reference.backward import dense_backward
from fpgatrain.reference.dense import dense_forward


class Linear:
    """Fixed-point dense linear layer backed strictly by Python integers."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        config: FixedPointConfig,
        *,
        use_bias: bool = True,
        init_seed: int | None = None,
    ) -> None:
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be > 0")
        self.in_features = in_features
        self.out_features = out_features
        self.config = config
        self.use_bias = use_bias

        seed = config.stochastic_seed if init_seed is None else init_seed
        rng = np.random.Generator(np.random.PCG64(seed))
        # He-style bounded initialization scaled for low-bit fixed-point stability
        std = math.sqrt(2.0 / float(in_features))
        w_float = rng.normal(loc=0.0, scale=std, size=(out_features, in_features))

        self.weights: list[list[int]] = [
            [
                quantize(
                    float(w_float[i, j]),
                    config.weight_width,
                    config.weight_frac,
                    rounding="nearest",
                    saturation=True,
                    allow_float=True,
                )
                for j in range(in_features)
            ]
            for i in range(out_features)
        ]
        self.bias: list[int] | None = [0] * out_features if use_bias else None
        self.velocity: list[list[int]] = [[0] * in_features for _ in range(out_features)]
        self.bias_velocity: list[int] = [0] * out_features

    def forward(
        self,
        inputs: list[int],
        *,
        prng: LfsrPrng | None = None,
        rounding_override: str | None = None,
    ) -> tuple[list[int], int]:
        """Forward pass returning ``(outputs, sat_count)``."""
        return dense_forward(
            inputs,
            self.weights,
            self.bias,
            self.config,
            prng=prng,
            rounding_override=rounding_override,
        )

    def backward(
        self,
        grad_out: list[int],
        inputs: list[int],
        *,
        compute_grad_in: bool = True,
        prng: LfsrPrng | None = None,
    ) -> tuple[list[int] | None, list[list[int]], list[int], int]:
        """Backward pass returning ``(grad_in, grad_w, grad_b, sat_count)``."""
        return dense_backward(
            grad_out,
            inputs,
            self.weights,
            self.config,
            compute_grad_in=compute_grad_in,
            prng=prng,
        )


class ReLU:
    """Stateless fixed-point ReLU activation layer."""

    def forward(self, x: list[int]) -> list[int]:
        return ref_relu(x)

    def backward(self, grad_out: list[int], pre_act: list[int]) -> list[int]:
        return ref_relu_grad(grad_out, pre_act)


class MLP:
    """Parameterized multi-layer perceptron operating strictly in integer fixed point."""

    def __init__(
        self,
        layers: list[int],
        *,
        activation: str = "relu",
        loss: str = "mse",
        optimizer: str = "sgd",
        config: FixedPointConfig,
        use_bias: bool = True,
        init_seed: int | None = None,
    ) -> None:
        if len(layers) < 2:
            raise ValueError("MLP requires at least input and output layer sizes")
        if activation != "relu":
            raise ValueError(f"Unsupported activation {activation!r}; expected 'relu'")
        if loss not in ("mse", "softmax_cross_entropy"):
            raise ValueError(f"Unsupported loss {loss!r}")
        if optimizer not in ("sgd", "sgd_momentum"):
            raise ValueError(f"Unsupported optimizer {optimizer!r}")

        self.layer_dims = list(layers)
        self.activation_name = activation
        self.loss_name = loss
        self.optimizer_name = optimizer
        self.config = config
        self.activation = ReLU()

        base_seed = config.stochastic_seed if init_seed is None else init_seed
        self.linear_layers: list[Linear] = [
            Linear(
                layers[idx],
                layers[idx + 1],
                config,
                use_bias=use_bias,
                init_seed=base_seed + idx * 1009,
            )
            for idx in range(len(layers) - 1)
        ]

    def forward_with_cache(
        self,
        inputs: list[int],
        *,
        rng_streams: object | None = None,
        eval_mode: bool = False,
    ) -> tuple[list[int], list[tuple[list[int], list[int] | None]], int]:
        """Run forward pass across all layers, caching inputs and pre-ReLU activations."""
        from fpgatrain.quant.stochastic import RngStreams

        streams = rng_streams if isinstance(rng_streams, RngStreams) else None
        cur = inputs
        cache: list[tuple[list[int], list[int] | None]] = []
        sat_total = 0
        rounding_override = "nearest" if eval_mode else None

        num_layers = len(self.linear_layers)
        for idx, layer in enumerate(self.linear_layers):
            prng = (
                None
                if eval_mode
                else (streams.get(f"forward_layer_{idx}") if streams is not None else None)
            )
            pre_act, sat = layer.forward(
                cur, prng=prng, rounding_override=rounding_override
            )
            sat_total += sat
            if idx < num_layers - 1:
                cache.append((cur, pre_act))
                cur = self.activation.forward(pre_act)
            else:
                cache.append((cur, None))
                cur = pre_act

        return cur, cache, sat_total

    def predict(self, inputs: list[int]) -> int:
        """Return predicted class index (argmax over deterministic nearest-rounded logits)."""
        out, _, _ = self.forward_with_cache(inputs, rng_streams=None, eval_mode=True)
        best_idx = 0
        best_val = out[0]
        for idx in range(1, len(out)):
            if out[idx] > best_val:
                best_val = out[idx]
                best_idx = idx
        return best_idx
