# SPDX-License-Identifier: Apache-2.0
"""Canonical integer reference operators mirroring RTL modules."""

from fpgatrain.reference.activation import relu, relu_grad
from fpgatrain.reference.backward import dense_backward, dense_backward_rtl
from fpgatrain.reference.control import (
    PrecisionControllerRef,
    ReplayBufferRef,
    TaskGateRef,
    TrainControllerRef,
)
from fpgatrain.reference.dense import dense_forward
from fpgatrain.reference.loss import (
    mse_loss,
    mse_loss_and_grad_from_targets,
    mse_loss_grad,
    mse_loss_grad_from_targets,
    mse_target_positive,
    softmax_cross_entropy_grad,
)
from fpgatrain.reference.mac import dot_product, mac_step
from fpgatrain.reference.trainer import MlpTrainerRef, rtl_stream_seed
from fpgatrain.reference.update import (
    clip_gradient,
    momentum_step_rtl,
    momentum_weight_update_rtl,
    pow2_scale_rtl,
    sgd_momentum_update,
    sgd_step_rtl,
    sgd_update,
)

__all__ = [
    "MlpTrainerRef",
    "PrecisionControllerRef",
    "ReplayBufferRef",
    "TaskGateRef",
    "TrainControllerRef",
    "clip_gradient",
    "dense_backward",
    "dense_backward_rtl",
    "dense_forward",
    "dot_product",
    "mac_step",
    "momentum_step_rtl",
    "momentum_weight_update_rtl",
    "mse_loss",
    "mse_loss_and_grad_from_targets",
    "mse_loss_grad",
    "mse_loss_grad_from_targets",
    "mse_target_positive",
    "pow2_scale_rtl",
    "relu",
    "relu_grad",
    "rtl_stream_seed",
    "sgd_momentum_update",
    "sgd_step_rtl",
    "sgd_update",
    "softmax_cross_entropy_grad",
]
