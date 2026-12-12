from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

import torch as th


TensorBatch = tuple[th.Tensor, ...]
UpdateResult = TypeVar("UpdateResult")


@dataclass(frozen=True)
class _CapturedUpdate(Generic[UpdateResult]):
    graph: th.cuda.CUDAGraph
    inputs: TensorBatch
    outputs: UpdateResult
    grads: tuple[tuple[th.nn.Parameter, th.Tensor | None], ...]

    def replay(self) -> UpdateResult:
        self.graph.replay()
        # Backward refills the captured buffers. Restore any references replaced by step().
        for parameter, grad in self.grads:
            if parameter.grad is not grad:
                parameter.grad = grad
        return self.outputs


class _GraphedUpdate(Generic[UpdateResult]):
    def __init__(
        self,
        compute_gradients: Callable[[TensorBatch], UpdateResult],
        get_optimizer: Callable[[], th.optim.Optimizer],
    ) -> None:
        self._compute_gradients = compute_gradients
        self._get_optimizer = get_optimizer
        self.reset()

    def reset(self) -> None:
        self._capture: _CapturedUpdate[UpdateResult] | None = None
        self._signature: tuple[tuple[th.Size, th.dtype, th.device], ...] | None = None
        self._stream: th.cuda.Stream | None = None
        self._warmup_remaining = 3

    def __call__(self, batch: TensorBatch) -> UpdateResult:
        signature = tuple((tensor.shape, tensor.dtype, tensor.device) for tensor in batch)
        if self._signature != signature:
            self.reset()
            self._stream = th.cuda.Stream(device=batch[0].device)
            self._signature = signature

        if self._warmup_remaining:
            stream = self._stream
            assert stream is not None
            caller_stream = th.cuda.current_stream(stream.device)
            stream.wait_stream(caller_stream)
            try:
                with th.cuda.stream(stream):
                    result = self._compute_gradients(batch)
            finally:
                caller_stream.wait_stream(stream)
            self._warmup_remaining -= 1
            return result

        capture = self._capture
        if capture is None:
            capture = self._capture_batch(batch)
            self._capture = capture
        else:
            with th.no_grad():
                for static, tensor in zip(capture.inputs, batch):
                    static.copy_(tensor)

        return capture.replay()

    def _capture_batch(self, batch: TensorBatch) -> _CapturedUpdate[UpdateResult]:
        inputs = tuple(tensor.detach().clone() for tensor in batch)
        with th.cuda.device(batch[0].device):
            graph = th.cuda.CUDAGraph()
            with th.cuda.graph(graph, stream=self._stream):
                outputs = self._compute_gradients(inputs)

        grads = tuple(
            (parameter, parameter.grad)
            for group in self._get_optimizer().param_groups
            for parameter in group["params"]
        )
        return _CapturedUpdate(graph, inputs, outputs, grads)
