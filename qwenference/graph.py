"""Single-token CUDA graph replay for batch-size-1 decode."""

import torch
from torch import Tensor

from qwenference.model import Model


class GraphDecoder:
    @torch.inference_mode()
    def __init__(self, model: Model, capacity: int, *, capture: bool = True):
        if not model.embedding.is_cuda:
            raise ValueError("Graph decode requires a CUDA model")
        self.model = model
        self.state = model.new_state(capacity)
        self._graph: torch.cuda.CUDAGraph | None = None
        self._logits: Tensor | None = None
        device = model.embedding.device
        with torch.cuda.device(device):
            self._token = torch.zeros(1, device=device, dtype=torch.int64)
            self._position = torch.zeros_like(self._token)
            if not capture:
                return
            self._graph = torch.cuda.CUDAGraph()
            current_stream = torch.cuda.current_stream()
            capture_stream = torch.cuda.Stream()
            capture_stream.wait_stream(current_stream)
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    model._decode(self._token, self._position, self.state)
                self.reset()
            current_stream.wait_stream(capture_stream)
            with torch.cuda.graph(self._graph, stream=capture_stream):
                self._logits = self._step()

    def _step(self) -> Tensor:
        logits = self.model._decode(self._token, self._position, self.state)
        self._position.add_(1)
        return logits

    @torch.inference_mode()
    def reset(self) -> None:
        self.state.reset()
        self._position.zero_()

    @torch.inference_mode()
    def decode(self, token: int) -> Tensor:
        """Replay one token and return logits valid until the next replay."""
        if self.state.position >= self.state.capacity:
            raise ValueError("Decode state capacity exceeded")
        if not 0 <= token < self.model.embedding.size(0):
            raise ValueError("Token is outside the vocabulary")
        self._token.fill_(token)
        if self._graph is not None:
            self._graph.replay()
            assert self._logits is not None
            logits = self._logits
        else:
            logits = self._step()
        self.state.position += 1
        return logits
