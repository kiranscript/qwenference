"""Single-token CUDA graph replay for batch-size-1 decode."""

import torch
from torch import Tensor

from qwenference.model import Model


class GraphDecoder:
    @torch.inference_mode()
    def __init__(self, model: Model, capacity: int):
        if not model.embedding.is_cuda:
            raise ValueError("Graph decode requires a CUDA model")
        self.model = model
        self.state = model.new_state(capacity)
        device = model.embedding.device
        with torch.cuda.device(device):
            self._token = torch.zeros(1, device=device, dtype=torch.int64)
            self._position = torch.zeros_like(self._token)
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
                self._logits = model._decode(self._token, self._position, self.state)
                self._position.add_(1)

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
        self._graph.replay()
        self.state.position += 1
        return self._logits
