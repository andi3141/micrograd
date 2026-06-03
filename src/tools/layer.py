from __future__ import annotations

from typing import Union

from tools.neuron import Neuron
from tools.value import Value


class Layer:
    def __init__(self, nin: int, nout: int) -> None:
        self.neurons: list[Neuron] = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x: list[Union[int, float, Value]]) -> Union[Value, list[Value]]:
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self) -> list[Value]:
        return [p for n in self.neurons for p in n.parameters()]
