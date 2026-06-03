from __future__ import annotations

from typing import Union

from numpy.random import uniform

from tools.value import Value


class Neuron:
    """tanh(w*x + b), x in R^nin"""

    def __init__(self, nin: int) -> None:
        self.w: list[Value] = [Value(w) for w in uniform(low=-1, high=1, size=nin)]
        self.b: Value = Value(uniform(low=-1, high=1, size=1)[0])

    def __call__(self, x: list[Union[int, float, Value]]) -> Value:
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        out = act.tanh()
        return out

    def parameters(self) -> list[Value]:
        return self.w + [self.b]
