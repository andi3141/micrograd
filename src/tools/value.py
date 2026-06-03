from typing import Union, Tuple, Self
import math


class Value:
    def __init__(self,
                 data: float,
                 _children: Tuple = (),
                 _op: str = '',
                 _grad: float = 0.0,
                 label: float = ""):
        self.data = data
        self._prev: set = set(_children)
        self._op = _op
        self.grad = _grad
        self.label = label
        self._backward = lambda: None

    def __add__(self, other: Union[int, Self]) -> Self:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(data=self.data + other.data,
                    _children=(self, other),
                    _op='+')

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other):  # other + self
        return self + other

    def __sub__(self, other: Union[int, Self]) -> Self:
        return self + (-other)

    def __rsub__(self, other):  # other - self
        return other + (-self)

    def __mul__(self, other: Union[int, Self]) -> Self:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(data=self.data * other.data,
                    _children=(self, other),
                    _op='*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other: Union[int, Self]) -> Self:
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * self.data**(other-1)) * out.grad
        out._backward = _backward

        return out

    def exp(self) -> Self:
        out = Value(data=math.exp(self.data),
                    _children=tuple([self]),
                    _op='exp')

        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def tanh(self) -> Self:
        v = self.data
        out = Value(data=(math.exp(2*v) - 1) / (math.exp(2*v) + 1),
                    _children=tuple([self]),
                    _op='tanh')

        def _backward():
            self.grad += (1 - out.data**2) * out.grad
        out._backward = _backward
        return out

    def backward(self) -> Self:
        # self.grad = 1
        # vs = set([self])
        # while vs:
        #     v = vs.pop()
        #     vs.update(v._prev)
        #     v._backward()
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        # go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1
        for v in reversed(topo):
            v._backward()

    def __repr__(self):
        return f'Value(v={self.data}, grad={self.grad})'
