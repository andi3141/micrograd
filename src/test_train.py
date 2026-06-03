from tools.mlp import MLP

m = MLP(3, [4, 4, 1])

xs = [[2, 3, -1],
      [3, -1, 0.5],
      [0.5, 1, 1],
      [1, 1, -1]]
ys = [1, -1, -1, 1.0]

for k in range(500):

    # forward pass
    y_hats = [m(x) for x in xs]
    loss = sum((y_hat - y) ** 2 for y_hat, y in zip(y_hats, ys))

    # zero grad
    for p in m.parameters():
        p.grad = 0.0

    # backward pass
    loss.backward()

    print(k, loss)

    # gradient step
    for p in m.parameters():
        p.data += -0.05 * p.grad


print(y_hats)