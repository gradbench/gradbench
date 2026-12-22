import torch
from gradbench import wrap


def prepare_input(input):
    return torch.tensor(input["x"], dtype=torch.float64, device="cpu"), input["s"]


def solve(x, steps):
    h = 2.0 / steps
    y = torch.zeros_like(x)
    one = x.new_ones(1)

    def rhs(state):
        return x * torch.cat((one, state[:-1]))

    for _ in range(steps):
        k1 = rhs(y)
        k2 = rhs(y + h * k1 / 2)
        k3 = rhs(y + h * k2 / 2)
        k4 = rhs(y + h * k3)
        y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return y


@wrap.multiple_runs(pre=prepare_input, post=torch.Tensor.tolist)
def primal(input):
    return solve(*input)


@wrap.multiple_runs(pre=prepare_input, post=torch.Tensor.tolist)
def gradient(input):
    x, steps = input
    x = x.detach().requires_grad_()
    return torch.autograd.grad(solve(x, steps)[-1], x)[0]
