"""Tune once, then apply the selected plan to new activations."""

from dataclasses import replace

import torch

from dop import Dispatcher, Layout, Problem, reference


def main():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(7)

    def draw(*shape):
        return torch.randn(*shape, generator=rng)

    ids = [2, 2, 0, 1, 1, 1, 2]
    problem = Problem(
        x=draw(7, 32),
        a=draw(3, 32, 4),
        b=draw(3, 4, 64),
        layout=Layout.from_ids(ids),
        residual=draw(7, 64),
        scale=0.25,
    )
    dispatch = Dispatcher(backend="torch")
    for _ in range(2):
        problem = replace(problem, x=draw(7, 32))
        torch.testing.assert_close(
            dispatch(problem), reference(problem, precise=True), rtol=2e-4, atol=2e-5
        )
    print("Selected plan", dispatch.results[problem.key]["plan"])


if __name__ == "__main__":
    main()
