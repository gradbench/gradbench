# Reactant.jl

[Reactant.jl][] compiles [Julia][] functions to [MLIR][], optimises them, and
runs them using [XLA][]. Derivatives are computed on the MLIR level by
[Enzyme][], using the same interface as [Enzyme.jl](/tools/enzyme-jl).

## Commentary

Reactant works by tracing: a function is run once with special arrays that
record the operations performed on them, and the result is then compiled for the
specific shapes of its inputs. This has some consequences for how the evals are
implemented:

- Most primal functions are vectorised variants of the ones in the shared
  [GradBench.jl](/julia) library, written using operations on whole arrays.
  Sequential loops use `@trace`, as they would otherwise be unrolled.

- Compilation takes place for each input, and is reported as part of the
  `preprocess` timing, not the `evaluate` timings.

- In `det`, the recursive formulation cannot be traced without unrolling it
  completely. Instead, all minors of the same size are expanded at the same
  time. No minors are shared, so the amount of floating-point work is unchanged.
  The tables that describe which columns belong to each minor are computed
  during preprocessing.

- In `ht`, the Jacobian is computed using forward mode, vectorised over all
  directions.

The `particle` and `saddle` evals have not been implemented yet.

### Multithreading

XLA automatically takes advantage of multiple threads. However, unless the
`--multithreaded` flag is passed, the tool constrains the process to use only a
single core.

### GPUs

Reactant also supports GPUs and TPUs, but this tool always uses the CPU.

## Running outside of Docker

[See the general instructions.](/julia/#running-outside-of-docker)

[enzyme]: https://enzyme.mit.edu/
[julia]: https://julialang.org/
[mlir]: https://mlir.llvm.org/
[reactant.jl]: https://github.com/EnzymeAD/Reactant.jl
[xla]: https://openxla.org/xla
