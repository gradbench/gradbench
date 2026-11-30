# Fortran implementations

This directory contains Fortran implementations of the primal functions of some
evals, in `evals/`. They are shared by tools that differentiate Fortran code,
such as [enzyme-fortran](/tools/enzyme-fortran), so that those tools all start
from the same source. Each file follows the C++ reference implementation in
[`cpp/gradbench/evals`](/cpp/gradbench/evals), and the gradients computed from
it are validated by the eval like those of any other tool.
