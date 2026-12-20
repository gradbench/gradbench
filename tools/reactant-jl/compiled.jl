# Infrastructure shared by all the evals.
module Compiled

import GradBench
using Reactant

"""
    CompiledExperiment(f, parser, arguments, finish = identity)

Run `f`, compiled with Reactant.

The message is parsed by the existing `GradBench.preprocess` method for
`parser`, and `arguments` turns the result into a tuple of arguments for `f`.
Arrays and floating-point numbers among them become inputs of the compiled
program, while all other values (e.g. integers) are compile-time constants.
Compilation is part of preprocessing. `finish` is applied to the result after it
has been converted to ordinary Julia values.
"""
struct CompiledExperiment{F, P <: GradBench.Experiment, A, G} <: GradBench.Experiment
    f::F
    parser::P
    arguments::A
    finish::G
end

CompiledExperiment(f, parser, arguments) = CompiledExperiment(f, parser, arguments, identity)

to_device(x::AbstractArray) = Reactant.to_rarray(x)
to_device(x::AbstractFloat) = Reactant.to_rarray(x; track_numbers = true)
to_device(x::Tuple) = map(to_device, x)
to_device(x) = x

to_host(x::AbstractArray) = Array(x)
to_host(x::Number) = Float64(x)
to_host(x::Union{Tuple, NamedTuple}) = map(to_host, x)

function GradBench.preprocess(e::CompiledExperiment, message)
    parsed = GradBench.preprocess(e.parser, message)
    args = map(to_device, e.arguments(parsed...))
    f = e.f
    # `sync` makes calls wait for the result, without which we would only
    # measure how long it takes to launch the computation.
    thunk = @compile sync = true f(args...)
    return (thunk, args...)
end

(::CompiledExperiment)(thunk, args...) = thunk(args...)

GradBench.postprocess(e::CompiledExperiment, ret) = e.finish(to_host(ret))

"""
Turn a constant or a lazy wrapper, such as a range or a reshaped array, into a
plain traced array. Some operations would otherwise handle each element separately.
"""
traced(x) = Reactant.promote_to(Reactant.TracedRArray, x)

"Batched matrix multiplication, where the last dimension is the batch."
function batched_mul(A, B)
    C = Reactant.Ops.dot_general(
        traced(A), traced(B);
        contracting_dimensions = ([2], [1]),
        batching_dimensions = ([3], [3])
    )
    return permutedims(C, (2, 3, 1))
end

end # module
