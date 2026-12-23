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
    return (thunk, Ref{Any}(nothing), args...)
end

# Julia only frees the memory of a result when its garbage collector runs, and
# the collector does not see how much memory that is. Left to it, every call
# would write its result to fresh memory. So each call releases the result of
# the previous one, which by then has been converted for output or dropped.
function (::CompiledExperiment)(thunk, previous, args...)
    release(previous[], args)
    ret = thunk(args...)
    previous[] = ret
    return ret
end

const Concrete = Union{Reactant.ConcretePJRTArray, Reactant.ConcretePJRTNumber}

function release(x::Concrete, args)
    # A result can be one of the arguments, returned unchanged.
    any(arg -> arg isa Concrete && any(arg.data .=== x.data), args) && return
    for data in x.data
        Reactant.XLA.free_buffer(data.buffer)
        data.buffer.buffer = C_NULL
    end
    return
end
release(x::Union{Tuple, NamedTuple}, args) = foreach(y -> release(y, args), x)
release(_, args) = nothing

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
