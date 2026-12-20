module LLSQ

using Enzyme
using Reactant: @allowscalar, @trace
import GradBench
using ..Compiled: CompiledExperiment

# Like `GradBench.LLSQ.primal`, but with the loops interchanged, such that the
# loop over `x` is the outer one and its body is vectorised. The polynomials are
# evaluated with Horner's scheme, as reverse mode then does not have to store a
# vector of powers for each iteration. `is` is the vector `0:(n - 1)`.
function primal(x, is)
    n = length(is)
    m = length(x)
    ti = -1 .+ (is .* 2) ./ (n - 1)
    poly = zero(ti)
    @trace for j in 1:m
        poly = poly .* ti .+ (@allowscalar x[m - j + 1])
    end
    return sum(abs2, sign.(ti) .- poly) / 2
end

gradient(x, is) = first(Enzyme.gradient(Reverse, primal, x, Const(is)))

struct Parser <: GradBench.LLSQ.AbstractLLSQ end
arguments(input) = (input.x, collect(Float64, 0:(input.n - 1)))

GradBench.register!(
    "llsq", Dict(
        "primal" => CompiledExperiment(primal, Parser(), arguments),
        "gradient" => CompiledExperiment(gradient, Parser(), arguments)
    )
)

end # module
