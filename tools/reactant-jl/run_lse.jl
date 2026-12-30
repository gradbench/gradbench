module LSE

using Enzyme
import GradBench
using ..Compiled: CompiledExperiment

function logsumexp(x)
    xmax = maximum(x)
    return xmax + log(sum(exp.(x .- xmax)))
end

gradient(x) = only(Enzyme.gradient(Reverse, logsumexp, x))

struct Parser <: GradBench.LSE.AbstractLSE end
arguments(input) = (input.x,)

GradBench.register!(
    "lse", Dict(
        "primal" => CompiledExperiment(logsumexp, Parser(), arguments),
        "gradient" => CompiledExperiment(gradient, Parser(), arguments)
    )
)

end # module
