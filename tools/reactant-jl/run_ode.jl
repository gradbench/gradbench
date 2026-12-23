module ODE

using Enzyme
using Reactant
import GradBench
using ..Compiled: CompiledExperiment

ode_fun(x, y) = vcat(x[1:1], x[2:end] .* y[1:(end - 1)])

# Like `GradBench.ODE.Pure.primal`, but with a loop that is traced rather than
# unrolled.
function primal(x, s)
    h = 2.0 / s
    yf = zero(x)
    @trace for _ in 1:s
        k1 = ode_fun(x, yf)
        k2 = ode_fun(x, yf .+ (h / 2) .* k1)
        k3 = ode_fun(x, yf .+ (h / 2) .* k2)
        k4 = ode_fun(x, yf .+ h .* k3)
        yf = yf .+ (h / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    return yf
end

last_component(x, s) = sum(primal(x, s)[end:end])

gradient(x, s) = first(Enzyme.gradient(Reverse, last_component, x, Const(s)))

struct Parser <: GradBench.ODE.AbstractODE end
arguments(x, s) = (x, s)

GradBench.register!(
    "ode", Dict(
        "primal" => CompiledExperiment(primal, Parser(), arguments),
        "gradient" => CompiledExperiment(gradient, Parser(), arguments)
    )
)

end # module
