module Hello

using Enzyme
import GradBench
using ..Compiled: CompiledExperiment

using GradBench.Hello: square

double(x) = only(Enzyme.gradient(Reverse, square, x))

struct Parser <: GradBench.Hello.AbstractHello end
arguments(x) = (Float64(x),)

GradBench.register!(
    "hello", Dict(
        "square" => CompiledExperiment(square, Parser(), arguments),
        "double" => CompiledExperiment(double, Parser(), arguments)
    )
)

end # module
