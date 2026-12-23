module KMeans

using Enzyme
import GradBench
using ..Compiled: CompiledExperiment

# Expands the squared distance |c - p|² to |c|² + |p|² - 2c⋅p, such that the bulk
# of the work is a matrix multiplication.
function cost(centroids, points)
    c2 = sum(abs2, centroids; dims = 2)
    p2 = sum(abs2, points; dims = 2)
    dists = c2 .+ transpose(p2) .- 2 .* (centroids * transpose(points))
    return sum(minimum(dists; dims = 1))
end

gradient(centroids, points) =
    first(Enzyme.gradient(Reverse, cost, centroids, Const(points)))

# The Hessian is diagonal, so its product with a vector of ones is the diagonal.
function dir(centroids, points)
    H, J = Enzyme.autodiff(
        ForwardWithPrimal, gradient,
        Duplicated(centroids, one.(centroids)), Const(points)
    )
    return J ./ H
end

struct Parser <: GradBench.KMeans.AbstractKMeans end
arguments(input) = (input.centroids, input.points)

GradBench.register!(
    "kmeans", Dict(
        "cost" => CompiledExperiment(cost, Parser(), arguments),
        "dir" => CompiledExperiment(dir, Parser(), arguments, collect ∘ eachrow)
    )
)

end # module
