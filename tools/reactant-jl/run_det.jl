module Det

using Enzyme
using Reactant: @allowscalar, @trace
import GradBench
using ..Compiled: CompiledExperiment

# Reactant cannot trace the recursive formulation in `GradBench.Det` in
# reasonable time, as that would unroll it to O(ℓ!) operations. Instead we expand
# all minors of the same size at the same time. No minors are shared, so the amount
# of floating-point work is the same as for the recursive formulation.

# The largest matrix for which all the minors are expanded at once. For larger
# matrices, there is a loop over the ways of choosing columns for the leading rows.
const MAX_BATCHED = 8

"""
Describe the expansion of the first `depth` rows of an n × n matrix.

Element `k` of the first result is a matrix with a column for each way of picking
distinct columns for the first `k - 1` rows. It contains the columns that remain,
in ascending order. The other results are the picked columns, and the sign, of
each way of picking columns for all `depth` rows.
"""
function expansion(n, depth)
    remaining = [reshape(collect(1:n), n, 1)]
    picked = zeros(Int, 0, 1)
    signs = [1.0]
    for k in 1:depth
        R = remaining[end]
        m, count = size(R)
        push!(remaining, stack(vec([R[1:m .!= j, i] for j in 1:m, i in 1:count])))
        picked = vcat(repeat(picked; inner = (1, m)), reshape(R, 1, :))
        signs = vec([isodd(j) ? s : -s for j in 1:m, s in signs])
    end
    return remaining, picked, signs
end

"Determinant of `A`, where `remaining` is as returned by `expansion`."
function det_by_minors(A, remaining)
    n = size(A, 1)
    minors = nothing
    for k in n:-1:1
        R = remaining[k]
        signs = [isodd(j) ? 1.0 : -1.0 for j in 1:size(R, 1)]
        terms = reshape(A[k, :][vec(R)], size(R)) .* signs
        if !isnothing(minors)
            terms = terms .* reshape(minors, size(R))
        end
        minors = sum(terms; dims = 1)
    end
    return sum(minors)
end

"The terms of the determinant with a given choice of columns for the leading rows."
function partial_det(A, remaining, picked, rest, sign)
    leading = length(picked)
    # The transpose of A is stored, so the row is the second index.
    minor = transpose(A[rest, (leading + 1):size(A, 2)])
    d = sign * det_by_minors(minor, remaining)
    for k in 1:leading
        d = d * sum(A[picked[k:k], k])
    end
    return d
end

function primal(A, remaining, picked, rest, signs)
    total = zero(eltype(A))
    @trace for i in 1:length(signs)
        sign = @allowscalar signs[i]
        total = total + partial_det(A, remaining, picked[:, i], rest[:, i], sign)
    end
    return total
end

# As the determinant is a sum, we can differentiate the terms separately, such
# that there is no need to store intermediate results for all of them.
function gradient(A, remaining, picked, rest, signs)
    total = zero(A)
    @trace for i in 1:length(signs)
        sign = @allowscalar signs[i]
        dA = first(
            Enzyme.gradient(
                Reverse, partial_det, A, Const(remaining),
                Const(picked[:, i]), Const(rest[:, i]), Const(sign)
            )
        )
        total = total .+ dA
    end
    return vec(total)
end

struct Parser <: GradBench.Det.AbstractDet end
function arguments(A, ell)
    batched = min(ell, MAX_BATCHED)
    remaining, _, _ = expansion(batched, batched - 1)
    rests, picked, signs = expansion(ell, ell - batched)
    return (reshape(A, ell, ell), Tuple(remaining), picked, rests[end], signs)
end

GradBench.register!(
    "det", Dict(
        "primal" => CompiledExperiment(primal, Parser(), arguments),
        "gradient" => CompiledExperiment(gradient, Parser(), arguments)
    )
)

end # module
