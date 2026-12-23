module GMM

using Enzyme
using Reactant
import GradBench
using ..Compiled: CompiledExperiment, batched_mul

function logsumexp(x; dims)
    mx = maximum(x; dims)
    return log.(sum(exp.(x .- mx); dims)) .+ mx
end

# For each element of a d × d lower triangular matrix, the index of its value in
# the concatenation of the diagonal, the strictly lower triangular part in
# column-major order, and a zero.
function triangular_indices(d)
    indices = fill(d + d * (d - 1) ÷ 2 + 1, d, d)
    next = d
    for j in 1:d
        indices[j, j] = j
        for i in (j + 1):d
            indices[i, j] = (next += 1)
        end
    end
    return indices
end

# `C` is the part of the log Wishart prior that depends on neither the parameters
# nor the observations.
function objective(alpha, mu, q, l, x, gamma, C, m)
    d, n = size(x)
    k = length(alpha)

    entries = vcat(exp.(q), l, zero(q[1:1, :]))
    Q = reshape(entries[vec(triangular_indices(d)), :], d, d, k)
    sum_q = sum(q; dims = 1)  # 1 × k

    diffs = reshape(x, d, n, 1) .- reshape(mu, d, 1, k)
    norms = reshape(sum(abs2, batched_mul(Q, diffs); dims = 1), n, k)
    log_terms = transpose(alpha) .+ sum_q .- 0.5 .* norms  # n × k

    likelihood = -n * d * 0.5 * log(2π) + sum(logsumexp(log_terms; dims = 2)) -
        n * sum(logsumexp(alpha; dims = 1))
    prior = -0.5 * gamma^2 * sum(abs2, entries) + m * sum(sum_q) + k * C
    return likelihood + prior
end

function jacobian(alpha, mu, q, l, x, gamma, C, m)
    dalpha, dmu, dq, dl = Enzyme.gradient(
        Reverse, objective,
        alpha, mu, q, l, Const(x), Const(gamma), Const(C), Const(m)
    )
    return (; alpha = dalpha, mu = dmu, q = dq, l = dl)
end

struct Parser <: GradBench.GMM.AbstractGMM end
function arguments(input)
    d = size(input.x, 1)
    (; gamma, m) = input.wishart
    dof = d + m + 1
    C = dof * d * (log(gamma) - 0.5 * log(2)) -
        GradBench.GMM.log_gamma_distrib(0.5 * dof, d)
    q = input.icfs[1:d, :]
    l = input.icfs[(d + 1):end, :]
    return (input.alphas, input.means, q, l, input.x, gamma, C, m)
end

GradBench.register!(
    "gmm", Dict(
        "objective" => CompiledExperiment(objective, Parser(), arguments),
        "jacobian" => CompiledExperiment(jacobian, Parser(), arguments)
    )
)

end # module
