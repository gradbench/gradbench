# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
#
# Based on: https://github.com/microsoft/ADBench/blob/38cb7931303a830c3700ca36ba9520868327ac87/src/julia/modules/Zygote/ZygoteBA.jl

module BA

using Enzyme
import GradBench
using GradBench.BA: N_CAM_PARAMS, ROT_IDX, C_IDX, F_IDX, X0_IDX, RAD_IDX
using ..Compiled: CompiledExperiment, traced

# These are vectorised versions of the functions of the same names in
# `GradBench.BA`, where each column belongs to one observation.

dot(a, b) = sum(a .* b; dims = 1)

function cross(a, b)
    a1, a2, a3 = a[1:1, :], a[2:2, :], a[3:3, :]
    b1, b2, b3 = b[1:1, :], b[2:2, :], b[3:3, :]
    return vcat(a2 .* b3 .- a3 .* b2, a3 .* b1 .- a1 .* b3, a1 .* b2 .- a2 .* b1)
end

function rodrigues_rotate_point(rot, X)
    sqtheta = dot(rot, rot)
    nonzero = sqtheta .> 1.0e-10
    # Avoid dividing by zero in the branch that is not taken, as that would
    # produce NaNs in the derivative.
    theta = sqrt.(ifelse.(nonzero, sqtheta, one.(sqtheta)))
    costheta = cos.(theta)
    sintheta = sin.(theta)

    w = rot ./ theta
    tmp = dot(w, X) .* (1 .- costheta)
    rotated = X .* costheta .+ cross(w, X) .* sintheta .+ w .* tmp
    return ifelse.(nonzero, rotated, X .+ cross(rot, X))
end

function radial_distort(rad_params, proj)
    rsq = dot(proj, proj)
    return proj .* (1 .+ rad_params[1:1, :] .* rsq .+ rad_params[2:2, :] .* rsq .* rsq)
end

function project(cam, X)
    Xcam = rodrigues_rotate_point(
        cam[ROT_IDX:(ROT_IDX + 2), :], X .- cam[C_IDX:(C_IDX + 2), :]
    )
    distorted = radial_distort(cam[RAD_IDX:(RAD_IDX + 1), :], Xcam[1:2, :] ./ Xcam[3:3, :])
    return distorted .* cam[F_IDX:F_IDX, :] .+ cam[X0_IDX:(X0_IDX + 1), :]
end

# `params` contains the camera, point, and weight of each observation.
function compute_reproj_err(params, feats)
    cam = params[1:N_CAM_PARAMS, :]
    X = params[(N_CAM_PARAMS + 1):(N_CAM_PARAMS + 3), :]
    w = params[(N_CAM_PARAMS + 4):(N_CAM_PARAMS + 4), :]
    return w .* (project(cam, X) .- feats)
end

compute_w_err(w) = 1 .- w .* w

pack(cams, X, w, camIdx, ptIdx) = vcat(cams[:, camIdx], X[:, ptIdx], transpose(w))

function objective(cams, X, w, camIdx, ptIdx, feats)
    params = pack(cams, X, w, camIdx, ptIdx)
    return (; reproj_err = compute_reproj_err(params, feats), w_err = compute_w_err(w))
end

# An observation only affects its own error, so the gradient of the sum of all
# errors contains the derivatives of each of them.
total_reproj_err(params, feats, row) = sum(compute_reproj_err(params, feats)[row:row, :])
total_w_err(w) = sum(compute_w_err(w))

function jacobian(cams, X, w, camIdx, ptIdx, feats)
    n, m, p = size(cams, 2), size(X, 2), length(w)
    params = pack(cams, X, w, camIdx, ptIdx)
    J1, J2 = map((1, 2)) do row
        first(
            Enzyme.gradient(
                Reverse, total_reproj_err, params, Const(feats), Const(row)
            )
        )
    end
    dw = only(Enzyme.gradient(Reverse, total_w_err, w))

    # Zero-based column indices of the nonzero elements.
    w_cols = traced(N_CAM_PARAMS * n + 3 * m .+ (0:(p - 1)))
    block_cols = vcat(
        N_CAM_PARAMS .* (transpose(camIdx) .- 1) .+ (0:(N_CAM_PARAMS - 1)),
        N_CAM_PARAMS * n .+ 3 .* (transpose(ptIdx) .- 1) .+ (0:2),
        transpose(w_cols)
    )
    nnz_per_row = N_CAM_PARAMS + 4

    return (;
        rows = vcat(
            traced(nnz_per_row .* (0:(2 * p))),
            traced(2 * p * nnz_per_row .+ (1:p))
        ),
        cols = vcat(traced(vec(vcat(block_cols, block_cols))), w_cols),
        vals = vcat(traced(vec(vcat(J1, J2))), dw),
    )
end

struct Parser <: GradBench.BA.AbstractBA end
arguments(input) =
    (input.cams, input.X, input.w, input.obs[1, :], input.obs[2, :], input.feats)

function finish_objective((; reproj_err, w_err))
    return Dict(
        "reproj_error" =>
            Dict("elements" => reproj_err[:, 1], "repeated" => size(reproj_err, 2)),
        "w_err" => Dict("element" => w_err[1], "repeated" => length(w_err))
    )
end

GradBench.register!(
    "ba", Dict(
        "objective" =>
            CompiledExperiment(objective, Parser(), arguments, finish_objective),
        "jacobian" =>
            CompiledExperiment(jacobian, Parser(), arguments, GradBench.BA.dedup_jacobian)
    )
)

end # module
