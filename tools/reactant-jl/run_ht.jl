# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
#
# Based on: https://github.com/microsoft/ADBench/blob/38cb7931303a830c3700ca36ba9520868327ac87/src/julia/modules/Zygote/ZygoteHT.jl

module HT

using Enzyme
using Reactant
import GradBench
using ..Compiled: CompiledExperiment, batched_mul, traced

# These are vectorised versions of the functions of the same names in
# `GradBench.HT`, where the last dimension is for the bones.

function angle_axis_to_rotation_matrix(angle_axis)
    sqn = sum(abs2, angle_axis)
    nonzero = sqn >= 0.0001^2
    # Avoid dividing by zero in the branch that is not taken, as that would
    # produce NaNs in the derivative.
    n = sqrt(ifelse(nonzero, sqn, one(sqn)))
    x, y, z = (sum(angle_axis[i:i]) / n for i in 1:3)
    s = sin(n)
    c = cos(n)
    R = reshape(
        vcat(
            x * x + (1 - x * x) * c, x * y * (1 - c) + z * s, x * z * (1 - c) - y * s,
            x * y * (1 - c) - z * s, y * y + (1 - y * y) * c, z * y * (1 - c) + x * s,
            x * z * (1 - c) + y * s, y * z * (1 - c) - x * s, z * z + (1 - z * z) * c
        ), 3, 3
    )
    return ifelse.(nonzero, R, [i == j ? 1.0 : 0.0 for i in 1:3, j in 1:3])
end

function euler_angles_to_rotation_matrices(x, y, z)
    cx, sx = cos.(x), sin.(x)
    cy, sy = cos.(y), sin.(y)
    cz, sz = cos.(z), sin.(z)
    o, i = zero(x), one.(x)
    # One row per matrix element, in column-major order.
    elements = vcat(
        cy .* cz, cy .* sz, .-sy, o,
        sx .* sy .* cz .- cx .* sz, cx .* cz .+ sx .* sy .* sz, sx .* cy, o,
        cx .* sy .* cz .+ sx .* sz, cx .* sy .* sz .- sx .* cz, cx .* cy, o,
        o, o, o, i
    )
    return reshape(elements, 4, 4, length(x))
end

# The absolute transformations of all bones at the same depth are computed at the
# same time.
function relatives_to_absolutes(relatives, parents)
    depths = zeros(Int, length(parents))
    for i in eachindex(parents)
        depths[i] = parents[i] == 0 ? 1 : depths[parents[i]] + 1
    end
    order = findall(==(1), depths)
    absolutes = relatives[:, :, order]
    for depth in 2:maximum(depths)
        bones = findall(==(depth), depths)
        positions = [findfirst(==(parents[i]), order) for i in bones]
        level = batched_mul(absolutes[:, :, positions], relatives[:, :, bones])
        absolutes = cat(absolutes, level; dims = 3)
        append!(order, bones)
    end
    return absolutes[:, :, invperm(order)]
end

# For each pose parameter, the index of its value in the concatenation of theta, a
# zero, and a one. See `GradBench.HT.to_pose_params`.
function pose_indices(n_theta, n_bones)
    zero_idx, one_idx = n_theta + 1, n_theta + 2
    cols = 5 + 5 * 4
    indices = fill(zero_idx, 3, 3 + n_bones)
    for i in 1:(3 + n_bones)
        if i == 1
            indices[:, i] = 1:3
        elseif i == 2
            indices[:, i] .= one_idx
        elseif i == 3
            indices[:, i] = 4:6
        elseif i > cols || i == 4 || i % 4 == 1
            # zero
        elseif i % 4 == 2
            indices[1:2, i] = [i + 1, i + 2]
        else
            indices[1, i] = i + 2
        end
    end
    return indices
end

function get_skinned_vertex_positions(theta, model, structure)
    (; parents, is_mirrored) = structure
    n_bones = length(parents)
    n_verts = size(model.base_positions, 2)

    extended = vcat(theta, zero(theta[1:1]), one.(theta[1:1]))
    indices = pose_indices(length(theta), n_bones)
    pose_params = reshape(extended[vec(indices)], size(indices))

    bone_params = pose_params[:, 4:end]
    rotations = euler_angles_to_rotation_matrices(
        bone_params[1:1, :], bone_params[3:3, :], bone_params[2:2, :]
    )
    relatives = batched_mul(model.base_relatives, rotations)
    absolutes = relatives_to_absolutes(relatives, parents)
    transforms = batched_mul(absolutes, model.inverse_base_absolutes)

    # Weighted sum over the bones of the transformed base positions, expressed as
    # a single matrix multiplication.
    weighted = reshape(model.base_positions, 4, 1, n_verts) .*
        reshape(model.weights, 1, n_bones, n_verts)
    positions = reshape(transforms[1:3, :, :], 3, 4 * n_bones) *
        reshape(weighted, 4 * n_bones, n_verts)

    if is_mirrored
        positions = vcat(.-positions[1:1, :], positions[2:3, :])
    end

    R = angle_axis_to_rotation_matrix(pose_params[:, 1])
    return (R .* transpose(pose_params[:, 2])) * positions .+ pose_params[:, 3]
end

# `verts` contains the indices of the vertices that correspond to each point:
# one in the simple case, and the three corners of a triangle in the complicated
# case.
function objective(theta, us, points, verts, model, structure)
    positions = get_skinned_vertex_positions(theta, model, structure)
    hand_points = if structure.complicated
        u1, u2 = transpose(us[:, 1]), transpose(us[:, 2])
        positions[:, verts[1, :]] .* u1 .+
            positions[:, verts[2, :]] .* u2 .+
            positions[:, verts[3, :]] .* (1 .- u1 .- u2)
    else
        positions[:, verts[1, :]]
    end
    return traced(vec(points .- hand_points))
end

# Each point only depends on its own row of `us`, so two directions suffice to
# compute all derivatives with respect to `us`. These come first in the output.
function jacobian(theta, us, points, verts, model, structure)
    n_theta = length(theta)
    n_us = structure.complicated ? 2 : 0

    function directional_derivative(seed)
        dtheta = seed[(n_us + 1):end]
        dus = structure.complicated ? one.(us) .* transpose(seed[1:2]) : zero(us)
        return only(
            Enzyme.autodiff(
                Forward, objective,
                Duplicated(theta, dtheta), Duplicated(us, dus),
                Const(points), Const(verts), Const(model), Const(structure)
            )
        )
    end

    n = n_us + n_theta
    seeds = traced(Float64.((1:n) .== transpose(1:n)))
    J = mapslices(directional_derivative, seeds; dims = 1)
    return permutedims(J, (2, 1))
end

struct Parser <: GradBench.HT.AbstractHT end
function arguments(input)
    (; model, correspondences, points, theta, us) = input
    complicated = !isempty(us)
    verts = if complicated
        reduce(hcat, model.triangles[correspondences])
    else
        reshape(correspondences, 1, :)
    end
    arrays = (;
        base_relatives = stack(model.base_relatives),
        inverse_base_absolutes = stack(model.inverse_base_absolutes),
        model.base_positions,
        model.weights,
    )
    arrays = map(Reactant.to_rarray, arrays)
    structure = (; model.parents, model.is_mirrored, complicated)
    return (theta, us, points, verts, arrays, structure)
end

GradBench.register!(
    "ht", Dict(
        "objective" => CompiledExperiment(objective, Parser(), arguments),
        "jacobian" => CompiledExperiment(jacobian, Parser(), arguments)
    )
)

end # module
