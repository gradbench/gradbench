# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
#
# Based on: https://github.com/microsoft/ADBench/blob/38cb7931303a830c3700ca36ba9520868327ac87/src/julia/modules/Zygote/ZygoteLSTM.jl

module LSTM

using Enzyme
using Reactant
import GradBench
using ..Compiled: CompiledExperiment

sigmoid(x) = 1 / (1 + exp(-x))

function lstmmodel(weight, bias, hidden, cell, input)
    h = length(hidden)
    gate(i) = (i * h + 1):((i + 1) * h)
    forget = sigmoid.(input .* weight[gate(0)] .+ bias[gate(0)])
    ingate = sigmoid.(hidden .* weight[gate(1)] .+ bias[gate(1)])
    outgate = sigmoid.(input .* weight[gate(2)] .+ bias[gate(2)])
    change = tanh.(hidden .* weight[gate(3)] .+ bias[gate(3)])

    cell2 = cell .* forget .+ ingate .* change
    return outgate .* tanh.(cell2), cell2
end

function lstmpredict(main_params, extra_params, state, input)
    x = input .* extra_params[:, 1]
    columns = []
    for i in 1:2:size(state, 2)
        x, c = lstmmodel(
            main_params[:, i], main_params[:, i + 1], state[:, i], state[:, i + 1], x
        )
        push!(columns, x, c)
    end
    return x .* extra_params[:, 2] .+ extra_params[:, 3], reduce(hcat, columns)
end

# Like `GradBench.LSTM.objective`, but with a loop that is traced rather than
# unrolled.
function objective(main_params, extra_params, state, sequence)
    b, c = size(sequence)
    total = zero(eltype(main_params))
    @trace for t in 1:(c - 1)
        ypred, state = lstmpredict(main_params, extra_params, state, sequence[:, t])
        ynorm = ypred .- log(sum(exp.(ypred)) + 2)
        total = total + sum(sequence[:, t + 1] .* ynorm)
    end
    return -total / (b * (c - 1))
end

function jacobian(main_params, extra_params, state, sequence)
    dmain, dextra, _, _ = Enzyme.gradient(
        Reverse, objective, main_params, extra_params, Const(state), Const(sequence)
    )
    return vcat(vec(dmain), vec(dextra))
end

struct Parser <: GradBench.LSTM.AbstractLSTM end
arguments(input) = (input.main_params, input.extra_params, input.state, input.sequence)

GradBench.register!(
    "lstm", Dict(
        "objective" => CompiledExperiment(objective, Parser(), arguments),
        "jacobian" => CompiledExperiment(jacobian, Parser(), arguments)
    )
)

end # module
