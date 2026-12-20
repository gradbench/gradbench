const MULTITHREADED = "--multithreaded" in ARGS

# XLA sizes its thread pool by the number of CPUs the process may run on, so
# this has to happen before Reactant is loaded.
function pin_to_one_cpu()
    mask = zeros(UInt8, 1024)
    n = @ccall sched_getaffinity(0::Cint, sizeof(mask)::Csize_t, mask::Ptr{UInt8})::Cint
    n < 0 && return
    byte = findfirst(!iszero, mask)
    bit = trailing_zeros(mask[byte])
    fill!(mask, 0x00)
    mask[byte] = 0x01 << bit
    @ccall sched_setaffinity(0::Cint, sizeof(mask)::Csize_t, mask::Ptr{UInt8})::Cint
    return
end

if !MULTITHREADED && Sys.islinux()
    pin_to_one_cpu()
end

import GradBench
using Reactant

Reactant.set_default_backend("cpu")

include("compiled.jl")
include("run_ba.jl")
include("run_det.jl")
include("run_gmm.jl")
include("run_hello.jl")
include("run_ht.jl")
include("run_kmeans.jl")
include("run_llsq.jl")
include("run_lse.jl")
include("run_lstm.jl")
include("run_ode.jl")

GradBench.main("reactant-jl")
