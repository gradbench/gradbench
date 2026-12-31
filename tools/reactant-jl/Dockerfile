FROM julia:1.11.9
# Julia's Manifest.toml files bake in paths.
# We thus want to mirror the directory structure from the repository,
# such that we are able to update the Manifest.toml files directly.
WORKDIR /tools/reactant-jl
RUN julia -e "import Pkg; Pkg.update()"
COPY julia/GradBench /julia/GradBench
# Copy over the minimal files needed to install all dependencies
COPY tools/reactant-jl/Project.toml .
COPY tools/reactant-jl/Manifest.toml .
# Precompile for a generic CPU, as otherwise Julia rejects the precompiled
# packages if the image is run on a different CPU model than it was built on.
# Not set with `ENV`, as the benchmarks themselves should still be compiled for
# the native CPU.
RUN JULIA_CPU_TARGET=generic julia --project=. -e 'import Pkg; Pkg.instantiate()'
# Copy over the rest of the files
COPY tools/reactant-jl /tools/reactant-jl
ENTRYPOINT ["julia", "--project=.", "run.jl"]
LABEL org.opencontainers.image.source=https://github.com/gradbench/gradbench
