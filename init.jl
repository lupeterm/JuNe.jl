# Loads JuNe for NeoN. NeoN (june.hpp: june::loadJuNe) defines JUNE_GPU in Main first: the GPU its
# Kokkos was built for, :nvidia, :amd or :none. Without it (Julia alone), JuNe detects the GPU on
# first use.
using Pkg
const JUNE_GPU_ = isdefined(Main, :JUNE_GPU) ? Main.JUNE_GPU : :auto
# AMDGPU is only a weak dependency of JuNe: env/amd adds it next to JuNe. Every other build activates
# JuNe's own environment, in which AMDGPU cannot be loaded at all.
Pkg.activate(JUNE_GPU_ === :amd ? joinpath(@__DIR__, "env", "amd") : @__DIR__)
using JuNe
using KernelAbstractions
using ThreadPinning
if JUNE_GPU_ === :amd
    using AMDGPU
end
JUNE_GPU_ in (:nvidia, :amd) && JuNe.select_gpu!(JUNE_GPU_)
