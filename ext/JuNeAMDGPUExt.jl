# JuNe on AMD GPUs through AMDGPU.jl (ROCm): loaded only when AMDGPU is loaded next to JuNe, i.e. for
# JUNE_GPU = :amd (init.jl activates env/amd for it); a CUDA build never loads AMDGPU. The kernels are
# KernelAbstractions kernels and run unchanged on the ROCBackend; the atomics take JuNe's generic
# relaxed_add! (LLVM atomicrmw fadd monotonic), the NVIDIA PTX stays with CuDeviceArray.
module JuNeAMDGPUExt

using JuNe
using AMDGPU

JuNe.gpu_backend(::Val{:amd}) = AMDGPU.ROCBackend()
JuNe.gpu_functional(::Val{:amd}) = AMDGPU.functional()

# NeoN's (HIP) device pointers as ROCArrays; AMDGPU asks HIP for the memory type itself
function JuNe.ptrToGpu(::AMDGPU.ROCBackend, ptr::Ptr{Cvoid}, size, dType)
    ptr == C_NULL && return ROCArray{dType}(undef, 0)
    return unsafe_wrap(ROCArray, Ptr{dType}(ptr), Int(size); own = false)
end

end
