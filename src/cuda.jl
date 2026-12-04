# NVIDIA GPUs (CUDA.jl): the backend for JUNE_GPU = :nvidia, NeoN's device pointers as CuArrays and
# the PTX atomics. CUDA.jl is still a hard dependency of JuNe; the AMD counterparts live in the
# extension ext/JuNeAMDGPUExt.jl, which only loads with AMDGPU.

gpu_backend(::Val{:nvidia}) = CUDABackend()
gpu_functional(::Val{:nvidia}) = CUDA.functional()

function ptrToGpu(::CUDABackend, ptr::Ptr{Cvoid}, size, dType)
	ptr == C_NULL && return CuArray{dType}(undef, 0)
	return unsafe_wrap(CuArray, reinterpret(CuPtr{dType}, ptr), Int64(size); own = false)
end

# fp64 and fp32 in global memory: LLVM's atomicrmw keeps a result register, which ptxas emits as an
# ATOMG (L2 sends the old value back) instead of the fire-and-forget REDG that Kokkos' atomic_add/sub
# compile to; the PTX red instruction states that the result is not needed. Methods of relaxed_add!
# for CuDeviceArray (address space 1, global), so another vendor's device arrays never reach the PTX.
@inline relaxed_add!(a::CuDeviceArray{Float64,N,1}, i, val) where {N} = red_global_add!(pointer(a, i), Float64(val))
@inline relaxed_add!(a::CuDeviceArray{Float32,N,1}, i, val) where {N} = red_global_add!(pointer(a, i), Float32(val))

@inline red_global_add!(ptr::Core.LLVMPtr{Float64,1}, val::Float64) = Base.llvmcall("""
    call void asm sideeffect "red.relaxed.gpu.global.add.f64 [\$0], \$1;", "l,d,~{memory}"(i64 %0, double %1)
    ret void""", Cvoid, Tuple{UInt64,Float64}, reinterpret(UInt64, ptr), val)
@inline red_global_add!(ptr::Core.LLVMPtr{Float32,1}, val::Float32) = Base.llvmcall("""
    call void asm sideeffect "red.relaxed.gpu.global.add.f32 [\$0], \$1;", "l,f,~{memory}"(i64 %0, float %1)
    ret void""", Cvoid, Tuple{UInt64,Float32}, reinterpret(UInt64, ptr), val)
