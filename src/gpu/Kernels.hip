#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <dxgi.h>
#pragma comment(lib, "dxgi.lib")
#endif

#include "../../include/ai/gpu/DeviceABI.h"

/*
    The HIP backend. The only translation unit hipcc compiles.

    Two things about this card in particular:

    - gfx1100 / gfx1150 are RDNA3 / 3.5, and RDNA runs wave32, not the wave64 that almost
      every AMD kernel you will read online assumes. A cross-wave reduction
      written for 64 lanes does not crash here, it just silently sums the
      wrong half. warpSize is used rather than a literal so the mistake
      cannot be made, and the launch is sized against it.

    - bfloat16 needs no conversion instruction. It is the top 16 bits of a
      float32, so widening is a shift into the high half - the same
      __uint_as_float(bits << 16) the CPU kernel does. Nothing is lost that
      the checkpoint ever had.
*/

namespace ai {
namespace gpu {

namespace {

constexpr int BLOCK     = 256;
constexpr int MAX_WAVES = BLOCK / 32;     // wave32; a wave64 device uses fewer

/* ========================================================================= //
    Context

    Device selection and the scratch buffers that hold activations for the
    duration of a call. Allocated once and grown, never per matmul: hipMalloc
    serialises against the device and a token issues several hundred of these.
// ========================================================================= */

struct Context {
    bool        ok = false;
    std::string name;
    std::string error;

    /*
        One lock around every trip to the card.

        The scratch buffers below and the stream the kernels run on are
        shared by the whole process, and the mixture-of-experts block calls
        apply() from eight threads at once - one per chosen expert. Without
        this, thread A stages its activations, thread B overwrites them
        before A's kernel has read them, and the model answers in garbage
        that happens to end its turn. The dense path never saw it because
        it only ever calls from one thread.

        Serialising costs nothing real: the card is one device, every
        dispatch already synchronises on its own result, and the threads
        were there for the CPU experts, which still run in parallel.
    */
    std::mutex  gate;

    size_t         allocated = 0;
    AiGpuCounters  stats{};

    /* lanes per wave, read from the device rather than assumed: the
       wave-per-row kernels size their grid by it */
    int    warp = 32;

    /*
        The memory set aside for this GPU alone, or 0 when unknown.

        On an integrated GPU, hipMemGetInfo reports the BIOS carve-out PLUS
        the "shared GPU memory" Windows lends out of system RAM - 45 GB on
        a 64 GB 890M laptop with a 32 GB carve-out. Anything allocated past
        the carve-out comes out of the same RAM the CPU side is using, which
        is exactly what offloading was meant to avoid. The total and free
        figures below are clamped to this, so every budget built on them
        stops at the carve-out.
    */
    size_t dedicated = 0;

    void*  scratchIn      = nullptr;
    size_t scratchInBytes = 0;
    void*  scratchOut      = nullptr;
    size_t scratchOutBytes = 0;

    /*
        Pinned host staging for the same two buffers. hipMemcpy from
        ordinary pageable memory goes through a driver bounce buffer and a
        handshake per call - milliseconds on Windows, on a 16 KB vector.
        From page-locked memory the copy engine reads it directly. If the
        driver refuses to pin, dispatch falls back to the pageable copy.
    */
    void*  hostIn       = nullptr;
    size_t hostInBytes  = 0;
    void*  hostOut      = nullptr;
    size_t hostOutBytes = 0;

    static Context& instance() {
        static Context ctx;
        return ctx;
    }

    Context() {
        int count = 0;
        if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
            error = "no HIP device found";
            return;
        }
        if (hipSetDevice(0) != hipSuccess) {
            error = "hipSetDevice(0) failed";
            return;
        }

        hipDeviceProp_t props{};
        if (hipGetDeviceProperties(&props, 0) != hipSuccess) {
            error = "hipGetDeviceProperties failed";
            return;
        }

        name = props.name;
        warp = props.warpSize > 0 ? props.warpSize : 32;
        if (props.integrated) dedicated = dedicatedMemory(props);
        ok   = true;
    }

    /*
        dedicatedMemory(props):
        - the DXGI adapter's DedicatedVideoMemory, found by LUID - the one
          identifier HIP and DXGI share on Windows - or by name when the
          LUID is blank. 0 anywhere else, which leaves the HIP figures as
          they are
    */
    static size_t dedicatedMemory(const hipDeviceProp_t& props) {
#ifdef _WIN32
        IDXGIFactory1* factory = nullptr;
        if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))))
            return 0;

        LUID luid{};
        static_assert(sizeof(luid) == sizeof(props.luid), "LUID layout");
        std::memcpy(&luid, props.luid, sizeof(luid));
        const bool haveLuid = luid.LowPart != 0 || luid.HighPart != 0;

        size_t found = 0;
        IDXGIAdapter1* adapter = nullptr;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            const bool described = SUCCEEDED(adapter->GetDesc1(&desc));
            adapter->Release();
            if (!described) continue;

            bool match = haveLuid && desc.AdapterLuid.LowPart == luid.LowPart
                                  && desc.AdapterLuid.HighPart == luid.HighPart;
            if (!haveLuid) {
                char narrow[128] = {};
                WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, narrow, sizeof(narrow) - 1, nullptr, nullptr);
                match = std::strcmp(narrow, props.name) == 0;
            }
            if (match) { found = desc.DedicatedVideoMemory; break; }
        }
        factory->Release();
        return found;
#else
        (void)props;
        return 0;
#endif
    }

    ~Context() {
        if (scratchIn)  (void)hipFree(scratchIn);
        if (scratchOut) (void)hipFree(scratchOut);
        if (hostIn)     (void)hipHostFree(hostIn);
        if (hostOut)    (void)hipHostFree(hostOut);
    }

    float* growIn(size_t bytes)  { return grow(scratchIn,  scratchInBytes,  bytes); }
    float* growOut(size_t bytes) { return grow(scratchOut, scratchOutBytes, bytes); }

    float* growHostIn(size_t bytes)  { return growHost(hostIn,  hostInBytes,  bytes); }
    float* growHostOut(size_t bytes) { return growHost(hostOut, hostOutBytes, bytes); }

private:
    static float* growHost(void*& slot, size_t& held, size_t bytes) {
        if (held >= bytes) return static_cast<float*>(slot);

        if (slot) { (void)hipHostFree(slot); slot = nullptr; held = 0; }

        void* fresh = nullptr;
        if (hipHostMalloc(&fresh, bytes, hipHostMallocDefault) != hipSuccess) return nullptr;

        slot = fresh;
        held = bytes;
        return static_cast<float*>(slot);
    }

    float* grow(void*& slot, size_t& held, size_t bytes) {
        if (held >= bytes) return static_cast<float*>(slot);

        if (slot) { (void)hipFree(slot); allocated -= held; slot = nullptr; held = 0; }

        void* fresh = nullptr;
        if (hipMalloc(&fresh, bytes) != hipSuccess) {
            error = "hipMalloc failed for " + std::to_string(bytes) + " scratch bytes";
            return nullptr;
        }

        slot = fresh;
        held = bytes;
        allocated += bytes;
        return static_cast<float*>(slot);
    }
};


/* ========================================================================= //
    Reduction
// ========================================================================= */

__device__ __forceinline__ float widenBF16(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

/*
    blockSum(v):
    - reduces one value per thread down to a single value in thread 0.
      Within a wave the shuffle needs no barrier at all - lanes advance in
      lockstep - so only the cross-wave step touches LDS. With BLOCK 256 on
      wave32 that is eight partials, summed serially by one thread, which is
      cheaper than a second shuffle round for eight values
*/
__device__ __forceinline__ float blockSum(float v) {
    __shared__ float partial[MAX_WAVES];

    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        v += __shfl_down(v, offset);

    const int wave = static_cast<int>(threadIdx.x) / warpSize;
    const int lane = static_cast<int>(threadIdx.x) % warpSize;

    if (lane == 0) partial[wave] = v;
    __syncthreads();

    if (threadIdx.x != 0) return 0.0f;

    const int waves = static_cast<int>(blockDim.x) / warpSize;
    float sum = 0.0f;
    for (int i = 0; i < waves; ++i) sum += partial[i];
    return sum;
}


/*
    waveSum(v):
    - the in-wave half of blockSum, and all a wave-per-row kernel needs.
      xor rather than down, so every lane ends with the total; no LDS, no
      barrier
*/
__device__ __forceinline__ float waveSum(float v) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        v += __shfl_xor(v, offset);
    return v;
}

__device__ __forceinline__ int waveRow() {
    return static_cast<int>(blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize);
}

__device__ __forceinline__ int waveLane() {
    return static_cast<int>(threadIdx.x % warpSize);
}

/* the two bfloat16 halves of a little-endian 32-bit word, widened */
__device__ __forceinline__ float bf16Lo(uint32_t word) { return __uint_as_float(word << 16); }
__device__ __forceinline__ float bf16Hi(uint32_t word) { return __uint_as_float(word & 0xFFFF0000u); }

/* four int8 codes packed in a word, dotted with four activations */
__device__ __forceinline__ float dotI8(const float4 x, uint32_t word) {
    return x.x * float(static_cast<int8_t>(word))
         + x.y * float(static_cast<int8_t>(word >> 8))
         + x.z * float(static_cast<int8_t>(word >> 16))
         + x.w * float(static_cast<int8_t>(word >> 24));
}


/* ========================================================================= //
    GEMV

    One WAVE per output column, BLOCK / warpSize columns per block; grid.y
    is the row of A. During generation grid.y is 1.

    The first version gave each output column a whole 256-thread block.
    At K = 4096 bf16 that is 8 KB per block: every thread issued four loads,
    then the block paid a shuffle round, an LDS round-trip, a barrier and a
    serial sum - and the card spent more time retiring and launching blocks
    than streaming weights. It measured ~35 GB/s on the 890M, half the CPU.

    Here a wave owns a row, each lane loads 16 bytes per step (eight bf16,
    sixteen int8, four f32), and the reduction is five shuffles with no
    barrier at all. The loop is unrolled so several 16-byte loads are in
    flight per lane: a memory-bound kernel is limited by outstanding
    requests, not by the arithmetic between them.

    The activations are re-read by every wave, but they are K floats - 16 KB
    at K = 4096 - and stay in L2; the weights are what come from DRAM.
// ========================================================================= */

/*
    gemvBF16Wave:
    - one uint4 is eight bf16 weights against two float4 of activations.
      Requires K % 8 == 0, which also makes every row start 16-byte aligned;
      checked on the host, with the scalar kernel for anything else
*/
__global__ __launch_bounds__(BLOCK)
void gemvBF16Wave(const float* __restrict__ A, const uint16_t* __restrict__ B,
                  float* __restrict__ C, int K, int N) {
    const int j = waveRow();
    if (j >= N) return;                 // whole wave leaves together

    const int i    = blockIdx.y;
    const int lane = waveLane();

    const uint4*  w = reinterpret_cast<const uint4*>(B + static_cast<size_t>(j) * K);
    const float4* a = reinterpret_cast<const float4*>(A + static_cast<size_t>(i) * K);

    const int eights = K >> 3;
    float acc0 = 0.0f, acc1 = 0.0f;

    #pragma unroll 4
    for (int e = lane; e < eights; e += warpSize) {
        const uint4  p  = w[e];
        const float4 x0 = a[2 * e];
        const float4 x1 = a[2 * e + 1];
        acc0 += x0.x * bf16Lo(p.x) + x0.y * bf16Hi(p.x)
              + x0.z * bf16Lo(p.y) + x0.w * bf16Hi(p.y);
        acc1 += x1.x * bf16Lo(p.z) + x1.y * bf16Hi(p.z)
              + x1.z * bf16Lo(p.w) + x1.w * bf16Hi(p.w);
    }

    const float total = waveSum(acc0 + acc1);
    if (lane == 0) C[static_cast<size_t>(i) * N + j] = total;
}

__global__ __launch_bounds__(BLOCK)
void gemvBF16Scalar(const float* __restrict__ A, const uint16_t* __restrict__ B,
                    float* __restrict__ C, int K, int N) {
    const int j = blockIdx.x;
    const int i = blockIdx.y;

    const uint16_t* w = B + static_cast<size_t>(j) * K;
    const float*    a = A + static_cast<size_t>(i) * K;

    float acc = 0.0f;
    for (int t = threadIdx.x; t < K; t += BLOCK)
        acc += a[t] * widenBF16(w[t]);

    const float total = blockSum(acc);
    if (threadIdx.x == 0) C[static_cast<size_t>(i) * N + j] = total;
}

/*
    Q8: int8 codes with one float scale per block of 32 along K.

    Per block rather than per row, which costs an eighth of a byte per
    weight and halves the error - a row's worth of dynamic range is set by
    its largest outlier, and at 255 levels that still leaves the quiet
    weights on far fewer steps than a block scale would give them.

    The scale therefore cannot come out of the whole reduction the way it
    could for a row scale. It does not need to: a lane's sixteen codes are
    one half of one block, so lane step e wants scales[e / 2] - one load
    per sixteen weights. K % 32 == 0 is enforced on the host, which also
    makes every row start 16-byte aligned.
*/
__global__ __launch_bounds__(BLOCK)
void gemvQ8Wave(const float* __restrict__ A, const int8_t* __restrict__ B,
                const float* __restrict__ scales, float* __restrict__ C,
                int K, int N) {
    const int j = waveRow();
    if (j >= N) return;

    const int i      = blockIdx.y;
    const int lane   = waveLane();
    const int blocks = K / 32;

    const uint4*  w = reinterpret_cast<const uint4*>(B + static_cast<size_t>(j) * K);
    const float*  s = scales + static_cast<size_t>(j) * blocks;
    const float4* a = reinterpret_cast<const float4*>(A + static_cast<size_t>(i) * K);

    const int sixteens = K >> 4;
    float acc = 0.0f;

    #pragma unroll 4
    for (int e = lane; e < sixteens; e += warpSize) {
        const uint4 p = w[e];
        const float part = dotI8(a[4 * e],     p.x) + dotI8(a[4 * e + 1], p.y)
                         + dotI8(a[4 * e + 2], p.z) + dotI8(a[4 * e + 3], p.w);
        acc += part * s[e >> 1];
    }

    const float total = waveSum(acc);
    if (lane == 0) C[static_cast<size_t>(i) * N + j] = total;
}

/*
    Q4: 32 codes per block, one float scale each, two codes per byte.

    One 16-byte load brings in a whole block - uint4 is exactly 32 nibbles.
    Byte i carries weight i and weight i+16, so the two nibbles of a byte
    land sixteen apart rather than side by side; see quantiseQ4 for why the
    layout is shaped for the CPU's benefit rather than this kernel's.

    The scale multiplies the block's partial sum rather than each weight,
    so the arithmetic cost of blocking is one extra multiply per 32 codes.
    Against 16 bytes of memory traffic that is free.
*/
__global__ __launch_bounds__(BLOCK)
void gemvQ4(const float* __restrict__ A, const uint8_t* __restrict__ B,
            const float* __restrict__ scales, float* __restrict__ C,
            int K, int N) {
    const int j = waveRow();
    if (j >= N) return;

    const int i      = blockIdx.y;
    const int lane   = waveLane();
    const int blocks = K / 32;

    const uint8_t* w = B + static_cast<size_t>(j) * (K / 2);
    const float*   s = scales + static_cast<size_t>(j) * blocks;
    const float*   a = A + static_cast<size_t>(i) * K;

    float acc = 0.0f;

    #pragma unroll 2
    for (int b = lane; b < blocks; b += warpSize) {
        const uint4  packed = reinterpret_cast<const uint4*>(w)[b];
        const float* x      = a + b * 32;

        const unsigned words[4] = { packed.x, packed.y, packed.z, packed.w };

        float partial = 0.0f;
        for (int word = 0; word < 4; ++word) {
            unsigned bits = words[word];
            for (int k = 0; k < 4; ++k) {
                const unsigned byte = bits & 0xFFu;
                const int      i    = word * 4 + k;
                partial += x[i]      * float(int(byte & 0xFu) - 8);
                partial += x[i + 16] * float(int(byte >> 4) - 8);
                bits >>= 8;
            }
        }

        acc += partial * s[b];
    }

    const float total = waveSum(acc);
    if (lane == 0) C[static_cast<size_t>(i) * N + j] = total;
}

/*
    Q3 and Q2: asymmetric codes, w = minimum + scale * code, with the f16
    scale in the low half of the block's 32-bit slot and the f16 minimum in
    the high half. Per block that is
        scale * sum(x * code) + minimum * sum(x)
    so the offset costs one extra running sum, not a multiply per weight.

    Q2 is 8 bytes a block: byte j holds codes j, j+8, j+16, j+24 at bits
    0, 2, 4, 6. Q3 adds a 32-bit word after those eight bytes whose bit w is
    code w's third bit, 12 bytes a block. Neither is 16-byte aligned per
    block (Q3 is not even 4-byte aligned past the first), so they are read
    a byte at a time; at 8-12 bytes per 32 weights the kernel is nowhere
    near bandwidth-bound on the decode anyway.
*/
template <int BITS>
__global__ __launch_bounds__(BLOCK)
void gemvLow(const float* __restrict__ A, const uint8_t* __restrict__ B,
             const uint32_t* __restrict__ slots, float* __restrict__ C,
             int K, int N) {
    const int j = waveRow();
    if (j >= N) return;

    const int i      = blockIdx.y;
    const int lane   = waveLane();
    const int blocks = K / 32;
    constexpr int BYTES = 4 * BITS;

    const uint8_t*  w = B + static_cast<size_t>(j) * blocks * BYTES;
    const uint32_t* s = slots + static_cast<size_t>(j) * blocks;
    const float*    a = A + static_cast<size_t>(i) * K;

    float acc = 0.0f;

    for (int b = lane; b < blocks; b += warpSize) {
        const uint8_t* in = w + static_cast<size_t>(b) * BYTES;
        const float*   x  = a + b * 32;
        unsigned high = 0;
        if (BITS == 3)
            high = unsigned(in[8]) | (unsigned(in[9]) << 8)
                 | (unsigned(in[10]) << 16) | (unsigned(in[11]) << 24);

        float weighted = 0.0f, plain = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const unsigned byte = in[k];
            for (int g = 0; g < 4; ++g) {
                const int idx = g * 8 + k;
                unsigned code = (byte >> (2 * g)) & 3u;
                if (BITS == 3) code |= ((high >> idx) & 1u) << 2;
                weighted += x[idx] * float(code);
                plain    += x[idx];
            }
        }

        const uint32_t slot = s[b];
        const float scale   = __half2float(__ushort_as_half(static_cast<unsigned short>(slot & 0xFFFFu)));
        const float minimum = __half2float(__ushort_as_half(static_cast<unsigned short>(slot >> 16)));
        acc += scale * weighted + minimum * plain;
    }

    const float total = waveSum(acc);
    if (lane == 0) C[static_cast<size_t>(i) * N + j] = total;
}

__global__ __launch_bounds__(BLOCK)
void gemvF32Wave(const float* __restrict__ A, const float* __restrict__ B,
                 float* __restrict__ C, int K, int N) {
    const int j = waveRow();
    if (j >= N) return;

    const int i    = blockIdx.y;
    const int lane = waveLane();

    const float4* w = reinterpret_cast<const float4*>(B + static_cast<size_t>(j) * K);
    const float4* a = reinterpret_cast<const float4*>(A + static_cast<size_t>(i) * K);

    const int quads = K >> 2;
    float acc = 0.0f;

    #pragma unroll 4
    for (int q = lane; q < quads; q += warpSize) {
        const float4 wv = w[q];
        const float4 xv = a[q];
        acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    }

    const float total = waveSum(acc);
    if (lane == 0) C[static_cast<size_t>(i) * N + j] = total;
}

__global__ __launch_bounds__(BLOCK)
void gemvF32Scalar(const float* __restrict__ A, const float* __restrict__ B,
                   float* __restrict__ C, int K, int N) {
    const int j = blockIdx.x;
    const int i = blockIdx.y;

    const float* w = B + static_cast<size_t>(j) * K;
    const float* a = A + static_cast<size_t>(i) * K;

    float acc = 0.0f;
    for (int t = threadIdx.x; t < K; t += BLOCK)
        acc += a[t] * w[t];

    const float total = blockSum(acc);
    if (threadIdx.x == 0) C[static_cast<size_t>(i) * N + j] = total;
}


/*
    waveGrid(N, M):
    - grid for the wave-per-row kernels: BLOCK / warpSize output columns per
      block, rounded up, the kernels dropping the waves past N
*/
inline dim3 waveGrid(size_t N, size_t M) {
    const size_t rows = static_cast<size_t>(BLOCK / Context::instance().warp);
    return dim3(static_cast<unsigned>((N + rows - 1) / rows), static_cast<unsigned>(M));
}

using Clock = std::chrono::steady_clock;

inline double since(const Clock::time_point& t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

/*
    dispatch(...):
    - the shared half of both entry points: stage A in, launch, bring C back.
      Timed either side of a device synchronise so the kernel and the bus are
      measured apart rather than as one lump
*/
template <typename Launch>
void dispatch(const float* A, float* C, size_t M, size_t K, size_t N, Launch launch) {
    Context& ctx = Context::instance();
    if (!ctx.ok) return;

    std::lock_guard<std::mutex> lock(ctx.gate);

    const size_t inBytes  = M * K * sizeof(float);
    const size_t outBytes = M * N * sizeof(float);

    float* dA = ctx.growIn(inBytes);
    float* dC = ctx.growOut(outBytes);
    if (!dA || !dC) return;

    /* null if the driver would not pin; the copies then go from A and to C */
    float* hA = ctx.growHostIn(inBytes);
    float* hC = ctx.growHostOut(outBytes);

    Clock::time_point mark = Clock::now();
    const float* source = A;
    if (hA) { std::memcpy(hA, A, inBytes); source = hA; }
    if (hipMemcpy(dA, source, inBytes, hipMemcpyHostToDevice) != hipSuccess) {
        ctx.error = "hipMemcpy host to device failed";
        return;
    }
    ctx.stats.transferSeconds += since(mark);
    ctx.stats.hostToDeviceBytes += inBytes;

    mark = Clock::now();
    launch(dA, dC);
    if (hipDeviceSynchronize() != hipSuccess) {
        ctx.error = "kernel launch failed: ";
        ctx.error += hipGetErrorString(hipGetLastError());
        return;
    }
    ctx.stats.kernelSeconds += since(mark);
    ++ctx.stats.launches;

    mark = Clock::now();
    if (hipMemcpy(hC ? hC : C, dC, outBytes, hipMemcpyDeviceToHost) != hipSuccess) {
        ctx.error = "hipMemcpy device to host failed";
        return;
    }
    if (hC) std::memcpy(C, hC, outBytes);
    ctx.stats.transferSeconds += since(mark);
    ctx.stats.deviceToHostBytes += outBytes;
}

} // !namespace


/* ========================================================================= //
    Interface

    The C entry points declared in DeviceABI.h, and the only symbols this
    translation unit exports. Everything above stays C++ and stays private
    to this file; nothing with a mangled name crosses out.

    That is what lets hipcc compile this on Windows - where it targets the
    MSVC ABI - and MinGW g++ link against the result. The bodies are the
    same ones the C++ interface had; only the signatures changed, from
    Buffer& to void* and from std::string to const char*.
// ========================================================================= */

extern "C" {

AI_GPU_ABI int aigpu_available(void) { return Context::instance().ok ? 1 : 0; }

/*
    Borrowed pointers into the context's own strings. The caller copies
    immediately - see Device.hpp - so these only have to outlive the call,
    and a std::string never leaves this translation unit.
*/
AI_GPU_ABI const char* aigpu_device_name(void) {
    return Context::instance().name.c_str();
}

AI_GPU_ABI const char* aigpu_last_error(void) {
    return Context::instance().error.c_str();
}

AI_GPU_ABI uint64_t aigpu_allocated_bytes(void) {
    return static_cast<uint64_t>(Context::instance().allocated);
}

/*
    Both clamped to the dedicated carve-out on an integrated GPU - see
    Context::dedicated. What is in use is counted against the carve-out
    first, which is how the driver places allocations too.
*/
AI_GPU_ABI uint64_t aigpu_total_memory(void) {
    Context& ctx = Context::instance();
    size_t free = 0, total = 0;
    if (!ctx.ok || hipMemGetInfo(&free, &total) != hipSuccess) return 0;
    if (ctx.dedicated && ctx.dedicated < total) total = ctx.dedicated;
    return static_cast<uint64_t>(total);
}

AI_GPU_ABI uint64_t aigpu_free_memory(void) {
    Context& ctx = Context::instance();
    size_t free = 0, total = 0;
    if (!ctx.ok || hipMemGetInfo(&free, &total) != hipSuccess) return 0;
    if (ctx.dedicated && ctx.dedicated < total) {
        const size_t used = total - free;
        free = ctx.dedicated > used ? ctx.dedicated - used : 0;
    }
    return static_cast<uint64_t>(free);
}

AI_GPU_ABI void* aigpu_upload(const void* host, uint64_t bytes) {
    Context& ctx = Context::instance();
    if (!ctx.ok || bytes == 0) return nullptr;

    std::lock_guard<std::mutex> lock(ctx.gate);

    void* device = nullptr;
    if (hipMalloc(&device, static_cast<size_t>(bytes)) != hipSuccess) {
        ctx.error = "out of VRAM: hipMalloc(" + std::to_string(bytes) + ") failed";
        return nullptr;
    }

    if (hipMemcpy(device, host, static_cast<size_t>(bytes),
                  hipMemcpyHostToDevice) != hipSuccess) {
        (void)hipFree(device);
        ctx.error = "hipMemcpy host to device failed during upload";
        return nullptr;
    }

    ctx.allocated += static_cast<size_t>(bytes);
    return device;
}

/*
    Freed by the side that allocated it. The byte count comes back in so the
    running total needs no lookup table - and because the caller's Buffer
    already knows it.
*/
AI_GPU_ABI void aigpu_release(void* device, uint64_t bytes) {
    if (!device) return;

    Context& ctx = Context::instance();
    std::lock_guard<std::mutex> lock(ctx.gate);
    (void)hipFree(device);
    ctx.allocated -= static_cast<size_t>(bytes);
}

AI_GPU_ABI int aigpu_download(void* host, const void* device, uint64_t bytes) {
    if (!Context::instance().ok || !device) return 0;
    return hipMemcpy(host, device, static_cast<size_t>(bytes),
                     hipMemcpyDeviceToHost) == hipSuccess ? 1 : 0;
}

AI_GPU_ABI void aigpu_matmul_nt_bf16(const float* a, const void* b, float* c,
                                     uint64_t m, uint64_t k, uint64_t n) {
    if (!b) return;

    const size_t M = static_cast<size_t>(m);
    const size_t K = static_cast<size_t>(k);
    const size_t N = static_cast<size_t>(n);

    const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(M));
    const int  kk = static_cast<int>(K);
    const int  nn = static_cast<int>(N);
    const uint16_t* weights = static_cast<const uint16_t*>(b);

    dispatch(a, c, M, K, N, [&](float* dA, float* dC) {
        if (K % 8 == 0)
            hipLaunchKernelGGL(gemvBF16Wave, waveGrid(N, M), dim3(BLOCK),
                               0, 0, dA, weights, dC, kk, nn);
        else
            hipLaunchKernelGGL(gemvBF16Scalar, grid, dim3(BLOCK),
                               0, 0, dA, weights, dC, kk, nn);
    });
}

AI_GPU_ABI void aigpu_matmul_nt_q8(const float* a, const void* b,
                                   const void* scales, float* c,
                                   uint64_t m, uint64_t k, uint64_t n) {
    if (!b || !scales) return;

    const size_t M = static_cast<size_t>(m);
    const size_t K = static_cast<size_t>(k);
    const size_t N = static_cast<size_t>(n);

    if (K % 32 != 0) {
        Context::instance().error = "Q8 block scales need K divisible by 32";
        return;
    }

    const int  kk = static_cast<int>(K);
    const int  nn = static_cast<int>(N);
    const int8_t* codes = static_cast<const int8_t*>(b);
    const float*  rows  = static_cast<const float*>(scales);

    dispatch(a, c, M, K, N, [&](float* dA, float* dC) {
        hipLaunchKernelGGL(gemvQ8Wave, waveGrid(N, M), dim3(BLOCK),
                           0, 0, dA, codes, rows, dC, kk, nn);
    });
}

AI_GPU_ABI void aigpu_matmul_nt_q4(const float* a, const void* b,
                                   const void* scales, float* c,
                                   uint64_t m, uint64_t k, uint64_t n) {
    if (!b || !scales) return;

    const size_t M = static_cast<size_t>(m);
    const size_t K = static_cast<size_t>(k);
    const size_t N = static_cast<size_t>(n);

    /* the packer refuses a partial block, so the loader keeps any matrix
       whose width is not a multiple of 32 at Q8. Nothing should reach here */
    if (K % 32 != 0) {
        Context::instance().error = "Q4 needs K divisible by 32";
        return;
    }

    const int  kk = static_cast<int>(K);
    const int  nn = static_cast<int>(N);
    const uint8_t* codes = static_cast<const uint8_t*>(b);
    const float*   rows  = static_cast<const float*>(scales);

    dispatch(a, c, M, K, N, [&](float* dA, float* dC) {
        hipLaunchKernelGGL(gemvQ4, waveGrid(N, M), dim3(BLOCK),
                           0, 0, dA, codes, rows, dC, kk, nn);
    });
}

} // !extern "C" - a template cannot have C linkage

template <int BITS>
static void matmulLow(const float* a, const void* b, const void* scales, float* c,
                      uint64_t m, uint64_t k, uint64_t n) {
    if (!b || !scales) return;

    const size_t M = static_cast<size_t>(m);
    const size_t K = static_cast<size_t>(k);
    const size_t N = static_cast<size_t>(n);

    if (K % 32 != 0) {
        Context::instance().error = BITS == 3 ? "Q3 needs K divisible by 32" : "Q2 needs K divisible by 32";
        return;
    }

    const int  kk = static_cast<int>(K);
    const int  nn = static_cast<int>(N);
    const uint8_t*  codes = static_cast<const uint8_t*>(b);
    const uint32_t* rows  = static_cast<const uint32_t*>(scales);

    dispatch(a, c, M, K, N, [&](float* dA, float* dC) {
        hipLaunchKernelGGL(gemvLow<BITS>, waveGrid(N, M), dim3(BLOCK),
                           0, 0, dA, codes, rows, dC, kk, nn);
    });
}

extern "C" {

AI_GPU_ABI void aigpu_matmul_nt_q3(const float* a, const void* b,
                                   const void* scales, float* c,
                                   uint64_t m, uint64_t k, uint64_t n) {
    matmulLow<3>(a, b, scales, c, m, k, n);
}

AI_GPU_ABI void aigpu_matmul_nt_q2(const float* a, const void* b,
                                   const void* scales, float* c,
                                   uint64_t m, uint64_t k, uint64_t n) {
    matmulLow<2>(a, b, scales, c, m, k, n);
}

AI_GPU_ABI void aigpu_matmul_nt(const float* a, const void* b, float* c,
                                uint64_t m, uint64_t k, uint64_t n) {
    if (!b) return;

    const size_t M = static_cast<size_t>(m);
    const size_t K = static_cast<size_t>(k);
    const size_t N = static_cast<size_t>(n);

    const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(M));
    const int  kk = static_cast<int>(K);
    const int  nn = static_cast<int>(N);
    const float* weights = static_cast<const float*>(b);

    dispatch(a, c, M, K, N, [&](float* dA, float* dC) {
        if (K % 4 == 0)
            hipLaunchKernelGGL(gemvF32Wave, waveGrid(N, M), dim3(BLOCK),
                               0, 0, dA, weights, dC, kk, nn);
        else
            hipLaunchKernelGGL(gemvF32Scalar, grid, dim3(BLOCK),
                               0, 0, dA, weights, dC, kk, nn);
    });
}

AI_GPU_ABI void aigpu_synchronize(void) {
    if (Context::instance().ok) (void)hipDeviceSynchronize();
}

AI_GPU_ABI void aigpu_counters(AiGpuCounters* out) {
    if (out) *out = Context::instance().stats;
}

AI_GPU_ABI void aigpu_reset_counters(void) {
    Context::instance().stats = AiGpuCounters{};
}

AI_GPU_ABI int aigpu_dense_supported(void) { return 0; }
AI_GPU_ABI void* aigpu_dense_create(const AiGpuDenseConfig*, const AiGpuDenseLayer*,
    const float* const*, const float* const*, uint32_t) { return nullptr; }
AI_GPU_ABI void aigpu_dense_release(void*) {}
AI_GPU_ABI void aigpu_dense_decode(void*, const float*, float*, uint32_t) {}
AI_GPU_ABI void aigpu_dense_read_cache(void*, float* const*, float* const*, uint32_t) {}

} // !extern "C"

} // !namespace gpu
} // !namespace ai
