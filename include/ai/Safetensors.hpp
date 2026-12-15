#pragma once

#include <bit>
#include <chrono>
#include <cerrno>
#include <numeric>
#include <cstdint>
#include <fstream>
#include <functional>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Quant.hpp"
#include "Tensor.hpp"
#include "ThreadPool.hpp"
#include "../files/File.hpp"
#include "../files/JSON.hpp"
#include "../platform/Memory.hpp"

#if !defined(_WIN32)
    #include <fcntl.h>
    #include <unistd.h>
#endif

/*
    Reader for the .safetensors weight format.

    The layout is deliberately trivial:
        [8 bytes]  little-endian uint64, the length of the JSON header
        [N bytes]  JSON: name -> {dtype, shape, data_offsets: [begin, end]}
        [rest]     raw tensor bytes, offsets relative to the end of the header

    The whole file is read once into a single buffer held by a shared_ptr, and
    an F32 tensor is then a VIEW aliasing into that buffer rather than a copy.
    Loading 124M parameters therefore costs one read and no per-tensor
    allocation. A tensor stored in a narrower dtype has to be widened, so that
    one does allocate.
*/

namespace ai {

namespace fs = std::filesystem;

/*
    LoadProgress:
    - called with the bytes read so far, the total expected, and what is
      currently being read. Reading tens of gigabytes takes long enough that
      silence is indistinguishable from a hang
*/
using LoadProgress = std::function<void(size_t done, size_t total, const std::string& stage)>;


/*
    WeightInitialiser:
    - fills one tensor with synthetic values instead of reading it.

    ModelWeights knows how to put a tensor where it belongs; only the
    architecture knows what a plausible value for it IS, so the policy is
    handed in rather than guessed at here.
*/
struct TensorInfo;
using WeightInitialiser =
    std::function<void(const std::string& name, const TensorInfo& info, float* out)>;


/* ========================================================================= //
    Header entries
// ========================================================================= */

struct TensorInfo {
    std::string         dtype;
    std::vector<size_t> shape;
    size_t              begin = 0;      // byte offsets into the payload,
    size_t              end   = 0;      // not into the file

    size_t numel() const {
        size_t n = 1;
        for (size_t d : shape) n *= d;
        return n;
    }

    size_t byteCount() const { return end - begin; }
};


/* ========================================================================= //
    Safetensors
// ========================================================================= */

/*
    Bytes:
    - a buffer that is allocated but NOT initialised. A std::string or a
      vector zero-fills, which on a 320GB checkpoint is 320GB of writing
      before any reading starts - and, worse, it is the zero-filling thread
      that first touches every page, so the operating system puts every page
      on that thread's NUMA node. Left untouched, each page lands wherever
      the thread that first writes real data into it is running
*/
struct Bytes {
    std::unique_ptr<char[]> bytes;
    size_t                  length = 0;

    explicit Bytes(size_t n) : bytes(new char[n]), length(n) {}

    char*       data()       { return bytes.get(); }
    const char* data() const { return bytes.get(); }
    size_t      size() const { return length; }
};


/*
    FileAt:
    - reads at an offset, one per thread, so many threads can read the same
      file at once. POSIX pread on Linux, which also lets the page cache be
      told to drop what has been copied out of it; a stream elsewhere
*/
class FileAt {
public:
    explicit FileAt(const fs::path& path) {
#if defined(_WIN32)
        m_in.open(path, std::ios::binary);
        m_ok = static_cast<bool>(m_in);
#else
        m_fd = ::open(path.c_str(), O_RDONLY);
        m_ok = m_fd >= 0;
#if defined(__APPLE__)
        // Darwin has no posix_fadvise(DONTNEED). Avoid creating a second
        // cached copy of streamed weights through this descriptor instead.
        if (m_ok) ::fcntl(m_fd, F_NOCACHE, 1);
#endif
#endif
    }

    ~FileAt() {
#if !defined(_WIN32)
        if (m_fd >= 0) ::close(m_fd);
#endif
    }

    FileAt(const FileAt&) = delete;
    FileAt& operator=(const FileAt&) = delete;

    bool ok() const { return m_ok; }

    /* in pieces of at most 16MB: one read of more than 2GB comes back having
       moved nothing on some platforms, and sets no error to say so */
    bool read(size_t offset, char* into, size_t length) {
        constexpr size_t CHUNK = size_t(1) << 24;
        size_t got = 0;
        while (got < length) {
            const size_t want = std::min(CHUNK, length - got);
#if defined(_WIN32)
            m_in.clear();
            m_in.seekg(static_cast<std::streamoff>(offset + got), std::ios::beg);
            m_in.read(into + got, static_cast<std::streamsize>(want));
            const size_t moved = static_cast<size_t>(m_in.gcount());
#else
            const ssize_t n = ::pread(m_fd, into + got, want, static_cast<off_t>(offset + got));
            if (n < 0 && errno == EINTR) continue;
            const size_t moved = n > 0 ? static_cast<size_t>(n) : 0;
#endif
            if (moved == 0) return false;
            got += moved;
        }
        return true;
    }

    /* tells the OS it may drop its cached copy of these bytes - they have
       been copied into our own memory and the cache is now a duplicate */
    void forget(size_t offset, size_t length) {
#if defined(__linux__)
        ::posix_fadvise(m_fd, static_cast<off_t>(offset), static_cast<off_t>(length),
                        POSIX_FADV_DONTNEED);
#else
        // macOS uses F_NOCACHE when opening the descriptor above.
        (void)offset; (void)length;
#endif
    }

private:
#if defined(_WIN32)
    std::ifstream m_in;
#else
    int           m_fd = -1;
#endif
    bool          m_ok = false;
};


struct Safetensors {
    /*
        the entire file, kept alive for as long as any tensor views into it.
        Uninitialised until read: see Bytes
    */
    std::shared_ptr<Bytes>                       blob;
    size_t                                       payloadBegin = 0;
    std::vector<std::pair<std::string, TensorInfo>> entries;   // in file order

    /*
        name -> slot in entries. A linear scan is fine for the 150-odd tensors
        a dense model has and quite untenable for the 76,000 a mixture of
        experts has: the loader alone looks every tensor up once, so a scan
        makes loading quadratic and a large checkpoint never finishes at all.
    */
    std::unordered_map<std::string, size_t>      index;

    files::json::Value                           metadata;
    std::string                                  error;

    /* how much of a file load() stages at once. 1GB keeps the reads large
       and the staging buffer small next to the model; the tests shrink it
       to put window boundaries through the middle of tensors */
    static inline size_t                         readWindow = size_t(1) << 30;


    /*
        load(path, onProgress, baseDone, grandTotal, skip):
        - the header, then every tensor's bytes into one buffer that the
          tensors then alias. Tensors `skip` names are never read at all.
        - read by every thread of the pool at once, and placed by them too.
          A single reader with one request in flight leaves fast storage
          mostly idle, and it is also the thread that first touches every
          page - so on a multi-socket server it puts the whole model on its
          own socket's memory, and every other socket then reads every
          weight across the interconnect for as long as the model runs.
        - so the file goes through in windows. All the threads read a window
          together, in large contiguous pieces, into a staging buffer; then
          each copies out exactly the rows of each matrix that it will be the
          one to multiply - Pool::slice decides both - and its first write
          puts those rows in its own node's memory
        - when the checkpoint is more than half of RAM, Linux is told to
          drop each window from its page cache once copied. Otherwise the
          cache keeps a second copy of everything read and pushes the
          machine into reclaiming, or swapping, part way through the load
    */
    bool load(const fs::path& path, const LoadProgress& onProgress = {},
              size_t baseDone = 0, size_t grandTotal = 0,
              const std::function<bool(const std::string&)>& skip = {}) {
        if (!loadHeader(path)) return false;

        const std::string label = path.filename().string();
        std::error_code ec;
        const size_t fileBytes = static_cast<size_t>(fs::file_size(path, ec));
        const size_t payload   = fileBytes - payloadBegin;

        /*
            bad_alloc rather than a crash. A model larger than memory fails
            here, at a named allocation of a known size, which is a far more
            useful place to find out than std::terminate with no message
        */
        try {
            blob = std::make_shared<Bytes>(fileBytes);
        } catch (const std::bad_alloc&) {
            error = label + ": out of memory reading " + std::to_string(fileBytes >> 20) + " MB";
            return false;
        }

        kernels::Pool& pool = kernels::Pool::instance();
        const size_t threads = pool.size();

        /* ---- who owns which bytes ------------------------------------- */
        struct Piece { size_t begin, end; };            // payload offsets
        std::vector<std::vector<Piece>> owned(threads);
        std::vector<Piece> needed;

        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& [name, info] = entries[i];
            const size_t bytes = info.byteCount();
            if (bytes == 0 || (skip && skip(name))) continue;
            needed.push_back({info.begin, info.end});

            /* a matmul splits a matrix by output rows - Pool::slice over its
               first dimension - and a matrix too small to be split runs on
               the caller; anything else is spread round for the reading */
            const size_t rows = info.shape.empty() ? 1 : info.shape[0];
            if (info.shape.size() >= 2 && rows >= 512 && bytes % rows == 0) {
                const size_t rowBytes = bytes / rows;
                for (size_t k = 0; k < threads; ++k) {
                    const auto [r0, r1] = kernels::Pool::slice(rows, k, threads);
                    if (r0 < r1)
                        owned[k].push_back({info.begin + r0 * rowBytes, info.begin + r1 * rowBytes});
                }
            } else {
                owned[info.shape.size() >= 2 ? 0 : i % threads].push_back({info.begin, info.end});
            }
        }

        const auto byBegin = [](const Piece& a, const Piece& b) { return a.begin < b.begin; };
        for (auto& list : owned) std::sort(list.begin(), list.end(), byBegin);

        /* the ranges worth reading at all, merged where they touch */
        std::sort(needed.begin(), needed.end(), byBegin);
        std::vector<Piece> merged;
        for (const Piece& p : needed) {
            if (!merged.empty() && p.begin <= merged.back().end)
                merged.back().end = std::max(merged.back().end, p.end);
            else
                merged.push_back(p);
        }

        /* ---- through the file a window at a time ----------------------- */
        const size_t window = std::min(readWindow, std::max<size_t>(payload, 1));

        std::unique_ptr<char[]> staging;
        try {
            staging.reset(new char[window]);
        } catch (const std::bad_alloc&) {
            error = label + ": out of memory for the read buffer";
            return false;
        }

        const size_t total = platform::totalMemory();
        const bool forget = total > 0 && (grandTotal ? grandTotal : fileBytes) > total / 2;

        std::vector<std::unique_ptr<FileAt>> readers(threads);
        std::vector<size_t> cursor(threads, 0);
        std::atomic<bool> failed{false};
        char* const base = blob->data() + payloadBegin;

        for (size_t w = 0; w < payload && !failed; w += window) {
            const size_t wend = std::min(w + window, payload);

            /* skip a window holding nothing anyone wants */
            const auto first = std::lower_bound(merged.begin(), merged.end(), Piece{w, w},
                [](const Piece& a, const Piece& b) { return a.end <= b.begin; });
            if (first == merged.end() || first->begin >= wend) continue;

            // 1. read: each thread a contiguous share, clipped to what is needed
            pool.run(threads, [&](size_t begin, size_t end) {
                for (size_t k = begin; k < end; ++k) {
                    const auto [a, z] = kernels::Pool::slice(wend - w, k, threads);
                    if (a >= z) continue;
                    if (!readers[k]) readers[k] = std::make_unique<FileAt>(path);
                    if (!readers[k]->ok()) { failed = true; continue; }

                    for (auto m = first; m != merged.end() && m->begin < w + z; ++m) {
                        const size_t from = std::max(m->begin, w + a);
                        const size_t to   = std::min(m->end,   w + z);
                        if (from < to && !readers[k]->read(payloadBegin + from,
                                                           staging.get() + (from - w), to - from))
                            failed = true;
                    }
                }
            });

            // 2. place: each thread copies the pieces it owns out of the window
            pool.run(threads, [&](size_t begin, size_t end) {
                for (size_t k = begin; k < end; ++k) {
                    std::vector<Piece>& list = owned[k];
                    size_t& at = cursor[k];
                    while (at < list.size() && list[at].begin < wend) {
                        const size_t from = std::max(list[at].begin, w);
                        const size_t to   = std::min(list[at].end, wend);
                        if (from < to) std::memcpy(base + from, staging.get() + (from - w), to - from);
                        if (list[at].end > wend) break;     // continues in the next window
                        ++at;
                    }
                }
            });

            if (forget && readers[0]) readers[0]->forget(payloadBegin + w, wend - w);
            if (onProgress) onProgress(baseDone + payloadBegin + wend,
                                       grandTotal ? grandTotal : fileBytes, label);
        }

        if (failed) {
            error = label + ": could not read the tensor payload";
            blob.reset();
            return false;
        }
        return true;
    }


    /*
        loadHeader(path):
        - the 8-byte length and the JSON that follows it, and nothing else.
          The payload stays on disk to be read a tensor at a time.
        - this is what makes a checkpoint larger than memory loadable: the
          whole-file load below has to hold one entire shard while it works,
          which for a 151GB model is 3.7GB of headroom needed on top of the
          finished weights. Read tensor by tensor and the headroom is the
          largest single tensor instead.
    */
    bool loadHeader(const fs::path& path) {
        error.clear();
        entries.clear();
        index.clear();
        blob.reset();

        std::ifstream in(path, std::ios::binary);
        if (!in) {
            error = "could not open " + path.string();
            return false;
        }

        uint64_t headerLength = 0;
        in.read(reinterpret_cast<char*>(&headerLength), 8);
        if (!in || in.gcount() != 8) {
            error = "file is too small to hold a header length";
            return false;
        }

        std::error_code ec;
        const size_t total = static_cast<size_t>(fs::file_size(path, ec));
        if (ec || headerLength == 0 || headerLength + 8 > total) {
            error = "header length " + std::to_string(headerLength) + " is out of range";
            return false;
        }

        std::string header(static_cast<size_t>(headerLength), '\0');
        in.read(header.data(), static_cast<std::streamsize>(headerLength));
        if (static_cast<size_t>(in.gcount()) != headerLength) {
            error = "header is truncated";
            return false;
        }

        payloadBegin = 8 + static_cast<size_t>(headerLength);
        return parseEntries(header, total - payloadBegin);
    }


    /*
        parseEntries(header, payloadSize):
        - the tensor table, however the header bytes were obtained. Both the
          whole-file and the header-only path end up here so that the
          validation is written once and cannot drift between them
    */
    bool parseEntries(std::string_view header, size_t payloadSize) {
        const files::json::ParseResult parsed = files::json::parse(header);
        if (!parsed.ok) {
            error = "header JSON: " + parsed.error;
            return false;
        }

        const files::json::Value& root = parsed.value;
        if (!root.isObject()) {
            error = "header is not a JSON object";
            return false;
        }

        for (const std::string& name : root.keys()) {
            /* __metadata__ is a free-form string map the format allows
               alongside the tensors, not a tensor itself */
            if (name == "__metadata__") { metadata = root[name]; continue; }

            const files::json::Value& e = root[name];

            TensorInfo info;
            info.dtype = e["dtype"].asString();
            info.shape = e["shape"].asSizes();

            const std::vector<size_t> offsets = e["data_offsets"].asSizes();
            if (offsets.size() != 2) {
                error = name + ": data_offsets is not a pair";
                return false;
            }
            info.begin = offsets[0];
            info.end   = offsets[1];

            if (info.end < info.begin || info.end > payloadSize) {
                error = name + ": data_offsets run past the end of the payload";
                return false;
            }

            const size_t width = dtypeSize(info.dtype);
            if (width == 0) {
                error = name + ": unsupported dtype " + info.dtype;
                return false;
            }
            if (info.byteCount() != info.numel() * width) {
                error = name + ": byte range does not match shape and dtype";
                return false;
            }

            if (unstackExperts(name, info, width)) continue;

            index.emplace(name, entries.size());
            entries.emplace_back(name, info);
        }

        return true;
    }


    /*
        unstackExperts(name, info, width):
        - a bank of experts stored as ONE tensor per projection - gate_up_proj
          [E, 2M, H] and down_proj [E, H, M], as transformers keeps them and as
          Qwen4's checkpoint ships them - is entered as the per-expert matrices
          the rest of the loader already understands: mlp.experts.{e}.gate_proj
          .weight [M, H], .up_proj.weight [M, H] and .down_proj.weight [H, M].
        - nothing is copied. Each expert's slice of a row-major [E, R, C]
          tensor is one contiguous run of bytes, and gate and up are its first
          and second halves, so each new entry is just a narrower byte range
          of the same payload. Every path that reads an entry by its offsets -
          streaming quantisation, the bfloat16 views, widening - then handles
          them unchanged, and a 3-D tensor never reaches the quantiser, which
          only cuts matrices and would otherwise widen every expert to float.
        - returns false for anything that is not a stacked expert bank
    */
    bool unstackExperts(const std::string& name, const TensorInfo& info, size_t width) {
        static const std::string GATE_UP = "mlp.experts.gate_up_proj";
        static const std::string DOWN    = "mlp.experts.down_proj";
        const auto endsWith = [&](const std::string& tail) {
            return name.size() >= tail.size()
                && name.compare(name.size() - tail.size(), tail.size(), tail) == 0;
        };

        const bool gateUp = endsWith(GATE_UP);
        if (info.shape.size() != 3 || (!gateUp && !endsWith(DOWN))) return false;

        const std::string base = name.substr(0, name.size() - (gateUp ? GATE_UP : DOWN).size())
                               + "mlp.experts.";
        const size_t experts = info.shape[0], rows = info.shape[1], cols = info.shape[2];
        const size_t perExpert = rows * cols * width;

        const auto add = [&](const std::string& entry, size_t r, size_t begin) {
            TensorInfo part;
            part.dtype = info.dtype;
            part.shape = {r, cols};
            part.begin = begin;
            part.end   = begin + r * cols * width;
            index.emplace(entry, entries.size());
            entries.emplace_back(entry, part);
        };

        for (size_t e = 0; e < experts; ++e) {
            const size_t at = info.begin + e * perExpert;
            const std::string prefix = base + std::to_string(e) + ".";
            if (gateUp) {
                const size_t half = rows / 2;
                add(prefix + "gate_proj.weight", half, at);
                add(prefix + "up_proj.weight",   half, at + half * cols * width);
            } else {
                add(prefix + "down_proj.weight", rows, at);
            }
        }
        return true;
    }


    static size_t dtypeSize(const std::string& dtype) {
        if (dtype == "F64")  return 8;
        if (dtype == "F32")  return 4;
        if (dtype == "F16")  return 2;
        if (dtype == "BF16") return 2;
        if (dtype == "I64")  return 8;
        if (dtype == "I32")  return 4;
        if (dtype == "I16")  return 2;
        if (dtype == "F8_E4M3") return 1;
        if (dtype == "I8")   return 1;
        if (dtype == "U8")   return 1;
        if (dtype == "BOOL") return 1;
        return 0;
    }


    bool isLoaded() const { return blob != nullptr; }
    size_t count() const { return entries.size(); }

    std::vector<std::string> names() const {
        std::vector<std::string> out;
        out.reserve(entries.size());
        for (const auto& e : entries) out.push_back(e.first);
        return out;
    }

    const TensorInfo* info(const std::string& name) const {
        const auto it = index.find(name);
        return it == index.end() ? nullptr : &entries[it->second].second;
    }

    bool contains(const std::string& name) const { return info(name) != nullptr; }


    /*
        tensor(name):
        - an F32 tensor is returned as a view aliasing the file buffer, so no
          copy happens and the shared_ptr keeps the whole blob alive.
        - anything narrower has to be widened into its own allocation. BF16 is
          the top 16 bits of an F32, so widening it is a shift rather than a
          conversion; F16 needs the exponent rebiased and subnormals handled
        - returns an empty tensor when the name is missing, so a caller that
          forgot a weight gets a shape mismatch rather than reading garbage
    */
    Tensor<float> tensor(const std::string& name) const {
        const TensorInfo* meta = info(name);
        if (!meta || !blob) return Tensor<float>();

        const uint8_t* base =
            reinterpret_cast<const uint8_t*>(blob->data()) + payloadBegin + meta->begin;

        if (meta->dtype == "F32") {
            /* alignment is not promised by the format, only by every writer
               in practice. Fall back to a copy rather than risk it */
            if (reinterpret_cast<uintptr_t>(base) % alignof(float) == 0) {
                Tensor<float> out;
                out.shape   = meta->shape;
                out.strides = Tensor<float>::defaultStrides(out.shape);

                float* typed = reinterpret_cast<float*>(const_cast<uint8_t*>(base));
                out.storage  = std::shared_ptr<float[]>(blob, typed);
                out.ptr      = typed;
                return out;
            }

            return widenFrom(*meta, base);
        }

        return widenFrom(*meta, base);
    }


    /*
        widenFrom(info, base):
        - one tensor as float, converted out of whatever bytes are handed in.
          Taking a pointer rather than a name is what lets the streaming
          loader convert a tensor it read a moment ago and will discard next,
          without the whole shard having to be resident to do it.
    */
    static Tensor<float> widenFrom(const TensorInfo& info, const uint8_t* base) {
        Tensor<float> out = Tensor<float>::uninitialized(info.shape);
        const size_t n = info.numel();

        if (info.dtype == "F32") {
            std::memcpy(out.ptr, base, info.byteCount());
            return out;
        }

        if (info.dtype == "BF16") {
            for (size_t i = 0; i < n; ++i) {
                uint16_t half = 0;
                std::memcpy(&half, base + i * 2, 2);
                const uint32_t bits = static_cast<uint32_t>(half) << 16;
                std::memcpy(&out.ptr[i], &bits, 4);
            }
            return out;
        }

        if (info.dtype == "F16") {
            for (size_t i = 0; i < n; ++i) {
                uint16_t half = 0;
                std::memcpy(&half, base + i * 2, 2);
                out.ptr[i] = halfToFloat(half);
            }
            return out;
        }

        if (info.dtype == "F64") {
            for (size_t i = 0; i < n; ++i) {
                double wide = 0.0;
                std::memcpy(&wide, base + i * 8, 8);
                out.ptr[i] = static_cast<float>(wide);
            }
            return out;
        }

        /* the codes alone. An FP8 weight also needs its tile scales, which
           live in another tensor - ModelWeights::widenScaled applies them */
        if (info.dtype == "F8_E4M3") {
            const float* table = quant::fp8Table();
            for (size_t i = 0; i < n; ++i) out.ptr[i] = table[base[i]];
            return out;
        }

        // integer payloads are not weights; widen them so shapes still line up
        for (size_t i = 0; i < n; ++i) out.ptr[i] = 0.0f;
        return out;
    }


    /*
        rawBF16(name):
        - a bfloat16 tensor as a view over the file bytes, with no conversion
          and no copy. The kernels widen each value as they read it.
        - returns empty for anything not stored as BF16, so the caller falls
          back to the widening path rather than reinterpreting the wrong bits
    */
    Tensor<uint16_t> rawBF16(const std::string& name) const {
        const TensorInfo* meta = info(name);
        if (!meta || !blob || meta->dtype != "BF16") return Tensor<uint16_t>();

        const uint8_t* base =
            reinterpret_cast<const uint8_t*>(blob->data()) + payloadBegin + meta->begin;

        Tensor<uint16_t> out;
        out.shape   = meta->shape;
        out.strides = Tensor<uint16_t>::defaultStrides(out.shape);

        if (reinterpret_cast<uintptr_t>(base) % alignof(uint16_t) == 0) {
            uint16_t* typed = reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(base));
            out.storage = std::shared_ptr<uint16_t[]>(blob, typed);
            out.ptr     = typed;
            return out;
        }

        Tensor<uint16_t> copy(meta->shape);
        std::memcpy(copy.ptr, base, meta->byteCount());
        return copy;
    }


    /* rawFP8(name): the same for an E4M3 tensor. A byte needs no alignment */
    Tensor<uint8_t> rawFP8(const std::string& name) const {
        const TensorInfo* meta = info(name);
        if (!meta || !blob || meta->dtype != "F8_E4M3") return Tensor<uint8_t>();

        uint8_t* typed = reinterpret_cast<uint8_t*>(blob->data()) + payloadBegin + meta->begin;

        Tensor<uint8_t> out;
        out.shape   = meta->shape;
        out.strides = Tensor<uint8_t>::defaultStrides(out.shape);
        out.storage = std::shared_ptr<uint8_t[]>(blob, typed);
        out.ptr     = typed;
        return out;
    }


    /*
        halfToFloat(half):
        - IEEE 754 binary16 to binary32. The exponent bias changes from 15 to
          127, and the two edge cases have to be handled separately: an
          exponent of 0 is a subnormal (or zero), an exponent of 31 is an
          infinity or a NaN
    */
    static float halfToFloat(uint16_t half) {
        const uint32_t sign     = static_cast<uint32_t>(half & 0x8000u) << 16;
        const uint32_t exponent = (half >> 10) & 0x1Fu;
        const uint32_t mantissa = half & 0x3FFu;

        uint32_t bits = 0;

        if (exponent == 0) {
            if (mantissa == 0) {
                bits = sign;
            } else {
                // renormalise: shift the mantissa up until its top bit falls out
                uint32_t e = 1;
                uint32_t m = mantissa;
                while ((m & 0x400u) == 0) { m <<= 1; ++e; }
                m &= 0x3FFu;
                bits = sign | ((127 - 15 - e + 1) << 23) | (m << 13);
            }
        } else if (exponent == 31) {
            bits = sign | 0x7F800000u | (mantissa << 13);
        } else {
            bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
        }

        float out = 0.0f;
        std::memcpy(&out, &bits, 4);
        return out;
    }
};



/* ========================================================================= //
    ModelWeights

    A model past a couple of gigabytes is split across numbered shards, with
    a model.safetensors.index.json naming which shard holds each tensor. This
    presents the whole set as one lookup so nothing above it has to care
    whether the checkpoint arrived as one file or eighteen.
// ========================================================================= */

/* ========================================================================= //
    ShardReader

    One tensor's bytes at a time out of a shard whose payload was never read.
    The buffer is reused, so what has to be resident while a shard is being
    converted is the largest SINGLE TENSOR rather than the largest shard - on
    a 151GB mixture-of-experts checkpoint that is 0.6GB against 3.7GB, and
    that difference decides whether a model which only just fits can be
    loaded at all.

    FileAt provides positioned reads into uninitialized reusable storage.
    Large tensors use independent descriptors across the persistent pool;
    small reads and calls already inside a pool job remain serial.
// ========================================================================= */

struct ShardReader {
    std::unique_ptr<FileAt> sequential;
    std::vector<std::unique_ptr<FileAt>> readers;
    fs::path path;
    size_t payloadBegin = 0, capacity = 0;
    std::unique_ptr<uint8_t[]> buffer;
    std::string error;

    bool open(const fs::path& file, size_t begin) {
        error.clear(); path = file; payloadBegin = begin; readers.clear();
        sequential = std::make_unique<FileAt>(path);
        if (!sequential->ok()) { error = "could not open " + path.string(); return false; }
        return true;
    }

    void forget(const TensorInfo& info) {
        if (sequential) sequential->forget(payloadBegin + info.begin, info.byteCount());
    }

    // parallel=false is essential when called from an existing pool job
    // (the scale-tensor prepass). Pool jobs must never recursively dispatch.
    const uint8_t* read(const TensorInfo& info, bool parallel = false) {
        const size_t want = info.byteCount();
        if (capacity < std::max<size_t>(want, 1)) {
            buffer.reset(); capacity = 0;
            buffer.reset(new uint8_t[std::max<size_t>(want, 1)]); capacity = std::max<size_t>(want, 1);
        }
        if (!sequential || !sequential->ok()) { error = "shard is not open"; return nullptr; }
        if (!want) return buffer.get();
        if (!parallel || want < (size_t(8) << 20)) {
            if (!sequential->read(payloadBegin + info.begin, reinterpret_cast<char*>(buffer.get()), want)) {
                error = "tensor payload is truncated or unreadable"; return nullptr;
            }
        } else {
            // At least 1 MiB per reader. Reuse descriptors across tensors,
            // keeping Windows streams private and POSIX preads independent.
            auto& pool = kernels::Pool::instance();
            const size_t jobs = std::min(pool.size(), want / (size_t(1) << 20));
            while (readers.size() < jobs) {
                auto reader = std::make_unique<FileAt>(path);
                if (!reader->ok()) { error = "could not open parallel shard reader"; return nullptr; }
                readers.push_back(std::move(reader));
            }
            std::atomic<bool> failed{false};
            pool.run(jobs, [&](size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) {
                    const auto [from, to] = kernels::Pool::slice(want, i, jobs);
                    if (from < to && !readers[i]->read(payloadBegin + info.begin + from,
                        reinterpret_cast<char*>(buffer.get()) + from, to - from)) failed = true;
                }
            });
            if (failed) { error = "tensor payload is truncated or unreadable"; return nullptr; }
        }
        return buffer.get();
    }
};


struct ModelWeights {
    struct LoadStats {
        double readSeconds = 0, conversionSeconds = 0;
        size_t inputBytes = 0;
    } loadStats;

    /*
        Slot:
        - where every form of one tensor lives. A name is hashed once and the
          answer says which shard it came from and which list, if any, holds
          the materialised copy - so a lookup costs the same whether the
          checkpoint has 150 tensors or 76,000.
    */
    static constexpr size_t NONE = static_cast<size_t>(-1);

    struct Slot {
        size_t shard    = 0;
        size_t tensorAt = NONE;         // slot in tensors
        size_t rawAt    = NONE;         // slot in raw
        size_t quantAt  = NONE;         // slot in quantized
        size_t fp8At    = NONE;         // slot in fp8
    };

    std::vector<Safetensors>                    shards;
    std::vector<std::pair<std::string, size_t>> where;      // tensor -> shard
    std::unordered_map<std::string, Slot>       slots;

    /*
        Every tensor, already widened to float. Materialising up front and
        dropping each shard's raw bytes as soon as it has been converted is
        what keeps peak memory near the size of the finished weights rather
        than the size of the weights PLUS the whole file: a bf16 checkpoint
        doubles when widened, so holding both at once costs 50% more than
        necessary and is the difference between an 8B model fitting and not.
    */
    std::vector<std::pair<std::string, Tensor<float>>> tensors;

    /*
        When widen is false the file bytes are kept and nothing is converted:
        a bfloat16 weight is handed out as a Tensor<uint16_t> aliasing the
        blob, and the kernels widen it as they read. Resident memory is then
        the size of the file rather than twice it, and loading is just the
        read - no per-tensor pass at all.
    */
    bool                                        widen = true;
    std::vector<std::pair<std::string, Tensor<uint16_t>>> raw;

    /*
        Quantised weight matrices. A shard is quantised and its raw bytes
        released before the next is opened, so peak memory is the finished
        quantised model plus one shard - never the whole bfloat16 file. That
        property is the entire point: a model that only fits once quantised
        could not otherwise be loaded at all.
    */
    quant::Type                                 quantType = quant::Type::None;
    std::vector<std::pair<std::string, quant::QuantTensor>> quantized;

    /*
        FP8 matrices kept as they are on disk: the codes alias the file bytes
        just as a bfloat16 weight does, at half the size again.
    */
    std::vector<std::pair<std::string, Tensor<uint8_t>>> fp8;

    /*
        The tile scales of every FP8 weight, keyed by the WEIGHT's name, read
        before anything else. They have to be: a weight and its scale tensor
        are separate entries that need not even sit in the same shard, and
        the streaming loader converts each weight the moment it reads it, so
        the scale has to be in hand by then. All of them together are a few
        tens of megabytes against hundreds of gigabytes of codes.
    */
    std::unordered_map<std::string, Tensor<float>> blockScales;

    /*
        releaseUnreferenced():
        - drops every quantised matrix that nothing outside this list still
          holds, and reports the bytes recovered.
        - the test is the reference count, not a name list, and that is what
          makes it safe. A Weight is a COPY sharing the same shared_ptr, so
          a matrix the model still reads has a count above one and is left
          alone; one whose only remaining holder is this vector is dead.
          The embedding table survives for exactly that reason - the model
          row-gathers from it every token and therefore still holds it -
          with no special case naming it.
        - entries are emptied rather than erased so the slot indices that
          point into this vector stay valid
    */
    size_t releaseUnreferenced() {
        size_t freed = 0;
        for (auto& e : quantized) {
            if (!e.second.quants || e.second.quants.use_count() != 1) continue;
            freed += e.second.byteCount();
            e.second = quant::QuantTensor();
        }
        return freed;
    }

    /*
        Tensors whose names start with any of these are read past and never
        materialised. A Qwen3-Next checkpoint ships a multi-token-prediction
        head with its own 512 experts - roughly a gigabyte once quantised -
        that the ordinary forward pass never touches, and a model this size
        is being loaded precisely because the memory is tight.

        Set before load().
    */
    std::vector<std::string>                    skipPrefixes;

    /*
        Tensors whose names contain any of these stay on disk: their bytes
        are never read at load, and rows are fetched from the file one at a
        time as they are wanted (readRow). It is for a table far bigger than
        what any one token touches - Qwen4's hashed n-gram embedding is 41GB
        of bfloat16, of which each token reads sixteen rows of 128 values.
        Loading it would cost more than the rest of the model, and
        quantising would widen it to float on the way. Left in the file, the
        operating system's page cache keeps the rows actually used.

        Set before load().
    */
    std::vector<std::string>                    diskPatterns;

    /*
        deviceSink: offered each weight matrix the moment the streaming
        loader has finished it - the quantised codes, or a bfloat16 matrix
        straight from the file when not quantising - and returns true if it
        took it, which in practice means it went to the GPU.

        A matrix that is taken is not kept here at all: its slot carries no
        form, and the caller answers for that name from then on. That is
        what keeps system memory out of a GPU load. Without it the whole
        model is assembled in RAM first and copied across afterwards, so a
        model is limited by RAM even when the card could hold it, and
        whatever else the machine is doing gets paged out for the duration.

        Setting it makes load() stream even when not quantising. The caller
        must not set it for a checkpoint with FP8 weights and no quantiser:
        those stay FP8 codes aliasing the file, which streaming has no form
        for. Set before load().
    */
    struct DeviceOffer {
        const std::string&        name;
        const TensorInfo&         info;
        const quant::QuantTensor* quantised;  // when quantising, else null
        const void*               bf16;       // the file's [out, in] bytes, else null
    };
    std::function<bool(const DeviceOffer&)>     deviceSink;

    struct DiskTensor {
        size_t     file   = 0;          // into diskFiles
        size_t     offset = 0;          // of the first byte, from the start of the file
        TensorInfo info;
        /* what an FP8 tensor's codes are multiplied by. The checkpoint
           stores it as a tensor of its own, which the caller reads and puts
           here; readRow applies it */
        float      scale  = 1.0f;
    };
    std::vector<fs::path>                       diskFiles;
    std::unordered_map<std::string, DiskTensor> onDisk;

    bool keptOnDisk(const std::string& name) const {
        for (const std::string& p : diskPatterns)
            if (name.find(p) != std::string::npos) return true;
        return false;
    }

    const DiskTensor* diskTensor(const std::string& name) const {
        const auto it = onDisk.find(name);
        return it == onDisk.end() ? nullptr : &it->second;
    }

    /*
        readRow(tensor, row, out):
        - one row of a 2-D tensor kept on disk, widened to float; a 1-D
          tensor is one row. A file handle per shard stays open; the lock
          makes it safe to call from the thread pool, and costs nothing next
          to the read itself
        - F32, BF16, or FP8 (E4M3) times the tensor's scale: an FP8
          checkpoint can store Qwen4's n-gram table that way, at half the
          size, with one scale for the whole table
    */
    static size_t diskWidth(const std::string& dtype) {
        return dtype == "F32" ? 4 : dtype == "BF16" ? 2 : dtype == "F8_E4M3" ? 1 : 0;
    }

    bool readRow(const DiskTensor& t, size_t row, float* out) const {
        const size_t dims = t.info.shape.size();
        if (dims != 1 && dims != 2) return false;
        const size_t rows  = dims == 2 ? t.info.shape[0] : 1;
        const size_t cols  = t.info.shape[dims - 1];
        const size_t width = diskWidth(t.info.dtype);
        if (row >= rows || !width) return false;

        DiskReaders& d = *diskReaders;
        std::lock_guard<std::mutex> lock(d.lock);
        if (d.streams.size() < diskFiles.size()) d.streams.resize(diskFiles.size());
        std::unique_ptr<std::ifstream>& in = d.streams[t.file];
        if (!in) {
            in = std::make_unique<std::ifstream>(diskFiles[t.file], std::ios::binary);
            if (!*in) { in.reset(); return false; }
        }

        d.buffer.resize(cols * width);
        in->clear();
        in->seekg(static_cast<std::streamoff>(t.offset + row * cols * width), std::ios::beg);
        in->read(d.buffer.data(), static_cast<std::streamsize>(cols * width));
        if (static_cast<size_t>(in->gcount()) != cols * width) return false;

        if (width == 4) {
            std::memcpy(out, d.buffer.data(), cols * 4);
        } else if (width == 1) {
            const float* table = quant::fp8Table();
            const uint8_t* v = reinterpret_cast<const uint8_t*>(d.buffer.data());
            for (size_t i = 0; i < cols; ++i) out[i] = table[v[i]] * t.scale;
        } else {
            const uint16_t* v = reinterpret_cast<const uint16_t*>(d.buffer.data());
            for (size_t i = 0; i < cols; ++i)
                out[i] = std::bit_cast<float>(static_cast<uint32_t>(v[i]) << 16);
        }
        return true;
    }

    /* the open handles, behind a pointer so ModelWeights stays copyable */
    struct DiskReaders {
        std::mutex                                  lock;
        std::vector<std::unique_ptr<std::ifstream>> streams;
        std::string                                 buffer;
    };
    std::shared_ptr<DiskReaders>                diskReaders = std::make_shared<DiskReaders>();

    /*
        When set, no payload is read at all: the headers give every tensor's
        name and shape and this supplies the values. Loading an 80B topology
        then costs 41 header reads rather than 151GB, which is what makes it
        usable for checking that a new architecture is plumbed together
        before committing to the download.
    */
    WeightInitialiser                           synthesise;

    /*
        perturb: the same signature, but the buffer arrives holding the REAL
        weights and this changes them. Replacing a checkpoint and nudging one
        are the same mechanics and completely different experiments - the
        first asks what the architecture does with no information at all, the
        second asks how much the trained weights can be disturbed before the
        model stops working.
    */
    WeightInitialiser                           perturb;

    /*
        How many values were offered to perturb and how many actually came
        out different. The gap is not a bug, it is the answer to a question
        worth asking: bfloat16 keeps 8 mantissa bits, so it can only
        represent steps of about 0.4% of a weight's own magnitude, and an
        offset smaller than that rounds straight back to where it started.
        Reporting it beats letting a whole experiment quietly do nothing.
    */
    size_t                                      perturbedValues = 0;
    size_t                                      changedValues = 0;

    std::string                                 error;


    bool skipped(const std::string& name) const {
        for (const std::string& p : skipPrefixes)
            if (name.compare(0, p.size(), p) == 0) return true;
        return false;
    }


    /*
        worthQuantizing(info):
        - the big 2-D matrices and nothing else. Norms and biases are vectors,
          they are a rounding error in the total, and quantising them costs
          accuracy for no saving. The row length has to divide into blocks
    */
    static bool endsWith(const std::string& s, const std::string& tail) {
        return s.size() >= tail.size()
            && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
    }

    static bool worthQuantizing(const std::string& name, const TensorInfo& info) {
        /*
            A router is the one big matrix that must stay exact. Rounding any
            other weight only nudges its output; rounding the router changes
            WHICH experts run, and swapping one expert for another is a
            discontinuous change rather than a small one. Routers are a tenth
            of a percent of the weights, so exactness there is free.
        */
        if (endsWith(name, ".mlp.gate.weight")) return false;

        /*
            The same argument for the other small matrices whose outputs
            choose rather than compute. A hyper-connection's projection goes
            through a softmax and twenty rounds of Sinkhorn normalisation to
            become the weights that mix the residual streams, and an
            attention indexer picks which tokens a layer gets to see at all.
            kv_b_proj is widened to float at load anyway, so rounding it on
            the way would be pure loss.
        */
        if (name.find(".hc_") != std::string::npos
            || name.find(".indexer.") != std::string::npos
            || endsWith(name, ".kv_b_proj.weight")) return false;

        return (info.dtype == "BF16" || info.dtype == "F8_E4M3")
            && info.shape.size() == 2
            && info.numel() >= 65536
            && info.shape[1] % quant::BLOCK == 0;
    }

    /*
        typeFor(name, requested):
        - the format one matrix is actually stored in. Q8 and Q4 apply to
          every matrix. Q3 and Q2 apply only to the MLP - the routed experts
          and the dense feed-forward - and everything else is held at Q4.
        - two bits on every matrix wrecks a model: a 35B MoE at uniform Q2
          produced a sentence and then repeated one syllable. The damage is
          not spread evenly. Attention, the shared expert and the output head
          are read for every token, and the head picks every token; a routed
          expert is one of hundreds, a few of which run per token, and its
          error is averaged with theirs. The experts are also nearly all of
          the weights, so keeping the rest at Q4 barely changes the size -
          the same split llama.cpp's Q2_K and Q3_K make
    */
    static quant::Type typeFor(const std::string& name, quant::Type requested) {
        if (!quant::isLowBit(requested)) return requested;
        const bool mlp = name.find(".mlp.") != std::string::npos
                      || name.find(".block_sparse_moe.") != std::string::npos
                      || name.find(".feed_forward.") != std::string::npos;
        const bool shared = name.find("shared_expert") != std::string::npos;
        return mlp && !shared ? requested : quant::Type::Q4;
    }

    bool load(const fs::path& directory, bool widenToFloat = true,
              const LoadProgress& onProgress = {},
              quant::Type quantise = quant::Type::None) {
        error.clear();
        shards.clear();
        where.clear();
        slots.clear();
        perturbedValues = 0;
        changedValues = 0;
        tensors.clear();
        raw.clear();
        quantized.clear();
        fp8.clear();
        blockScales.clear();
        onDisk.clear();
        diskFiles.clear();
        diskReaders = std::make_shared<DiskReaders>();
        widen = widenToFloat;
        quantType = quantise;
        loadStats = {};

        const fs::path index = directory / "model.safetensors.index.json";
        std::vector<std::string> files;

        if (fs::exists(index)) {
            const files::json::ParseResult parsed = files::json::parseFile(index);
            if (!parsed.ok) { error = "index: " + parsed.error; return false; }

            const files::json::Value& map = parsed.value["weight_map"];
            if (!map.isObject()) { error = "index: no weight_map"; return false; }

            // the map repeats a shard name once per tensor; collect uniques
            for (const files::json::Member& m : map.object) {
                const std::string file = m.second.asString();
                bool seen = false;
                for (const std::string& f : files) if (f == file) { seen = true; break; }
                if (!seen) files.push_back(file);
            }
        } else if (fs::exists(directory / "model.safetensors")) {
            files.push_back("model.safetensors");
        } else {
            error = "no model.safetensors or index in " + directory.string();
            return false;
        }

        // total up front so the caller can show one bar across every shard
        size_t grandTotal = 0;
        for (const std::string& f : files) {
            std::error_code ec;
            grandTotal += static_cast<size_t>(fs::file_size(directory / f, ec));
        }

        shards.resize(files.size());
        size_t done = 0;
        const size_t memory = platform::totalMemory();
        const bool forgetCopied = memory && grandTotal > memory / 2;

        /*
            Quantising converts every tensor into memory it owns, so the file
            bytes are only ever scratch - which means they need never all be
            resident at once. Read the header, then one tensor at a time.

            The plain bfloat16 path cannot do this: its tensors are VIEWS
            onto the file bytes, so those bytes have to stay.
        */
        const bool stream = (quantType != quant::Type::None) || synthesise || perturb
                         || static_cast<bool>(deviceSink);

        /* nothing is read when every value is synthesised, scales included */
        if (!synthesise && !loadBlockScales(directory, files)) return false;

        for (size_t i = 0; i < files.size(); ++i) {
            std::error_code ec;
            const size_t shardBytes = static_cast<size_t>(fs::file_size(directory / files[i], ec));

            const auto payloadBeginTime = std::chrono::steady_clock::now();
            const bool opened = stream
                ? shards[i].loadHeader(directory / files[i])
                : shards[i].load(directory / files[i], onProgress, done, grandTotal,
                                 [this](const std::string& name) {
                                     return skipped(name) || keptOnDisk(name);
                                 });

            if (!opened) {
                error = files[i] + ": " + shards[i].error;
                return false;
            }

            if (!stream) {
                loadStats.readSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - payloadBeginTime).count();
                for (const auto& entry : shards[i].entries)
                    if (!skipped(entry.first)) loadStats.inputBytes += entry.second.byteCount();
            }
            ShardReader reader;
            if (stream && !synthesise
                && !reader.open(directory / files[i], shards[i].payloadBegin)) {
                error = files[i] + ": " + reader.error;
                return false;
            }
            done += shardBytes;

            size_t shardDone = 0;

            // Safetensors JSON object order need not match payload order.
            // Read forward through the file instead of seeking by hash order.
            std::vector<size_t> order(shards[i].entries.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return shards[i].entries[a].second.begin < shards[i].entries[b].second.begin;
            });
            for (size_t at : order) {
                const auto& e = shards[i].entries[at];
                if (skipped(e.first)) continue;

                where.emplace_back(e.first, i);

                Slot slot;
                slot.shard = i;

                /* left in the file: note where, read rows later */
                if (keptOnDisk(e.first)) {
                    if (diskFiles.empty() || diskFiles.back() != directory / files[i])
                        diskFiles.push_back(directory / files[i]);
                    DiskTensor d;
                    d.file   = diskFiles.size() - 1;
                    d.offset = shards[i].payloadBegin + e.second.begin;
                    d.info   = e.second;
                    onDisk.emplace(e.first, d);
                    slots.emplace(e.first, slot);
                    continue;
                }

                if (synthesise || perturb) {
                    const uint8_t* source = nullptr;
                    if (perturb) {
                        source = reader.read(e.second, true);
                        if (!source) {
                            error = e.first + ": " + reader.error;
                            return false;
                        }
                    }

                    if (!fillAdjusted(e.first, e.second, slot, source)) return false;

                    shardDone += e.second.byteCount();
                    if (onProgress)
                        onProgress(done - shardBytes + shardDone,
                                   grandTotal ? grandTotal : shardBytes, files[i]);

                    slots.emplace(e.first, slot);
                    continue;
                }

                if (stream) {
                    const auto readBegin = std::chrono::steady_clock::now();
                    const uint8_t* bytes = reader.read(e.second, true);
                    loadStats.readSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - readBegin).count();
                    loadStats.inputBytes += e.second.byteCount();
                    const auto convertBegin = std::chrono::steady_clock::now();
                    if (!bytes) {
                        error = e.first + ": " + reader.error;
                        return false;
                    }

                    /* the bar advances per tensor now rather than per chunk,
                       which is finer-grained and costs nothing */
                    shardDone += e.second.byteCount();
                    if (onProgress)
                        onProgress(done - shardBytes + shardDone,
                                   grandTotal ? grandTotal : shardBytes, files[i]);

                    if (quantType != quant::Type::None && worthQuantizing(e.first, e.second)) {
                        quant::QuantTensor q;
                        if (e.second.dtype == "F8_E4M3") {
                            const auto found = blockScales.find(e.first);
                            const bool scaled = found != blockScales.end() && found->second.shape.size() == 2;
                            const auto view = quant::makeFp8(
                                std::shared_ptr<uint8_t[]>(std::shared_ptr<uint8_t[]>(), const_cast<uint8_t*>(bytes)),
                                e.second.shape[0], e.second.shape[1], scaled ? found->second.storage : nullptr,
                                scaled ? found->second.shape[0] : 0, scaled ? found->second.shape[1] : 0);
                            q = quant::quantizeFp8(view, typeFor(e.first, quantType));
                        } else {
                            q = quant::quantize(reinterpret_cast<const uint16_t*>(bytes),
                                                e.second.shape[0], e.second.shape[1],
                                                typeFor(e.first, quantType));
                        }

                        /* taken: q goes out of scope here, and with it the
                           only host copy of the codes */
                        if (!(deviceSink && deviceSink({e.first, e.second, &q, nullptr}))) {
                            slot.quantAt = quantized.size();
                            quantized.emplace_back(e.first, std::move(q));
                        }
                    } else if (quantType == quant::Type::None && e.second.dtype == "BF16"
                               && e.second.shape.size() == 2) {
                        /*
                            Only reached when streaming for the device sink
                            without quantising. A matrix it declines needs a
                            copy of its own: the reader's buffer is reused
                            for the next tensor, so it cannot alias the file
                            bytes the way the non-streaming path does
                        */
                        if (!(deviceSink && deviceSink({e.first, e.second, nullptr, bytes}))) {
                            Tensor<uint16_t> owned(e.second.shape);
                            std::memcpy(owned.ptr, bytes, e.second.byteCount());
                            slot.rawAt = raw.size();
                            raw.emplace_back(e.first, std::move(owned));
                        }
                    } else {
                        // everything else stays float: small, worth the bits
                        slot.tensorAt = tensors.size();
                        tensors.emplace_back(e.first, widenScaled(e.first, e.second, bytes));
                    }
                    loadStats.conversionSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - convertBegin).count();
                    if (forgetCopied) reader.forget(e.second);
                } else if (widen) {
                    slot.tensorAt = tensors.size();
                    if (e.second.dtype == "F8_E4M3")
                        tensors.emplace_back(e.first, widenScaled(e.first, e.second,
                            reinterpret_cast<const uint8_t*>(shards[i].blob->data())
                                + shards[i].payloadBegin + e.second.begin));
                    else
                        tensors.emplace_back(e.first, shards[i].tensor(e.first));
                } else if (e.second.dtype == "F8_E4M3") {
                    slot.fp8At = fp8.size();
                    fp8.emplace_back(e.first, shards[i].rawFP8(e.first));
                } else {
                    slot.rawAt = raw.size();
                    raw.emplace_back(e.first, shards[i].rawBF16(e.first));
                }

                slots.emplace(e.first, slot);
            }

            /*
                When widening, release this shard's raw bytes before reading
                the next one: every tensor now owns its own memory, so the
                file bytes are genuinely freed and peak stays near the size of
                the finished weights rather than the sum of both.

                When NOT widening the blob has to stay: the bfloat16 views
                alias it, and the small tensors that are still converted on
                demand read from it too.
            */
            /* the streaming path never held the bytes in the first place;
               the widening one owns every tensor by now, so they can go */
            if (widen) shards[i].blob.reset();
        }

        return !where.empty();
    }

    /*
        fillAdjusted(name, info, slot, source):
        - one tensor's values, decided in floats and then placed exactly
          where a plain read would have put them.

        With source null the buffer starts empty and `synthesise` supplies
        the numbers: nothing is read. With source given it starts as the real
        weights and `perturb` changes them.

        Either way the result is narrowed back to bfloat16 before it is
        stored or quantised, because that is the precision the checkpoint
        itself has. It also means a perturbation smaller than bfloat16 can
        represent disappears, which is why the values that really changed
        are counted rather than assumed.
    */
    bool fillAdjusted(const std::string& name, const TensorInfo& info, Slot& slot,
                      const uint8_t* source) {
        const size_t n = info.numel();

        std::vector<float> values;
        try {
            values.resize(n);
        } catch (const std::bad_alloc&) {
            error = name + ": out of memory holding "
                  + std::to_string(n / (1024 * 1024)) + "M values";
            return false;
        }

        if (source) {
            Tensor<float> real = widenScaled(name, info, source);
            std::copy(real.ptr, real.ptr + n, values.data());
        }

        /* narrowing the original first means the comparison below is
           bfloat16 against bfloat16, and counts only the changes that
           actually survive into the stored weights */
        std::vector<uint16_t> before;
        if (source) {
            before.resize(n);
            for (size_t i = 0; i < n; ++i)
                before[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(values[i]) >> 16);
        }

        if (source) perturb(name, info, values.data());
        else        synthesise(name, info, values.data());

        /*
            Narrow in place. A uint16 is half the width of a float, so
            writing element i never reaches bytes that element i or later
            still has to be read from
        */
        uint16_t* narrowed = reinterpret_cast<uint16_t*>(values.data());
        for (size_t i = 0; i < n; ++i)
            narrowed[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(values[i]) >> 16);

        if (source) {
            perturbedValues += n;
            for (size_t i = 0; i < n; ++i)
                if (before[i] != narrowed[i]) ++changedValues;
        }

        if (quantType != quant::Type::None && worthQuantizing(name, info)) {
            slot.quantAt = quantized.size();
            quantized.emplace_back(name, quant::quantize(narrowed, info.shape[0],
                                                         info.shape[1], typeFor(name, quantType)));
            return true;
        }

        if (quantType == quant::Type::None && info.shape.size() == 2) {
            // matrices stay bfloat16, exactly as a real checkpoint's would
            Tensor<uint16_t> out(info.shape);
            std::copy(narrowed, narrowed + n, out.ptr);
            slot.rawAt = raw.size();
            raw.emplace_back(name, std::move(out));
            return true;
        }

        Tensor<float> out = Tensor<float>::uninitialized(info.shape);
        for (size_t i = 0; i < n; ++i)
            out.ptr[i] = std::bit_cast<float>(static_cast<uint32_t>(narrowed[i]) << 16);

        slot.tensorAt = tensors.size();
        tensors.emplace_back(name, std::move(out));
        return true;
    }


    size_t shardCount() const { return shards.size(); }
    size_t count() const { return where.size(); }

    const Slot* slot(const std::string& name) const {
        const auto it = slots.find(name);
        return it == slots.end() ? nullptr : &it->second;
    }

    bool contains(const std::string& name) const { return slots.count(name) != 0; }

    std::vector<std::string> names() const {
        std::vector<std::string> out;
        out.reserve(where.size());
        for (const auto& w : where) out.push_back(w.first);
        return out;
    }

    Tensor<float> tensor(const std::string& name) const {
        const Slot* s = slot(name);
        if (!s) return Tensor<float>();
        if (s->tensorAt != NONE) return tensors[s->tensorAt].second;

        /* never read, so there is nothing in memory to hand out: rows of
           it come from readRow */
        if (onDisk.count(name)) return Tensor<float>();

        // not widened at load time, so convert this one on demand
        return shards[s->shard].tensor(name);
    }

    Tensor<uint16_t> rawBF16(const std::string& name) const {
        const Slot* s = slot(name);
        return (s && s->rawAt != NONE) ? raw[s->rawAt].second : Tensor<uint16_t>();
    }

    quant::QuantTensor quantTensor(const std::string& name) const {
        const Slot* s = slot(name);
        return (s && s->quantAt != NONE) ? quantized[s->quantAt].second
                                         : quant::QuantTensor();
    }

    /* an FP8 matrix kept as codes, with its tile scales attached */
    quant::Fp8Tensor fp8Tensor(const std::string& name) const {
        const Slot* s = slot(name);
        if (!s || s->fp8At == NONE) return quant::Fp8Tensor();

        const Tensor<uint8_t>& codes = fp8[s->fp8At].second;
        if (!codes.storage || codes.shape.size() != 2) return quant::Fp8Tensor();

        const auto found = blockScales.find(name);
        if (found == blockScales.end() || found->second.shape.size() != 2)
            return quant::makeFp8(codes.storage, codes.shape[0], codes.shape[1], nullptr, 0, 0);

        const Tensor<float>& sc = found->second;
        return quant::makeFp8(codes.storage, codes.shape[0], codes.shape[1],
                              sc.storage, sc.shape[0], sc.shape[1]);
    }


    /*
        widenScaled(name, info, bytes):
        - a tensor as real floats. For everything but FP8 that is the plain
          widening; an FP8 weight also has each of its tiles multiplied by
          the scale stored for it, without which every value is off by a
          factor that changes from tile to tile
    */
    Tensor<float> widenScaled(const std::string& name, const TensorInfo& info,
                              const uint8_t* bytes) const {
        if (info.dtype != "F8_E4M3" || info.shape.size() != 2)
            return Safetensors::widenFrom(info, bytes);

        /* decoded and scaled a row at a time across the pool: under --q8 or
           --q4 every one of GLM-5.3's 314 billion FP8 weights comes through
           here, which on one thread is most of the load */
        const size_t rows = info.shape[0], cols = info.shape[1];
        const auto found = blockScales.find(name);
        const bool scaled = found != blockScales.end() && found->second.shape.size() == 2;

        const quant::Fp8Tensor view = quant::makeFp8(
            std::shared_ptr<uint8_t[]>(std::shared_ptr<uint8_t[]>(), const_cast<uint8_t*>(bytes)),
            rows, cols,
            scaled ? found->second.storage : nullptr,
            scaled ? found->second.shape[0] : 0, scaled ? found->second.shape[1] : 0);

        Tensor<float> out = Tensor<float>::uninitialized(info.shape);
        kernels::Pool::instance().run(rows, [&](size_t begin, size_t end) {
            for (size_t r = begin; r < end; ++r) view.dequantRow(r, out.ptr + r * cols);
        });
        return out;
    }


    /*
        loadBlockScales(directory, files):
        - every <weight>_scale_inv in the checkpoint, read ahead of the main
          pass. Costs one extra header read per shard, and nothing more at
          all when the checkpoint has no FP8 in it
    */
    bool loadBlockScales(const fs::path& directory, const std::vector<std::string>& files) {
        static const std::string SUFFIX = "_scale_inv";

        /* a shard per thread: thousands of tiny reads each, which on a
           network filesystem is latency rather than bandwidth, and latency
           only overlaps if the shards are read at the same time */
        std::vector<std::vector<std::pair<std::string, Tensor<float>>>> found(files.size());
        std::vector<std::string> errors(files.size());

        kernels::Pool::instance().run(files.size(), [&](size_t begin, size_t end) {
            for (size_t f = begin; f < end; ++f) {
                Safetensors header;
                if (!header.loadHeader(directory / files[f])) {
                    errors[f] = files[f] + ": " + header.error;
                    continue;
                }

                ShardReader reader;
                bool opened = false;

                for (const auto& e : header.entries) {
                    if (!endsWith(e.first, SUFFIX) || skipped(e.first)) continue;

                    if (!opened) {
                        if (!reader.open(directory / files[f], header.payloadBegin)) {
                            errors[f] = files[f] + ": " + reader.error;
                            break;
                        }
                        opened = true;
                    }

                    const uint8_t* bytes = reader.read(e.second);
                    if (!bytes) { errors[f] = e.first + ": " + reader.error; break; }

                    found[f].emplace_back(e.first.substr(0, e.first.size() - SUFFIX.size()),
                                          Safetensors::widenFrom(e.second, bytes));
                }
            }
        });

        for (size_t f = 0; f < files.size(); ++f) {
            if (!errors[f].empty()) { error = errors[f]; return false; }
            for (auto& [name, scale] : found[f]) blockScales[name] = std::move(scale);
        }
        return true;
    }

    const TensorInfo* info(const std::string& name) const {
        const Slot* s = slot(name);
        return s ? shards[s->shard].info(name) : nullptr;
    }

    /*
        Both counts come from the header rather than from whichever list
        happens to be populated. An F32 checkpoint loaded with widen=false
        fills neither: its tensors are handed out as aliasing views on
        demand, so counting the lists would report zero for a model that is
        very much resident.
    */
    size_t parameterCount() const {
        size_t total = 0;
        for (const auto& w : where) {
            const TensorInfo* i = shards[w.second].info(w.first);
            if (i) total += i->numel();
        }
        return total;
    }

    /* the weights actually resident, which is what matters, not the file
       size on disk */
    size_t residentBytes() const {
        size_t total = 0;
        for (const auto& t : quantized) total += t.second.byteCount();
        for (const auto& t : raw)       total += t.second.numel() * sizeof(uint16_t);
        for (const auto& t : fp8)       total += t.second.numel();
        for (const auto& t : tensors)   total += t.second.numel() * sizeof(float);

        if (total) return total;

        // nothing materialised: F32 views handed out on demand
        for (const auto& w : where) {
            const TensorInfo* i = shards[w.second].info(w.first);
            if (i) total += widen ? i->numel() * sizeof(float) : i->byteCount();
        }
        return total;
    }


    /*
        estimateResident(directory, type):
        - what the weights will occupy once loaded, from the file sizes alone.
          Needed before anything is read, so the caller can refuse a model
          that will not fit rather than discovering it halfway through
    */
    static size_t estimateResident(const fs::path& directory, quant::Type type) {
        const size_t onDisk = weightBytesOnDisk(directory);
        return static_cast<size_t>(double(onDisk) * quant::bytesPerWeight(type) / 2.0);
    }

    /* the largest single shard, which is the transient cost during load */
    /*
        shardFiles(directory):
        - the shard names in order, from the index if there is one and the
          single file if there is not. Everything that wants to size a
          checkpoint up front needs this, so it is written once
    */
    static std::vector<std::string> shardFiles(const fs::path& directory) {
        std::error_code ec;
        std::vector<std::string> files;

        const fs::path index = directory / "model.safetensors.index.json";
        if (fs::exists(index, ec)) {
            const files::json::ParseResult parsed = files::json::parseFile(index);
            const files::json::Value& map = parsed.value["weight_map"];

            for (const files::json::Member& m : map.object) {
                const std::string file = m.second.asString();
                bool already = false;
                for (const std::string& f : files) if (f == file) { already = true; break; }
                if (!already) files.push_back(file);
            }
            return files;
        }

        if (fs::exists(directory / "model.safetensors", ec))
            files.push_back("model.safetensors");
        return files;
    }


    /*
        Plan:
        - what a load will actually cost, worked out from the headers before
          a byte of payload is touched.

        Scaling the on-disk total by a bytes-per-weight ratio is close but
        not close enough to refuse a model on: it credits neither the
        branches that are skipped nor the routers deliberately left exact,
        and on an 80B checkpoint that is most of a gigabyte of slack in a
        decision with only a few to spare. Reading 41 headers costs
        milliseconds and the answer is exact.
    */
    struct Plan {
        size_t      onDisk = 0;
        size_t      resident = 0;
        size_t      largestTensor = 0;     // the high-water mark while loading
        size_t      largestSynthetic = 0;  // and when the values are made up
        size_t      tensorCount = 0;
        bool        ok = false;
        std::string error;

        size_t peak() const { return resident + largestTensor; }

        /* synthesising works in floats before narrowing, so the one tensor
           in flight is twice the width it would be read at */
        size_t syntheticPeak() const { return resident + largestSynthetic; }
    };

    static Plan plan(const fs::path& directory, quant::Type type,
                     const std::vector<std::string>& skipPrefixes = {},
                     const std::vector<std::string>& diskPatterns = {}) {
        Plan out;
        const std::vector<std::string> files = shardFiles(directory);
        if (files.empty()) {
            out.error = "no model.safetensors or index in " + directory.string();
            return out;
        }

        const bool streaming = (type != quant::Type::None);

        for (const std::string& file : files) {
            std::error_code ec;
            out.onDisk += static_cast<size_t>(fs::file_size(directory / file, ec));

            Safetensors shard;
            if (!shard.loadHeader(directory / file)) {
                out.error = file + ": " + shard.error;
                return out;
            }

            for (const auto& e : shard.entries) {
                bool skip = false;
                for (const std::string& prefix : skipPrefixes)
                    if (e.first.compare(0, prefix.size(), prefix) == 0) { skip = true; break; }
                if (skip) continue;

                ++out.tensorCount;

                /* kept in the file, so it costs no memory at all */
                bool disk = false;
                for (const std::string& p : diskPatterns)
                    if (e.first.find(p) != std::string::npos) { disk = true; break; }
                if (disk) continue;

                if (worthQuantizing(e.first, e.second)) {
                    quant::QuantTensor shape;
                    shape.type   = typeFor(e.first, type);
                    shape.outDim = e.second.shape[0];
                    shape.inDim  = e.second.shape[1];
                    out.resident += shape.byteCount();
                } else if (streaming) {
                    out.resident += e.second.numel() * sizeof(float);
                } else {
                    out.resident += e.second.byteCount();
                }

                /*
                    Streaming holds exactly one tensor beyond the finished
                    weights, so the high-water mark is the largest of them.
                    The bfloat16 path has no transient at all: the file bytes
                    ARE the weights, aliased rather than converted
                */
                if (streaming) {
                    // FP8 conversion uses one float row per worker, not a
                    // tensor-sized FP32 intermediate. Unquantized matrices
                    // still need their complete widened destination.
                    const size_t scratch = e.second.dtype == "F8_E4M3" && worthQuantizing(e.first, e.second)
                        ? e.second.shape[1] * sizeof(float) * std::max<size_t>(1, std::thread::hardware_concurrency())
                        : 0;
                    const size_t inFlight = e.second.byteCount() + scratch;
                    out.largestTensor = std::max(out.largestTensor, inFlight);
                }

                out.largestSynthetic = std::max(out.largestSynthetic,
                                                e.second.numel() * sizeof(float));
            }
        }

        out.ok = true;
        return out;
    }


    static size_t largestShardBytes(const fs::path& directory) {
        std::error_code ec;
        size_t largest = 0;

        const fs::path index = directory / "model.safetensors.index.json";
        if (fs::exists(index, ec)) {
            const files::json::ParseResult parsed = files::json::parseFile(index);
            const files::json::Value& map = parsed.value["weight_map"];

            std::vector<std::string> seen;
            for (const files::json::Member& m : map.object) {
                const std::string file = m.second.asString();
                bool already = false;
                for (const std::string& f : seen) if (f == file) { already = true; break; }
                if (already) continue;
                seen.push_back(file);
                largest = std::max(largest,
                    static_cast<size_t>(fs::file_size(directory / file, ec)));
            }
            return largest;
        }

        return static_cast<size_t>(fs::file_size(directory / "model.safetensors", ec));
    }

    /* the bytes on disk, which is what has to be read and, for a bfloat16
       checkpoint kept as-is, roughly what ends up resident */
    static size_t weightBytesOnDisk(const fs::path& directory) {
        std::error_code ec;
        size_t total = 0;

        const fs::path index = directory / "model.safetensors.index.json";
        if (fs::exists(index, ec)) {
            const files::json::ParseResult parsed = files::json::parseFile(index);
            const files::json::Value& map = parsed.value["weight_map"];

            std::vector<std::string> seen;
            for (const files::json::Member& m : map.object) {
                const std::string file = m.second.asString();
                bool already = false;
                for (const std::string& f : seen) if (f == file) { already = true; break; }
                if (already) continue;
                seen.push_back(file);
                total += static_cast<size_t>(fs::file_size(directory / file, ec));
            }
            return total;
        }

        return static_cast<size_t>(fs::file_size(directory / "model.safetensors", ec));
    }

    size_t byteSize() const {
        size_t total = 0;
        for (const Safetensors& s : shards) total += s.blob ? s.blob->size() : 0;
        return total;
    }
};

} // !namespace ai
