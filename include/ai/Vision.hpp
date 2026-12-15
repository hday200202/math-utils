#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "LocalModel.hpp"

/* stb_image trips a known GCC false positive once its loader is inlined at
   -O3: it cannot see that the decoded pixels never point into the stack
   context they were read through. Silenced around the include, since the
   pragma state where stb's functions are DEFINED is what GCC consults */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-local-addr"
#include "../files/Image.hpp"
#pragma GCC diagnostic pop

/*
    Vision.hpp

    Images into a Qwen vision-language model: Qwen3-VL's tower as Qwen3.5
    and Qwen4 carry it (model_type qwen3_5_vision / qwen4_moe_vision).

    How a picture becomes tokens
    - the image is resized so both sides are multiples of 32 (patch 16 times
      a 2x2 merge) and its area sits between the processor's min and max,
      then scaled to [-1, 1] by the processor's mean and std
    - it is cut into 16x16 patches. Each is one row of 3*2*16*16 values: a
      Conv3d over (channel, time, y, x), and a still image is two identical
      frames in time. The rows go in 2x2-block order - every four that will
      be merged sit next to each other - so the merge is a reshape
    - 27 ViT blocks over all the patches at once, attending both ways, with a
      learned position table bilinearly resampled to the image's grid and a
      2D rotary embedding (half the frequencies follow the row, half the
      column)
    - the merger: a LayerNorm, then every four neighbouring patches side by
      side into one vector, and an MLP out to the language model's width.
      One row per 32x32 pixels, and each row stands in for one
      <|image_pad|> token in the prompt

    What the language model does differently with them
    - the image's rows replace the pad tokens' embeddings
    - M-RoPE: each image token sits at (t, t + row, t + col), where t is where
      the image starts, and the text after carries on from t + max(rows,
      cols) rather than from its slot. LocalModel already rotates by three
      axes (LocalConfig::ropeAxis); runPrompt below works out the positions
      and the shift the cache keeps for everything that follows
*/

namespace ai {

/* ========================================================================= //
    Config
// ========================================================================= */

struct VisionConfig {
    size_t depth = 0, hidden = 0, heads = 0, intermediate = 0;
    size_t patch = 16, merge = 2, temporal = 2, channels = 3;
    size_t outHidden = 0, numPositions = 0;
    float  ropeTheta = 10000.0f, eps = 1e-6f;

    /* the image processor's limits, in pixels of the RESIZED image */
    size_t minPixels = 65536, maxPixels = 16777216;
    float  mean[3] = {0.5f, 0.5f, 0.5f}, stdev[3] = {0.5f, 0.5f, 0.5f};

    /* the prompt's tokens for an image */
    size_t imageToken = 0, visionStart = 0, visionEnd = 0;

    std::string error;

    size_t headDim() const { return heads ? hidden / heads : 0; }
    size_t factor()  const { return patch * merge; }
    size_t patchWidth() const { return channels * temporal * patch * patch; }

    bool loadFrom(const files::json::Value& root, const files::json::Value& processor) {
        error.clear();
        const files::json::Value& v = root["vision_config"];
        if (!v.isObject()) { error = "config.json has no vision_config: not a vision-language model"; return false; }

        /* some checkpoints carry the parent's name here - Chandra 2 says
           "qwen3_5" - which transformers maps to the same tower */
        std::string type = v["model_type"].asString("");
        if (type == "qwen3_5" || type == "qwen4_moe" || type == "qwen3_5_moe") type += "_vision";
        if (type != "qwen3_5_vision" && type != "qwen4_moe_vision" && type != "qwen3_5_moe_vision") {
            error = "unsupported vision tower \"" + type + "\"";
            return false;
        }
        if (!v["deepstack_visual_indexes"].array.empty()) {
            error = "deepstack vision features are not supported";
            return false;
        }
        const std::string act = v["hidden_act"].asString("gelu_pytorch_tanh");
        if (act != "gelu_pytorch_tanh") { error = "unsupported vision activation " + act; return false; }

        depth        = v["depth"].asSize(0);
        hidden       = v["hidden_size"].asSize(0);
        heads        = v["num_heads"].asSize(0);
        intermediate = v["intermediate_size"].asSize(0);
        patch        = v["patch_size"].asSize(16);
        merge        = v["spatial_merge_size"].asSize(2);
        temporal     = v["temporal_patch_size"].asSize(2);
        channels     = v["in_channels"].asSize(3);
        outHidden    = v["out_hidden_size"].asSize(0);
        numPositions = v["num_position_embeddings"].asSize(0);
        const files::json::Value& rope = v["rope_parameters"];
        ropeTheta = static_cast<float>(rope.isObject() ? rope["rope_theta"].asDouble(10000.0)
                                                       : v["rope_theta"].asDouble(10000.0));

        imageToken  = root["image_token_id"].asSize(0);
        visionStart = root["vision_start_token_id"].asSize(0);
        visionEnd   = root["vision_end_token_id"].asSize(0);

        /* newer processors give the limits as size.{shortest,longest}_edge,
           which despite the names are pixel COUNTS; older ones as
           min_pixels / max_pixels */
        if (processor.isObject()) {
            const files::json::Value& size = processor["size"];
            minPixels = processor["min_pixels"].asSize(size["shortest_edge"].asSize(minPixels));
            maxPixels = processor["max_pixels"].asSize(size["longest_edge"].asSize(maxPixels));
            for (size_t c = 0; c < 3; ++c) {
                mean[c]  = static_cast<float>(processor["image_mean"].array.size() == 3
                                              ? processor["image_mean"].array[c].asDouble(0.5) : 0.5);
                stdev[c] = static_cast<float>(processor["image_std"].array.size() == 3
                                              ? processor["image_std"].array[c].asDouble(0.5) : 0.5);
            }
        }

        const size_t side = static_cast<size_t>(std::lround(std::sqrt(double(numPositions))));
        if (!depth || !hidden || !heads || hidden % heads || headDim() % 4 || !intermediate ||
            !outHidden || !patch || !merge || channels != 3 || side * side != numPositions ||
            !imageToken || minPixels > maxPixels) {
            error = "vision_config is incomplete or inconsistent";
            return false;
        }
        return true;
    }
};


/* ========================================================================= //
    Preprocessing
// ========================================================================= */

/*
    VisionInput: one image, ready for the tower. patches holds gridH * gridW
    rows of patchWidth() values in 2x2-block order - exactly what the
    reference processor returns as pixel_values, with grid_thw (1, gridH,
    gridW) - so a test can hand in the reference's own pixels and compare
    the tower alone.
*/
struct VisionInput {
    std::vector<float> patches;
    size_t gridH = 0, gridW = 0;        // in patches

    size_t patchCount() const { return gridH * gridW; }
};

/*
    smartResize(height, width, factor, minPixels, maxPixels):
    - the processor's choice of size. Each side is rounded to the nearest
      multiple of factor - halves to even, as Python's round() does - and if
      that leaves the area outside the limits the aspect ratio is kept while
      both sides are scaled to bring it back inside, rounding toward the
      limit that was crossed
    - returns {0, 0} for an image too thin to have any shape at all
*/
inline std::pair<size_t, size_t> smartResize(size_t height, size_t width, size_t factor,
                                             size_t minPixels, size_t maxPixels) {
    if (!height || !width || !factor) return {0, 0};
    const double h = double(height), w = double(width), f = double(factor);
    if (std::max(h, w) / std::min(h, w) > 200.0) return {0, 0};

    double hBar = std::nearbyint(h / f) * f, wBar = std::nearbyint(w / f) * f;
    if (hBar * wBar > double(maxPixels)) {
        const double beta = std::sqrt(h * w / double(maxPixels));
        hBar = std::max(f, std::floor(h / beta / f) * f);
        wBar = std::max(f, std::floor(w / beta / f) * f);
    } else if (hBar * wBar < double(minPixels)) {
        const double beta = std::sqrt(double(minPixels) / (h * w));
        hBar = std::ceil(h * beta / f) * f;
        wBar = std::ceil(w * beta / f) * f;
    }
    return {static_cast<size_t>(hBar), static_cast<size_t>(wBar)};
}


/* ========================================================================= //
    The tower
// ========================================================================= */

struct VisionTower {
    VisionConfig cfg;
    mutable std::string error;

    struct Block {
        Tensor<float> norm1, norm1Bias, norm2, norm2Bias;
        Weight qkv, proj, fc1, fc2;
    };
    std::vector<Block> blocks;
    Weight        patchEmbed;                  // [hidden, patchWidth]
    Tensor<float> posEmbed;                    // [numPositions, hidden]
    Tensor<float> mergeNorm, mergeNormBias;
    Weight        mergeFc1, mergeFc2;

    bool loaded() const { return !blocks.empty(); }

    /* system memory the weights hold */
    size_t residentBytes() const {
        size_t bytes = posEmbed.numel() * sizeof(float);
        const auto add = [&](const Weight& w) {
            bytes += w.bf16.numel() * sizeof(uint16_t) + w.f32.numel() * sizeof(float)
                   + w.bias.numel() * sizeof(float);
        };
        add(patchEmbed); add(mergeFc1); add(mergeFc2);
        for (const Block& b : blocks) { add(b.qkv); add(b.proj); add(b.fc1); add(b.fc2); }
        return bytes;
    }

    /*
        load(directory):
        - the config, the processor's limits, and every tensor under
          model.visual. (or visual.) - the language model's loader reads
          past them. Matrices stay bfloat16, in their own memory rather
          than aliasing a shard, so only these few hundred megabytes are
          read and kept however large the checkpoint around them is
    */
    bool load(const fs::path& directory) {
        error.clear();
        blocks.clear();

        const files::json::ParseResult root = files::json::parseFile(directory / "config.json");
        if (!root.ok) { error = "config.json: " + root.error; return false; }
        files::json::Value processor;
        const fs::path pre = directory / "preprocessor_config.json";
        std::error_code ec;
        if (fs::exists(pre, ec)) {
            const files::json::ParseResult parsed = files::json::parseFile(pre);
            if (parsed.ok) processor = parsed.value;
        }
        if (!cfg.loadFrom(root.value, processor)) { error = cfg.error; return false; }

        std::unordered_map<std::string, Tensor<float>>    floats;
        std::unordered_map<std::string, Tensor<uint16_t>> halves;

        for (const std::string& file : ModelWeights::shardFiles(directory)) {
            Safetensors header;
            if (!header.loadHeader(directory / file)) { error = file + ": " + header.error; return false; }

            ShardReader reader;
            bool opened = false;
            for (const auto& [name, info] : header.entries) {
                std::string key;
                for (const char* prefix : {"model.visual.", "visual."})
                    if (name.rfind(prefix, 0) == 0) { key = name.substr(std::strlen(prefix)); break; }
                if (key.empty()) continue;

                if (!opened) {
                    if (!reader.open(directory / file, header.payloadBegin)) { error = reader.error; return false; }
                    opened = true;
                }
                const uint8_t* bytes = reader.read(info);
                if (!bytes) { error = name + ": " + reader.error; return false; }

                /* a matrix is kept at the width it was stored; norms,
                   biases and the position table are widened, being read
                   one row or one value at a time */
                if (info.dtype == "BF16" && info.shape.size() >= 2 && key != "pos_embed.weight") {
                    Tensor<uint16_t> t = Tensor<uint16_t>::uninitialized(info.shape);
                    std::memcpy(t.ptr, bytes, info.byteCount());
                    halves[key] = std::move(t);
                } else {
                    floats[key] = Safetensors::widenFrom(info, bytes);
                }
            }
        }

        /* a matrix by name, either width, flattened to [rows, rest] */
        const auto matrix = [&](const std::string& name, size_t outDim, size_t inDim, Weight& w) {
            w = Weight();
            if (auto it = halves.find(name + ".weight"); it != halves.end()) w.bf16 = it->second;
            else if (auto jt = floats.find(name + ".weight"); jt != floats.end()) w.f32 = jt->second;
            else { error = "missing " + name + ".weight"; return false; }
            const size_t n = w.isBF16() ? w.bf16.numel() : w.f32.numel();
            if (n != outDim * inDim) { error = name + ".weight has the wrong size"; return false; }
            w.outDim = outDim; w.inDim = inDim;
            if (auto bt = floats.find(name + ".bias"); bt != floats.end()) {
                if (bt->second.numel() != outDim) { error = name + ".bias has the wrong size"; return false; }
                w.bias = bt->second;
            }
            return true;
        };
        const auto vector = [&](const std::string& name, size_t n, Tensor<float>& out) {
            auto it = floats.find(name);
            if (it == floats.end() || it->second.numel() != n) { error = "missing or misshapen " + name; return false; }
            out = it->second;
            return true;
        };

        const size_t D = cfg.hidden, M = D * cfg.merge * cfg.merge;
        if (!matrix("patch_embed.proj", D, cfg.patchWidth(), patchEmbed)) return false;
        if (!vector("pos_embed.weight", cfg.numPositions * D, posEmbed)) return false;
        if (!vector("merger.norm.weight", D, mergeNorm) || !vector("merger.norm.bias", D, mergeNormBias))
            return false;
        if (!matrix("merger.linear_fc1", M, M, mergeFc1) ||
            !matrix("merger.linear_fc2", cfg.outHidden, M, mergeFc2)) return false;

        blocks.resize(cfg.depth);
        for (size_t l = 0; l < cfg.depth; ++l) {
            const std::string p = "blocks." + std::to_string(l) + ".";
            Block& b = blocks[l];
            if (!vector(p + "norm1.weight", D, b.norm1) || !vector(p + "norm1.bias", D, b.norm1Bias) ||
                !vector(p + "norm2.weight", D, b.norm2) || !vector(p + "norm2.bias", D, b.norm2Bias) ||
                !matrix(p + "attn.qkv", 3 * D, D, b.qkv) || !matrix(p + "attn.proj", D, D, b.proj) ||
                !matrix(p + "mlp.linear_fc1", cfg.intermediate, D, b.fc1) ||
                !matrix(p + "mlp.linear_fc2", D, cfg.intermediate, b.fc2)) {
                blocks.clear();
                return false;
            }
        }
        return true;
    }


    /*
        prepare(image):
        - an 8-bit image of any channel count to the tower's input. Gray is
          spread to three channels and alpha dropped; then the processor's
          resize, scale and normalise, and the cut into patches
        - the resize is Image::scale's filter rather than the reference's
          antialiased bicubic, so the pixels differ from it by a little;
          the model does not care, though its output will not match the
          reference's to the last digit
    */
    VisionInput prepare(const files::Image& image) const {
        VisionInput in;
        const auto [h, w] = smartResize(image.getHeight(), image.getWidth(), cfg.factor(),
                                        cfg.minPixels, cfg.maxPixels);
        if (!h || !w || !image.getChannels()) return in;

        const files::Image sized = (h == image.getHeight() && w == image.getWidth())
            ? image : image.scale(w, h);
        const uint8_t* px = sized.data();
        const size_t C = sized.getChannels();

        std::vector<float> rgb(h * w * 3);
        for (size_t i = 0; i < h * w; ++i)
            for (size_t c = 0; c < 3; ++c) {
                const uint8_t v = C >= 3 ? px[i * C + c] : px[i * C];
                rgb[i * 3 + c] = (float(v) / 255.0f - cfg.mean[c]) / cfg.stdev[c];
            }
        return patchify(rgb.data(), h, w);
    }

    /*
        patchify(rgb, height, width):
        - normalised [height][width][3] pixels, both sides multiples of
          patch * merge, into rows of (channel, time, y, x) in 2x2-block
          order: block row, block column, then the row and column within it
    */
    VisionInput patchify(const float* rgb, size_t height, size_t width) const {
        VisionInput in;
        const size_t P = cfg.patch, m = cfg.merge, T = cfg.temporal;
        in.gridH = height / P;
        in.gridW = width / P;
        const size_t row = cfg.patchWidth();
        in.patches.assign(in.patchCount() * row, 0.0f);

        size_t n = 0;
        for (size_t br = 0; br < in.gridH / m; ++br)
            for (size_t bc = 0; bc < in.gridW / m; ++bc)
                for (size_t ir = 0; ir < m; ++ir)
                    for (size_t ic = 0; ic < m; ++ic, ++n) {
                        const size_t y0 = (br * m + ir) * P, x0 = (bc * m + ic) * P;
                        float* out = &in.patches[n * row];
                        for (size_t c = 0; c < 3; ++c)
                            for (size_t t = 0; t < T; ++t)
                                for (size_t y = 0; y < P; ++y)
                                    for (size_t x = 0; x < P; ++x)
                                        out[((c * T + t) * P + y) * P + x] =
                                            rgb[((y0 + y) * width + x0 + x) * 3 + c];
                    }
        return in;
    }

    /* how many <|image_pad|> tokens an image becomes */
    size_t tokenCount(const VisionInput& in) const { return in.patchCount() / (cfg.merge * cfg.merge); }


    /*
        encode(input):
        - [tokenCount, outHidden]: one row per merged 2x2 block, in the same
          block order, ready to stand in for the pad tokens
    */
    std::vector<float> encode(const VisionInput& in) const {
        const size_t N = in.patchCount(), D = cfg.hidden, m = cfg.merge;
        if (!loaded() || !N || in.gridH % m || in.gridW % m || in.patches.size() != N * cfg.patchWidth())
            return {};

        std::vector<float> x(N * D);
        apply(in.patches.data(), patchEmbed, x.data(), N);

        /* where each row sits in the image, from its block order */
        std::vector<size_t> rowOf(N), colOf(N);
        for (size_t p = 0; p < N; ++p) {
            const size_t inCol = p % m, inRow = (p / m) % m;
            const size_t block = p / (m * m), blocksW = in.gridW / m;
            rowOf[p] = (block / blocksW) * m + inRow;
            colOf[p] = (block % blocksW) * m + inCol;
        }

        addPositions(x.data(), in, rowOf, colOf);

        /* the 2D rotary angles: the first quarter of each head's
           frequencies follow the row, the second the column, and the
           rotation pairs dimension j with j + headDim/2 */
        const size_t HD = cfg.headDim(), half = HD / 2, quarter = HD / 4;
        std::vector<float> cs(N * half), sn(N * half);
        for (size_t p = 0; p < N; ++p)
            for (size_t j = 0; j < half; ++j) {
                const size_t i = j % quarter;
                const float inv = 1.0f / std::pow(cfg.ropeTheta, float(2 * i) / float(half));
                const float angle = float(j < quarter ? rowOf[p] : colOf[p]) * inv;
                cs[p * half + j] = std::cos(angle);
                sn[p * half + j] = std::sin(angle);
            }

        std::vector<float> h(N * D), qkv(N * 3 * D), q(N * D), k(N * D), v(N * D),
                           attn(N * D), out(N * D), ff(N * cfg.intermediate);
        for (const Block& b : blocks) {
            for (size_t p = 0; p < N; ++p)
                layerNormRow(&x[p * D], b.norm1.ptr, b.norm1Bias.ptr, &h[p * D], D, cfg.eps);
            apply(h.data(), b.qkv, qkv.data(), N);

            for (size_t p = 0; p < N; ++p) {
                const float* row = &qkv[p * 3 * D];
                std::copy(row, row + D, &q[p * D]);
                std::copy(row + D, row + 2 * D, &k[p * D]);
                std::copy(row + 2 * D, row + 3 * D, &v[p * D]);
                for (size_t head = 0; head < cfg.heads; ++head) {
                    LocalModel::rotateHead(&q[p * D + head * HD], half, &cs[p * half], &sn[p * half]);
                    LocalModel::rotateHead(&k[p * D + head * HD], half, &cs[p * half], &sn[p * half]);
                }
            }

            attendAll(q.data(), k.data(), v.data(), attn.data(), N);
            apply(attn.data(), b.proj, out.data(), N);
            for (size_t i = 0; i < N * D; ++i) x[i] += out[i];

            for (size_t p = 0; p < N; ++p)
                layerNormRow(&x[p * D], b.norm2.ptr, b.norm2Bias.ptr, &h[p * D], D, cfg.eps);
            apply(h.data(), b.fc1, ff.data(), N);
            for (float& f : ff) f = geluTanhOf(f);
            apply(ff.data(), b.fc2, out.data(), N);
            for (size_t i = 0; i < N * D; ++i) x[i] += out[i];
        }

        /* the merger: normalise each patch, then four neighbours side by
           side - already adjacent, so the reshape is free - and the MLP */
        for (size_t p = 0; p < N; ++p)
            layerNormRow(&x[p * D], mergeNorm.ptr, mergeNormBias.ptr, &h[p * D], D, cfg.eps);
        const size_t tokens = N / (m * m), wide = D * m * m;
        std::vector<float> mid(tokens * wide), result(tokens * cfg.outHidden);
        apply(h.data(), mergeFc1, mid.data(), tokens);
        for (float& f : mid) f = 0.5f * f * (1.0f + std::erf(f * 0.7071067811865476f));
        apply(mid.data(), mergeFc2, result.data(), tokens);
        return result;
    }


    /*
        runPrompt(model, ids, cache, logits, images):
        - one prompt through the language model, with each run of image pad
          tokens in ids replaced by the rows of the matching image in
          `images`, in order. Every pad run must be exactly as long as its
          image's tokenCount - expandPads makes it so.
        - the rotary positions follow the reference's get_rope_index: text
          counts up one at a time; an image at t puts its token (i, j) at
          (t, t + i, t + j) and the text after it resumes at t + max(rows,
          cols). The cache keeps the difference, so the decode steps that
          follow need nothing from here.
        - false, with nothing run, if the pads and the images disagree
    */
    struct Encoded {
        std::vector<float> rows;    // [tokens, outHidden]
        size_t gridH = 0, gridW = 0;
    };

    Encoded encodeImage(const VisionInput& in) const {
        return {encode(in), in.gridH, in.gridW};
    }

    bool runPrompt(const LocalModel& model, const std::vector<size_t>& ids, LocalCache& cache,
                   float* logits, const std::vector<Encoded>& images) const {
        error.clear();
        const size_t count = ids.size(), H = model.cfg.hidden, m = cfg.merge;
        if (!count) return false;
        if (H != cfg.outHidden) { error = "the vision tower's width does not match the language model's"; return false; }

        std::vector<float>   rows(images.empty() ? 0 : count * H);
        std::vector<uint8_t> take(count, 0);
        std::vector<int32_t> positions(count * 3);

        const size_t startPos = cache.length;
        long long at = static_cast<long long>(startPos) + cache.ropeShift;
        size_t image = 0;
        for (size_t t = 0; t < count;) {
            if (ids[t] != cfg.imageToken) {
                positions[t * 3] = positions[t * 3 + 1] = positions[t * 3 + 2] = static_cast<int32_t>(at);
                ++at; ++t;
                continue;
            }
            if (image >= images.size()) { error = "more image placeholders than images"; return false; }
            const Encoded& e = images[image++];
            const size_t gh = e.gridH / m, gw = e.gridW / m, n = gh * gw;
            if (t + n > count || e.rows.size() != n * H) { error = "an image placeholder run is the wrong length"; return false; }
            for (size_t i = 0; i < n; ++i) {
                if (ids[t + i] != cfg.imageToken) { error = "an image placeholder run is the wrong length"; return false; }
                /* the rows are in block order, which merged is raster
                   order over the (gh, gw) grid of tokens */
                const size_t r = i / gw, c = i % gw;
                positions[(t + i) * 3]     = static_cast<int32_t>(at);
                positions[(t + i) * 3 + 1] = static_cast<int32_t>(at + static_cast<long long>(r));
                positions[(t + i) * 3 + 2] = static_cast<int32_t>(at + static_cast<long long>(c));
                std::copy(&e.rows[i * H], &e.rows[(i + 1) * H], &rows[(t + i) * H]);
                take[t + i] = 1;
            }
            if (t + n < count && ids[t + n] == cfg.imageToken) { error = "an image placeholder run is the wrong length"; return false; }
            at += static_cast<long long>(std::max(gh, gw));
            t += n;
        }
        if (image != images.size()) { error = "more images than image placeholders"; return false; }

        LocalSplice splice;
        splice.rows = rows.empty() ? nullptr : rows.data();
        splice.take = take.data();
        splice.positions = positions.data();
        model.forward(ids.data(), count, startPos, cache, logits, nullptr, &splice);
        cache.ropeShift = at - static_cast<long long>(startPos + count);
        return true;
    }

    /*
        expandPads(ids, counts):
        - the chat prompt carries ONE <|image_pad|> per image, between
          <|vision_start|> and <|vision_end|>; the processor widens each to
          as many pads as the image has tokens. counts[i] is that number
          for the i-th. Empty if the prompt does not hold exactly that many
          pads - text that happened to contain the pad token, say
    */
    std::vector<size_t> expandPads(const std::vector<size_t>& ids, const std::vector<size_t>& counts) const {
        std::vector<size_t> out;
        size_t image = 0;
        for (size_t id : ids) {
            if (id != cfg.imageToken) { out.push_back(id); continue; }
            if (image >= counts.size()) return {};
            out.insert(out.end(), counts[image++], cfg.imageToken);
        }
        return image == counts.size() ? out : std::vector<size_t>{};
    }

    /* the text that stands for one image in a user turn */
    static const char* placeholder() { return "<|vision_start|><|image_pad|><|vision_end|>"; }

private:
    /*
        the learned positions are a square table, resampled to the image's
        grid bilinearly with the corners aligned: grid row r of H reads the
        table at r * (side - 1) / (H - 1)
    */
    void addPositions(float* x, const VisionInput& in, const std::vector<size_t>& rowOf,
                      const std::vector<size_t>& colOf) const {
        const size_t D = cfg.hidden;
        const size_t side = static_cast<size_t>(std::lround(std::sqrt(double(cfg.numPositions))));
        const auto taps = [&](size_t index, size_t size, size_t tap[2], float weight[2]) {
            const float src = float(index) * float(side - 1) / float(std::max<size_t>(size - 1, 1));
            const float floor = std::floor(src);
            for (size_t o = 0; o < 2; ++o) {
                const long raw = static_cast<long>(floor) + static_cast<long>(o);
                tap[o] = static_cast<size_t>(std::clamp<long>(raw, 0, static_cast<long>(side) - 1));
                weight[o] = std::max(0.0f, 1.0f - std::fabs(src - floor - float(o)));
            }
        };
        for (size_t p = 0; p < rowOf.size(); ++p) {
            size_t th[2], tw[2];
            float wh[2], ww[2];
            taps(rowOf[p], in.gridH, th, wh);
            taps(colOf[p], in.gridW, tw, ww);
            for (size_t a = 0; a < 2; ++a)
                for (size_t b = 0; b < 2; ++b) {
                    const float w = wh[a] * ww[b];
                    const float* row = posEmbed.ptr + (th[a] * side + tw[b]) * D;
                    for (size_t i = 0; i < D; ++i) x[p * D + i] += w * row[i];
                }
        }
    }

    /*
        attention over every patch, both ways: a ViT has no causal mask.
        With thousands of patches this is two real matrix products per head
        rather than a dot product per (query, key) - scores = Q K^T, a
        softmax along each row, then scores V - so it goes through the same
        register-tiled kernel as the weights. Queries are taken a block at a
        time so the score matrix stays a few tens of megabytes however large
        the image
    */
    void attendAll(const float* q, const float* k, const float* v, float* out, size_t N) const {
        const size_t D = cfg.hidden, HD = cfg.headDim();
        const float scale = 1.0f / std::sqrt(float(HD));
        const size_t chunk = std::max<size_t>(1, std::min<size_t>(N, (size_t(16) << 20) / N));

        std::vector<float> qh(N * HD), kh(N * HD), vt(HD * N), oh(chunk * HD), scores(chunk * N);
        auto& pool = kernels::Pool::instance();
        for (size_t head = 0; head < cfg.heads; ++head) {
            for (size_t p = 0; p < N; ++p)
                for (size_t d = 0; d < HD; ++d) {
                    qh[p * HD + d] = q[p * D + head * HD + d] * scale;
                    kh[p * HD + d] = k[p * D + head * HD + d];
                    vt[d * N + p]  = v[p * D + head * HD + d];
                }

            for (size_t first = 0; first < N; first += chunk) {
                const size_t rows = std::min(chunk, N - first);
                kernels::matmulTiled(&qh[first * HD], scores.data(), rows, HD, N,
                    [&](size_t j, size_t from, size_t n, float* to) {
                        std::copy(&kh[j * HD + from], &kh[j * HD + from + n], to);
                    });
                pool.run(rows, [&](size_t begin, size_t end) {
                    for (size_t r = begin; r < end; ++r) {
                        float* row = &scores[r * N];
                        const float best = *std::max_element(row, row + N);
                        float sum = 0.0f;
                        for (size_t j = 0; j < N; ++j) { row[j] = std::exp(row[j] - best); sum += row[j]; }
                        const float inv = 1.0f / sum;
                        for (size_t j = 0; j < N; ++j) row[j] *= inv;
                    }
                });
                kernels::matmulTiled(scores.data(), oh.data(), rows, N, HD,
                    [&](size_t j, size_t from, size_t n, float* to) {
                        std::copy(&vt[j * N + from], &vt[j * N + from + n], to);
                    });
                for (size_t r = 0; r < rows; ++r)
                    std::copy(&oh[r * HD], &oh[(r + 1) * HD], out + (first + r) * D + head * HD);
            }
        }
    }
};

} // !namespace ai
