#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "../include/ai/Vision.hpp"

namespace fs = std::filesystem;

/*
    vision-testing: images through a Qwen vision-language model, against
    transformers' own Qwen3.5 (tools/qwen35_vl_oracle.py writes the tiny model
    and the reference dump).

        py tools/qwen35_vl_oracle.py
        ./bin/release/vision-testing [model-dir] [oracle-dir] [image]

    The parts that need no fixture - smart_resize's arithmetic, the patch
    order, pad expansion - are checked from the oracle's dump too, so without
    one only the M-RoPE axis map runs.
*/

static constexpr const char* COLOR_GREEN = "\033[32m";
static constexpr const char* COLOR_RED   = "\033[31m";
static constexpr const char* COLOR_GRAY  = "\033[90m";
static constexpr const char* COLOR_RESET = "\033[0m";

static int failures = 0;

static void check(const std::string& label, bool pass) {
    std::cout << (pass ? COLOR_GREEN : COLOR_RED) << "[" << (pass ? "PASS" : "FAIL") << "] "
              << COLOR_RESET << label << std::endl;
    if (!pass) ++failures;
}

static void note(const std::string& text) {
    std::cout << COLOR_GRAY << "       " << text << COLOR_RESET << std::endl;
}

static void section(const std::string& name) {
    std::cout << "\n=== " << name << " ===" << std::endl;
}

template <typename T>
static std::vector<T> readBin(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return {};
    const std::streamsize bytes = in.tellg();
    in.seekg(0);
    std::vector<T> out(static_cast<size_t>(bytes) / sizeof(T));
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(T)));
    return out;
}

/* largest |a - b| relative to the largest |b|, so the tolerance does not
   depend on how big the reference's numbers happen to be */
static double relError(const float* a, const float* b, size_t n) {
    double worst = 0.0, scale = 1e-12;
    for (size_t i = 0; i < n; ++i) {
        worst = std::max(worst, std::fabs(double(a[i]) - double(b[i])));
        scale = std::max(scale, std::fabs(double(b[i])));
    }
    return worst / scale;
}

static std::string num(double v) { char s[32]; std::snprintf(s, sizeof(s), "%.3g", v); return s; }


/* ========================================================================= //
    The M-RoPE axis map, from config alone
// ========================================================================= */

static void testAxisMap() {
    section("M-RoPE axis map");

    const auto axes = [](const char* rope, size_t headDim) {
        const std::string text = std::string(R"({"num_hidden_layers":1,"num_attention_heads":1,"hidden_size":)")
            + std::to_string(headDim) + R"(,"vocab_size":8,"head_dim":)" + std::to_string(headDim)
            + R"(,"rope_parameters":)" + rope + "}";
        ai::LocalConfig cfg;
        const files::json::ParseResult parsed = files::json::parse(text);
        cfg.loadFrom(parsed.value, *ai::specFor("qwen3_5_text"));
        std::string out;
        for (uint8_t a : cfg.ropeAxis) out += "thw"[a];
        return out.empty() ? cfg.error.empty() ? std::string("-") : "error: " + cfg.error : out;
    };

    /* Qwen4's real setting: 64 rotary dims, 32 frequencies, 11/11/10 */
    const std::string qwen4 = axes(
        R"({"rope_type":"default","rope_theta":1e7,"partial_rotary_factor":0.25,"mrope_section":[11,11,10],"mrope_interleaved":true})", 256);
    check("Qwen4's 11/11/10 interleaves t h w and ends t h", qwen4 == "thwthwthwthwthwthwthwthwthwthwth");
    note(qwen4);

    check("absent mrope_interleaved still interleaves",
          axes(R"({"rope_type":"default","partial_rotary_factor":0.5,"mrope_section":[3,3,2]})", 32) == "thwthwth");
    check("mrope_interleaved false gives contiguous runs",
          axes(R"({"rope_type":"default","partial_rotary_factor":0.5,"mrope_section":[3,3,2],"mrope_interleaved":false})", 32) == "ttthhhww");
    check("no mrope_section, no axis map",
          axes(R"({"rope_type":"default"})", 32) == "-");
    check("a contiguous section that does not add up is refused",
          axes(R"({"rope_type":"default","partial_rotary_factor":0.5,"mrope_section":[3,3,3],"mrope_interleaved":false})", 32).rfind("error", 0) == 0);
    /* the reference reads only the h and w counts when interleaving, so a
       total that disagrees is not its problem - the tiny Qwen4 has [2,1,1] */
    check("an interleaved section is dealt out whatever its total",
          axes(R"({"rope_type":"default","partial_rotary_factor":0.5,"mrope_section":[2,1,1]})", 32) == "thwttttt");
}


/* ========================================================================= //
    Against the reference
// ========================================================================= */

static void testOracle(const fs::path& modelDir, const fs::path& oracleDir) {
    const files::json::ParseResult manifest = files::json::parseFile(oracleDir / "manifest.json");
    if (!manifest.ok || !fs::exists(modelDir / "config.json")) {
        section("against transformers");
        std::cout << "    skipped: no fixture (py tools/qwen35_vl_oracle.py)" << std::endl;
        return;
    }
    const files::json::Value& m = manifest.value;

    section("smart_resize");
    {
        size_t agree = 0, total = 0;
        for (const files::json::Value& c : m["resize"].array) {
            const auto [h, w] = ai::smartResize(c.array[0].asSize(0), c.array[1].asSize(0), m["factor"].asSize(0),
                                                c.array[2].asSize(0), c.array[3].asSize(0));
            const bool same = h == c.array[4].asSize(0) && w == c.array[5].asSize(0);
            if (!same)
                note(std::to_string(c.array[0].asSize(0)) + "x" + std::to_string(c.array[1].asSize(0))
                     + " gave " + std::to_string(h) + "x" + std::to_string(w) + ", reference "
                     + std::to_string(c.array[4].asSize(0)) + "x" + std::to_string(c.array[5].asSize(0)));
            agree += same; ++total;
        }
        check("all " + std::to_string(total) + " sizes match the reference's", agree == total);
    }

    section("the vision tower");
    ai::VisionTower tower;
    check("loads from the checkpoint", tower.load(modelDir));
    if (!tower.loaded()) { note(tower.error); return; }
    check("reads the processor's limits and mean", tower.cfg.minPixels == 1024 &&
          std::fabs(tower.cfg.mean[0] - 0.48f) < 1e-6f && std::fabs(tower.cfg.stdev[2] - 0.28f) < 1e-6f);

    const auto& grids = m["grids"].array;
    std::vector<ai::VisionInput> inputs;
    std::vector<size_t> counts;
    bool pixelsMatch = true;
    for (size_t i = 0; i < grids.size(); ++i) {
        const std::vector<uint8_t> raw = readBin<uint8_t>(oracleDir / ("image" + std::to_string(i) + ".bin"));
        const std::vector<float> ref = readBin<float>(oracleDir / ("pixels" + std::to_string(i) + ".bin"));
        const size_t gh = grids[i].array[1].asSize(0), gw = grids[i].array[2].asSize(0);
        const size_t height = gh * tower.cfg.patch, width = gw * tower.cfg.patch;

        files::Image image;
        image.loadFromMemory(raw.data(), 3, width, height);
        ai::VisionInput in = tower.prepare(image);
        const bool shape = in.gridH == gh && in.gridW == gw && in.patches.size() == ref.size();
        const double err = shape ? relError(in.patches.data(), ref.data(), ref.size()) : 1.0;
        note("image " + std::to_string(i) + " " + std::to_string(width) + "x" + std::to_string(height)
             + ": pixel error " + num(err));
        pixelsMatch = pixelsMatch && shape && err < 1e-5;

        /* the tower is compared on the reference's own pixels, so a pixel
           difference cannot hide in it */
        in.patches = ref;
        counts.push_back(tower.tokenCount(in));
        inputs.push_back(std::move(in));
    }
    check("prepare() gives the processor's pixel_values, in its patch order", pixelsMatch);

    const std::vector<float> vision = readBin<float>(oracleDir / "vision.bin");
    std::vector<ai::VisionTower::Encoded> encoded;
    std::vector<float> all;
    for (const ai::VisionInput& in : inputs) {
        encoded.push_back(tower.encodeImage(in));
        all.insert(all.end(), encoded.back().rows.begin(), encoded.back().rows.end());
    }
    const bool sized = all.size() == vision.size() && !all.empty();
    const double towerErr = sized ? relError(all.data(), vision.data(), vision.size()) : 1.0;
    note("tower output error " + num(towerErr) + " over " + std::to_string(vision.size()) + " values");
    check("the tower's merged rows match the reference's", sized && towerErr < 1e-4);

    section("the language model with images");
    ai::LocalModel model;
    const bool modelLoaded = model.load(modelDir);
    check("the text model loads, the tower read past", modelLoaded);
    if (!modelLoaded) { note(model.error); return; }
    check("its M-RoPE map is t h w t h w t h", model.cfg.ropeAxis == std::vector<uint8_t>{0, 1, 2, 0, 1, 2, 0, 1});

    std::vector<size_t> prompt;
    for (const files::json::Value& v : m["prompt"].array) prompt.push_back(v.asSize(0));
    const size_t extra = m["extra"].asSize(0);

    /* the chat prompt has one pad per image; expansion restores the rest */
    {
        std::vector<size_t> collapsed;
        for (size_t t = 0; t < prompt.size(); ++t)
            if (prompt[t] != tower.cfg.imageToken || t == 0 || prompt[t - 1] != tower.cfg.imageToken)
                collapsed.push_back(prompt[t]);
        check("expandPads widens one pad per image to its token count",
              tower.expandPads(collapsed, counts) == prompt);
        check("expandPads refuses a pad count that does not match",
              tower.expandPads(collapsed, {counts[0]}).empty());
    }

    const std::vector<float> refPrompt = readBin<float>(oracleDir / "logits_prompt.bin");
    const std::vector<float> refDecode = readBin<float>(oracleDir / "logits_decode.bin");
    const std::vector<int32_t> refPos  = readBin<int32_t>(oracleDir / "positions.bin");
    const size_t V = model.cfg.vocab;

    ai::LocalCache cache;
    cache.resize(model.cfg, 64);
    std::vector<float> logits(V);
    check("runPrompt accepts the prompt", tower.runPrompt(model, prompt, cache, logits.data(), encoded));
    if (!tower.error.empty()) note(tower.error);
    const double promptErr = relError(logits.data(), refPrompt.data(), V);
    note("prompt logit error " + num(promptErr));
    check("the last prompt token's logits match", promptErr < 1e-4);

    model.forward(&extra, 1, cache.length, cache, logits.data());
    const double decodeErr = relError(logits.data(), refDecode.data(), V);
    note("decode logit error " + num(decodeErr) + ", rope shift " + std::to_string(cache.ropeShift));
    check("a decode step after the images matches", decodeErr < 1e-4);

    bool positions = refPos.size() == cache.length * 3;
    for (size_t i = 0; positions && i < refPos.size(); ++i) positions = cache.ropePositions[i] == refPos[i];
    check("every slot's rotary position is the reference's", positions);

    /* the same prompt in two pieces, split just past the first image: the
       shift the first leaves in the cache is what positions the second */
    {
        size_t split = 0;
        while (split < prompt.size() && prompt[split] != tower.cfg.visionEnd) ++split;
        split += 2;
        const std::vector<size_t> head(prompt.begin(), prompt.begin() + static_cast<long>(split));
        const std::vector<size_t> tail(prompt.begin() + static_cast<long>(split), prompt.end());

        ai::LocalCache two;
        two.resize(model.cfg, 64);
        const bool ran = tower.runPrompt(model, head, two, logits.data(), {encoded[0]})
                      && tower.runPrompt(model, tail, two, logits.data(), {encoded[1]});
        const double err = relError(logits.data(), refPrompt.data(), V);
        note("split at " + std::to_string(split) + ": logit error " + num(err));
        check("the prompt in two calls matches it in one", ran && err < 1e-4);
    }

    /* reusing the cache: reset must drop the shift */
    {
        cache.reset();
        const std::vector<size_t> text = {5, 17, 42, 7, 300, 12};
        model.forward(text.data(), text.size(), 0, cache, logits.data());
        const std::vector<float> refText = readBin<float>(oracleDir / "logits_text.bin");
        const double err = relError(logits.data(), refText.data(), V);
        note("text-only logit error " + num(err));
        check("after a reset, plain text matches the reference again", cache.ropeShift == 0 && err < 1e-4);
    }

    check("runPrompt refuses more pads than images",
          !tower.runPrompt(model, prompt, cache, logits.data(), {encoded[0]}));

    /* what the command line adds: the Qwen tokenizer must turn the
       placeholder into exactly its three control ids, never into text */
    {
        const std::vector<size_t> ph = model.tokenizer.encode(ai::VisionTower::placeholder(), false);
        const bool control = ph.size() == 3 && ph[0] == model.tokenizer.idFor("<|vision_start|>")
                          && ph[1] == model.tokenizer.idFor("<|image_pad|>")
                          && ph[2] == model.tokenizer.idFor("<|vision_end|>");
        check("the tokenizer reads the placeholder as three control tokens", control);
        if (ph.size() == 3) note("ids " + std::to_string(ph[0]) + " " + std::to_string(ph[1]) + " " + std::to_string(ph[2]));
    }
}

/* ========================================================================= //
    A real picture, through the path the command line takes
// ========================================================================= */

static void testRealImage(const fs::path& modelDir, const fs::path& imagePath) {
    section("a real image");
    ai::VisionTower tower;
    if (!fs::exists(imagePath) || !tower.load(modelDir)) {
        std::cout << "    skipped: no " << imagePath.string() << " or no fixture" << std::endl;
        return;
    }
    files::Image image;
    check("the image decodes", image.loadFromFile(imagePath.string(), 3));
    if (!image.getWidth()) return;

    tower.cfg.maxPixels = 65536;
    const auto [h, w] = ai::smartResize(image.getHeight(), image.getWidth(), tower.cfg.factor(),
                                        tower.cfg.minPixels, tower.cfg.maxPixels);
    const ai::VisionInput in = tower.prepare(image);
    note(std::to_string(image.getWidth()) + "x" + std::to_string(image.getHeight()) + " seen at "
         + std::to_string(in.gridW * tower.cfg.patch) + "x" + std::to_string(in.gridH * tower.cfg.patch)
         + ", " + std::to_string(tower.tokenCount(in)) + " tokens");
    check("it is resized to smart_resize's choice, under the pixel cap",
          in.gridH * tower.cfg.patch == h && in.gridW * tower.cfg.patch == w && h * w <= 65536);

    bool normalised = !in.patches.empty();
    for (float v : in.patches) normalised = normalised && std::isfinite(v) && v > -2.0f && v < 2.5f;
    check("its pixels are normalised into the processor's range", normalised);

    const std::vector<float> rows = tower.encode(in);
    bool finite = rows.size() == tower.tokenCount(in) * tower.cfg.outHidden;
    for (float v : rows) finite = finite && std::isfinite(v);
    check("the tower gives one finite row per token", finite);
}


int main(int argc, char** argv) {
    const fs::path modelDir  = argc > 1 ? argv[1] : "models/tiny-qwen35-vl";
    const fs::path oracleDir = argc > 2 ? argv[2] : "out/qwen35-vl-oracle";

    testAxisMap();
    testOracle(modelDir, oracleDir);
    testRealImage(modelDir, argc > 3 ? argv[3] : "test-images/dogs.jpg");

    std::cout << "\n" << (failures ? COLOR_RED : COLOR_GREEN)
              << (failures ? std::to_string(failures) + " FAILURE(S)" : "ALL PASS") << COLOR_RESET << std::endl;
    return failures ? 1 : 0;
}
