#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

/*
    stb's allocator, redirected into a counter before Image.hpp pulls stb in.
    A missing stbi_image_free then shows up as a number rather than as a
    leak nobody notices until a long run.
*/
static long liveStbAllocations = 0;
static void* countedMalloc(size_t n) { ++liveStbAllocations; return std::malloc(n); }
static void* countedRealloc(void* p, size_t n) { if (!p) ++liveStbAllocations; return std::realloc(p, n); }
static void  countedFree(void* p) { if (p) --liveStbAllocations; std::free(p); }
#define STBI_MALLOC(n)     countedMalloc(n)
#define STBI_REALLOC(p, n) countedRealloc(p, n)
#define STBI_FREE(p)       countedFree(p)

#include "../include/files/Image.hpp"

/* ========================================================================= //
    Image test suite.

    Self-contained: it writes its own PNGs - RGB, RGBA and grayscale, every
    value distinct and predictable - into a temp folder, then loads them
    back through stb.

        ./build.sh image-testing && ./bin/release/image-testing
// ========================================================================= */

namespace fs = std::filesystem;

static constexpr const char* COLOR_GREEN = "\033[32m";
static constexpr const char* COLOR_RED   = "\033[31m";
static constexpr const char* COLOR_RESET = "\033[0m";

static int failures = 0;

static void check(const std::string& label, bool pass) {
    std::cout << (pass ? COLOR_GREEN : COLOR_RED) << "[" << (pass ? "PASS" : "FAIL") << "] "
              << COLOR_RESET << label << std::endl;
    if (!pass) ++failures;
}

static void section(const std::string& name) {
    std::cout << "\n=== " << name << " ===" << std::endl;
}

static void note(const std::string& text) {
    std::cout << "       " << text << std::endl;
}


/* ========================================================================= //
    A minimal PNG writer

    Uncompressed deflate ("stored" blocks), so no zlib is needed: the format
    only asks for a zlib header, the raw bytes in chunks of at most 65535,
    and an Adler-32 at the end. Each chunk carries a CRC-32.
// ========================================================================= */

/* the value every test image holds: distinct per pixel and per channel */
static uint8_t expected(size_t x, size_t y, size_t c) {
    return static_cast<uint8_t>(10 * y + 3 * x + c + 1);
}

static uint32_t crc32(const uint8_t* data, size_t n, uint32_t crc = 0) {
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) {
        crc ^= data[i];
        for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

static void putBE32(std::vector<uint8_t>& out, uint32_t v) {
    for (int shift = 24; shift >= 0; shift -= 8) out.push_back(static_cast<uint8_t>(v >> shift));
}

static void chunk(std::vector<uint8_t>& out, const char* kind, const std::vector<uint8_t>& data) {
    putBE32(out, static_cast<uint32_t>(data.size()));
    std::vector<uint8_t> typed(kind, kind + 4);
    typed.insert(typed.end(), data.begin(), data.end());
    out.insert(out.end(), typed.begin(), typed.end());
    putBE32(out, crc32(typed.data(), typed.size()));
}

static std::vector<uint8_t> encodePNG(size_t width, size_t height, size_t channels) {
    /* scanlines, each led by filter type 0 */
    std::vector<uint8_t> raw;
    for (size_t y = 0; y < height; ++y) {
        raw.push_back(0);
        for (size_t x = 0; x < width; ++x)
            for (size_t c = 0; c < channels; ++c) raw.push_back(expected(x, y, c));
    }

    std::vector<uint8_t> z = {0x78, 0x01};
    for (size_t at = 0; at < raw.size() || at == 0; ) {
        const size_t n = std::min<size_t>(65535, raw.size() - at);
        z.push_back(at + n == raw.size() ? 1 : 0);
        z.push_back(static_cast<uint8_t>(n));      z.push_back(static_cast<uint8_t>(n >> 8));
        z.push_back(static_cast<uint8_t>(~n));     z.push_back(static_cast<uint8_t>(~n >> 8));
        z.insert(z.end(), raw.begin() + at, raw.begin() + at + n);
        at += n;
        if (n == 0) break;
    }
    uint32_t a = 1, b = 0;
    for (uint8_t v : raw) { a = (a + v) % 65521; b = (b + a) % 65521; }
    putBE32(z, (b << 16) | a);

    const uint8_t colorType = channels == 1 ? 0 : channels == 3 ? 2 : 6;
    std::vector<uint8_t> header;
    putBE32(header, static_cast<uint32_t>(width));
    putBE32(header, static_cast<uint32_t>(height));
    header.insert(header.end(), {8, colorType, 0, 0, 0});

    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    chunk(png, "IHDR", header);
    chunk(png, "IDAT", z);
    chunk(png, "IEND", {});
    return png;
}

static void writeBytes(const fs::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}


/* ========================================================================= //
    Tests
// ========================================================================= */

static bool pixelsMatch(const files::Image& img, size_t channels) {
    for (size_t y = 0; y < img.getHeight(); ++y)
        for (size_t x = 0; x < img.getWidth(); ++x) {
            const std::array<uint8_t, 4> p = img.getPixel(x, y);
            for (size_t c = 0; c < 4; ++c) {
                const uint8_t want = c < channels ? expected(x, y, c) : 0;
                if (p[c] != want) {
                    note("(" + std::to_string(x) + "," + std::to_string(y) + ") channel "
                         + std::to_string(c) + ": got " + std::to_string(p[c])
                         + ", want " + std::to_string(want));
                    return false;
                }
            }
        }
    return true;
}

static void testLoadFromFile(const fs::path& dir) {
    struct Case { const char* name; size_t width, height, channels; };
    const Case cases[] = {
        {"rgb.png",  5, 3, 3},
        {"rgba.png", 4, 2, 4},
        {"gray.png", 3, 3, 1},
    };

    for (const Case& t : cases) {
        section(std::string("loadFromFile: ") + t.name);
        writeBytes(dir / t.name, encodePNG(t.width, t.height, t.channels));

        files::Image img;
        check("loads with its own channels (0)", img.loadFromFile((dir / t.name).string(), 0));
        check("width and height", img.getWidth() == t.width && img.getHeight() == t.height);
        check("channel count is the file's", img.getChannels() == t.channels);
        check("every pixel, unused channels zero", pixelsMatch(img, t.channels));
        check("out of bounds gives zeros",
              img.getPixel(t.width, 0) == std::array<uint8_t, 4>{}
              && img.getPixel(0, t.height) == std::array<uint8_t, 4>{});
    }
}

static void testFailures(const fs::path& dir) {
    section("loadFromFile: failures");

    const std::vector<uint8_t> corrupt = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n', 'n', 'o', 'p', 'e'};
    writeBytes(dir / "corrupt.png", corrupt);

    files::Image img;
    check("a missing file fails", !img.loadFromFile((dir / "missing.png").string(), 0));
    check("a corrupt file fails", !img.loadFromFile((dir / "corrupt.png").string(), 0));
    check("a failed load leaves it empty", img.getWidth() == 0 && img.getHeight() == 0);
}

/*
    What stb produces converting a pixel from `from` channels to `to`:
    gray spreads to every colour channel, a missing alpha is 255, alpha is
    dropped when not asked for, and colour to gray is stb's integer
    luminance, (77r + 150g + 29b) >> 8
*/
static std::array<uint8_t, 4> converted(size_t x, size_t y, size_t from, size_t to) {
    uint8_t r = expected(x, y, 0), g = r, b = r, a = 255;
    if (from >= 3) { g = expected(x, y, 1); b = expected(x, y, 2); }
    if (from == 2 || from == 4) a = expected(x, y, from - 1);
    if (from == 2) g = b = r;

    std::array<uint8_t, 4> out{};
    const uint8_t gray = from >= 3 ? static_cast<uint8_t>((r * 77 + g * 150 + b * 29) >> 8) : r;
    switch (to) {
        case 1: out = {gray, 0, 0, 0};    break;
        case 2: out = {gray, a, 0, 0};    break;
        case 3: out = {r, g, b, 0};       break;
        default: out = {r, g, b, a};      break;
    }
    return out;
}

static void testConversion(const fs::path& dir) {
    struct Case { const char* name; size_t from, to; };
    const Case cases[] = {
        {"gray.png", 1, 3},     // grayscale to RGB, the vision-model case
        {"rgba.png", 4, 3},     // alpha dropped
        {"rgb.png",  3, 4},     // alpha added, opaque
        {"gray.png", 1, 4},
        {"rgb.png",  3, 1},     // to luminance
    };

    for (const Case& t : cases) {
        section("loadFromFile: " + std::string(t.name) + " as " + std::to_string(t.to) + " channels");

        files::Image img;
        check("loads", img.loadFromFile((dir / t.name).string(), static_cast<int>(t.to)));
        check("channel count is the one asked for", img.getChannels() == t.to);

        bool same = img.getWidth() > 0;
        for (size_t y = 0; same && y < img.getHeight(); ++y)
            for (size_t x = 0; same && x < img.getWidth(); ++x) {
                const std::array<uint8_t, 4> want = converted(x, y, t.from, t.to);
                const std::array<uint8_t, 4> got  = img.getPixel(x, y);
                if (got != want) {
                    note("(" + std::to_string(x) + "," + std::to_string(y) + "): got "
                         + std::to_string(got[0]) + "," + std::to_string(got[1]) + ","
                         + std::to_string(got[2]) + "," + std::to_string(got[3]) + " want "
                         + std::to_string(want[0]) + "," + std::to_string(want[1]) + ","
                         + std::to_string(want[2]) + "," + std::to_string(want[3]));
                    same = false;
                }
            }
        check("every pixel converted as stb does it", same);
    }
}

static void testLoadFromMemory() {
    section("loadFromMemory");

    const uint8_t pixels[2 * 2 * 3] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

    files::Image img;
    check("null data fails", !img.loadFromMemory(nullptr, 3, 2, 2));
    check("a zero dimension fails", !img.loadFromMemory(pixels, 3, 0, 2));
    check("zero channels fails", !img.loadFromMemory(pixels, 0, 2, 2));
    check("packed RGB loads", img.loadFromMemory(pixels, 3, 2, 2));
    check("width and height", img.getWidth() == 2 && img.getHeight() == 2);

    const std::array<uint8_t, 4> last = img.getPixel(1, 1);
    check("pixel (1,1) is 10,11,12 with the fourth channel zero",
          last == std::array<uint8_t, 4>{10, 11, 12, 0});
}

/*
    Cropping. The function is resize(width, height, x, y) today; it cuts
    out a rectangle rather than resampling, so CROP is the one place to
    rename it if it becomes crop().

    The source is the same predictable pattern the PNGs use, so pixel
    (i, j) of a crop taken at (x, y) must be expected(x + i, y + j, c).
*/
#define CROP resize

static files::Image patternImage(size_t width, size_t height, size_t channels) {
    std::vector<uint8_t> pixels;
    for (size_t y = 0; y < height; ++y)
        for (size_t x = 0; x < width; ++x)
            for (size_t c = 0; c < channels; ++c) pixels.push_back(expected(x, y, c));
    files::Image img;
    img.loadFromMemory(pixels.data(), channels, width, height);
    return img;
}

static bool cropMatches(const files::Image& crop, size_t x0, size_t y0, size_t channels) {
    for (size_t j = 0; j < crop.getHeight(); ++j)
        for (size_t i = 0; i < crop.getWidth(); ++i) {
            const std::array<uint8_t, 4> got = crop.getPixel(i, j);
            for (size_t c = 0; c < 4; ++c) {
                const uint8_t want = c < channels ? expected(x0 + i, y0 + j, c) : 0;
                if (got[c] != want) {
                    note("crop (" + std::to_string(i) + "," + std::to_string(j) + ") channel "
                         + std::to_string(c) + ": got " + std::to_string(got[c])
                         + ", want " + std::to_string(want) + " - source pixel ("
                         + std::to_string(x0 + i) + "," + std::to_string(y0 + j) + ")");
                    return false;
                }
            }
        }
    return true;
}

static void testCrop() {
    constexpr size_t W = 6, H = 5;

    struct Case { const char* what; size_t width, height, x, y; };
    const Case fits[] = {
        {"an inner rectangle",                   2, 3, 1, 1},
        {"touching the right and bottom edges",  2, 2, W - 2, H - 2},
        {"the whole image",                      W, H, 0, 0},
        {"a single pixel",                       1, 1, 3, 2},
        {"one full row",                         W, 1, 0, 4},
        {"one full column",                      1, H, 5, 0},
    };

    for (size_t channels : {size_t(3), size_t(4)}) {
        const files::Image source = patternImage(W, H, channels);

        for (const Case& t : fits) {
            section("crop " + std::to_string(channels) + "-channel " + std::to_string(W) + "x"
                    + std::to_string(H) + ": " + t.what + " (" + std::to_string(t.width) + "x"
                    + std::to_string(t.height) + " at " + std::to_string(t.x) + ","
                    + std::to_string(t.y) + ")");

            const files::Image crop = source.CROP(t.width, t.height, t.x, t.y);
            check("width and height are the crop's",
                  crop.getWidth() == t.width && crop.getHeight() == t.height);
            check("channel count carried over", crop.getChannels() == channels);
            check("every pixel comes from the right place in the source",
                  crop.getWidth() > 0 && cropMatches(crop, t.x, t.y, channels));
        }

        section("crop " + std::to_string(channels) + "-channel: refused");
        check("past the right edge gives an empty image", source.CROP(2, 2, W - 1, 0).getWidth() == 0);
        check("past the bottom edge gives an empty image", source.CROP(2, 2, 0, H - 1).getWidth() == 0);
        check("starting outside gives an empty image", source.CROP(1, 1, W, H).getWidth() == 0);
        check("zero width gives an empty image", source.CROP(0, 2, 1, 1).getWidth() == 0);
        check("zero height gives an empty image", source.CROP(2, 0, 1, 1).getWidth() == 0);
        check("the source is left as it was",
              source.getWidth() == W && source.getHeight() == H && cropMatches(source, 0, 0, channels));
    }
}

static void testNoLeak(const fs::path& dir) {
    section("stb's buffer is freed");

    const long before = liveStbAllocations;
    for (int i = 0; i < 100; ++i) {
        files::Image img;
        img.loadFromFile((dir / "rgb.png").string(), 3);
    }
    note("stb allocations outstanding after 100 loads: " + std::to_string(liveStbAllocations - before));
    check("loadFromFile frees what stb_load allocated", liveStbAllocations == before);
}


int main() {
    const fs::path dir = fs::temp_directory_path() / "util-libraries-image-testing";
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        std::cout << "could not create " << dir.string() << ": " << ec.message() << std::endl;
        return 1;
    }

    testLoadFromFile(dir);
    testConversion(dir);
    testFailures(dir);
    testLoadFromMemory();
    testCrop();
    testNoLeak(dir);

    fs::remove_all(dir, ec);

    std::cout << "\n" << (failures ? COLOR_RED : COLOR_GREEN)
              << (failures ? std::to_string(failures) + " FAILED" : "ALL PASS")
              << COLOR_RESET << std::endl;
    return failures ? 1 : 0;
}
