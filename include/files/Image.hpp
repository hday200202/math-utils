#pragma once

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include <vector>
#include <array>
#include <string>
#include <cstdint>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../../ext/stb/stb_image.h"
#pragma GCC diagnostic pop

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../../ext/stb/stb_image_write.h"
#pragma GCC diagnostic pop

namespace files {


class Image {
public:
    size_t getWidth() const { return m_width; }
    size_t getHeight() const { return m_height; }
    size_t getChannels() const { return m_channels; }

    std::array<uint8_t, 4> getPixel(size_t x, size_t y) const {
        if (x >= m_width || y >= m_height) return {};

        std::array<uint8_t, 4> pixels{};
        for (size_t i = 0; i < m_channels; ++i)
            pixels[i] = m_pixels[(y * m_width + x) * m_channels + i];

        return pixels;
    }

    const uint8_t* data() const { return m_pixels.data(); }

    Image resize(size_t width, size_t height, size_t x, size_t y) const {
        if (x + width > m_width || y + height > m_height) return Image();
        if (width == 0 || height == 0) return Image();

        Image image;
        image.m_pixels.resize(width * height * m_channels);
        image.m_channels = m_channels;
        image.m_width = width;
        image.m_height = height;

        const size_t rowBytes = width * m_channels;
        for (size_t row = 0; row < height; ++row) {
            const uint8_t*  src = m_pixels.data() + ((y + row) * m_width + x) * m_channels;
            uint8_t*        dst = image.m_pixels.data() + row * rowBytes;
            memcpy(dst, src, rowBytes);
        }

        return image;
    }

    Image scale(size_t width, size_t height) const {
        if (width == 0 || height == 0 || m_pixels.empty()) return Image();

        // For each output pixel on one axis: the first source pixel it reads, and the weights.
        struct Taps { size_t first; std::vector<float> w; };
        auto makeTaps = [](size_t src, size_t dst) {
            const float scale   = float(src) / float(dst);
            const float support = std::max(scale, 1.0f);
            std::vector<Taps> taps(dst);
            for (size_t i = 0; i < dst; ++i) {
                const float centre = (i + 0.5f) * scale;
                const long  lo = std::max(0L, long(std::floor(centre - support)));
                const long  hi = std::min(long(src), long(std::ceil(centre + support)));
                float total = 0;
                taps[i].first = size_t(lo);
                for (long j = lo; j < hi; ++j) {
                    const float w = std::max(0.0f, 1.0f - std::fabs((j + 0.5f - centre) / support));
                    taps[i].w.push_back(w);
                    total += w;
                }
                for (float& w : taps[i].w) w /= total;
            }
            return taps;
        };

        const auto   tx = makeTaps(m_width, width);
        const auto   ty = makeTaps(m_height, height);
        const size_t C  = m_channels;

        // Pass 1: scale the rows to the new width (height unchanged), into floats.
        std::vector<float> tmp(width * m_height * C);
        for (size_t y = 0; y < m_height; ++y)
            for (size_t x = 0; x < width; ++x)
                for (size_t c = 0; c < C; ++c) {
                    float sum = 0;
                    for (size_t k = 0; k < tx[x].w.size(); ++k)
                        sum += tx[x].w[k] * m_pixels[(y * m_width + tx[x].first + k) * C + c];
                    tmp[(y * width + x) * C + c] = sum;
                }

        // Pass 2: scale the columns to the new height, round back to bytes.
        Image image;
        image.m_width = width;
        image.m_height = height;
        image.m_channels = C;
        image.m_pixels.resize(width * height * C);
        for (size_t y = 0; y < height; ++y)
            for (size_t x = 0; x < width; ++x)
                for (size_t c = 0; c < C; ++c) {
                    float sum = 0;
                    for (size_t k = 0; k < ty[y].w.size(); ++k)
                        sum += ty[y].w[k] * tmp[((ty[y].first + k) * width + x) * C + c];
                    image.m_pixels[(y * width + x) * C + c] = uint8_t(std::clamp(sum + 0.5f, 0.0f, 255.0f));
                }
        return image;
    }

    bool loadFromFile(const std::string& filePath, int channels) {
        int w, h, c;
        uint8_t* imageData = stbi_load(filePath.c_str(), &w, &h, &c, channels);

        const bool ok = loadFromMemory(imageData, channels ? channels : c, w, h);
        stbi_image_free(imageData);
        return ok;
    }

    bool loadFromMemory(
        const void* data, 
        size_t channels, 
        size_t width, 
        size_t height
    ) {
        if (!data) return false;
        if (width == 0 || height == 0 || channels == 0) return false;

        m_width     = width;
        m_height    = height;
        m_channels  = channels;

        m_pixels.resize(width * height * channels);
        memcpy(m_pixels.data(), data, width * height * channels);
        return true;
    }

    bool save(const std::string& filePath) {
        std::string path = filePath;
        if (path.substr(path.size() - 5, 4) != ".bmp") path += ".bmp";
        int res = stbi_write_bmp(path.c_str(), m_width, m_height, m_channels, data());
        return res >= 0;
    }

private:
    std::vector<uint8_t> m_pixels;
    size_t m_width      = 0;
    size_t m_height     = 0;
    size_t m_channels   = 4; // RGBA
};


};