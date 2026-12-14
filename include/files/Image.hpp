#pragma once

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION

#include <vector>
#include <array>
#include <string>
#include <cstdint>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../../ext/stb/stb_image.h"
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

private:
    std::vector<uint8_t> m_pixels;
    size_t m_width      = 0;
    size_t m_height     = 0;
    size_t m_channels   = 4; // RGBA
};


};