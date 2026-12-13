/* ============================================================================================== //
	Settings.hpp
	What the chat app remembers between runs - the folders it was pointed at and the renderer to
	open with - and the models found in those folders.

	Harrison Day - 12/12/26
// ============================================================================================== */

#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace chat {

namespace fs = std::filesystem;


// HARDWARE is Vulkan where there is one, falling back to software; SOFTWARE never tries the GPU
enum class RendererChoice { HARDWARE, SOFTWARE };


/*
	Saved as plain "key=value" lines in the user's config folder: %APPDATA%\llm-chat on Windows,
	~/Library/Application Support/llm-chat on macOS, $XDG_CONFIG_HOME/llm-chat (~/.config) on Linux.
*/
struct Settings {
	RendererChoice        renderer = RendererChoice::HARDWARE;
	std::vector<fs::path> locations;                     // folders the user added, in the order added

	static fs::path file();
	static Settings load();
	bool save() const;

	bool addLocation(const fs::path& folder);
	void removeLocation(const fs::path& folder);
};


// One model folder: a config.json beside its safetensors
struct ModelEntry {
	std::string name;                                    // the folder's name
	fs::path    path;
	fs::path    location;                                // the saved folder it was found through
	uint64_t    bytes = 0;                               // weights on disk
};

bool isModelFolder(const fs::path& folder);
std::vector<ModelEntry> findModels(const std::vector<fs::path>& locations);
std::string formatBytes(uint64_t bytes);
std::string toUtf8(const fs::path& path);

} // namespace chat
