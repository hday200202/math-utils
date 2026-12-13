/* ============================================================================================== //
	Settings.cpp
	Loading and saving the settings file, and finding models in the saved folders.

	Harrison Day - 12/12/26
// ============================================================================================== */

#include "Settings.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>

namespace chat {

/*
	A path as UTF-8, whatever the platform's native encoding is.

	path:    Any path.
	returns: Its UTF-8 spelling.
*/
std::string toUtf8(const fs::path& path) {
	const std::u8string s = path.u8string();
	return std::string(s.begin(), s.end());
}


static fs::path fromUtf8(const std::string& s) {
	return fs::path(std::u8string(s.begin(), s.end()));
}


/*
	Where the settings live; see Settings. Falls back to the working folder when the platform's
	config folder can't be found.

	returns: The settings file's path. Its folder may not exist yet.
*/
fs::path Settings::file() {
	fs::path base;
#if defined(_WIN32)
	if (const char* appData = std::getenv("APPDATA")) base = appData;   // the ANSI code page, as fs::path reads a narrow string
#elif defined(__APPLE__)
	if (const char* home = std::getenv("HOME")) base = fs::path(home) / "Library" / "Application Support";
#else
	if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && *xdg) base = xdg;
	else if (const char* home = std::getenv("HOME")) base = fs::path(home) / ".config";
#endif
	if (base.empty()) base = fs::current_path();
	return base / "llm-chat" / "settings.txt";
}


/*
	Reads the settings file. A missing or unreadable file gives the defaults, and lines it doesn't
	understand are skipped, so an older or newer file still loads.

	returns: The saved settings.
*/
Settings Settings::load() {
	Settings settings;
	std::ifstream in(file(), std::ios::binary);
	std::string line;
	while (std::getline(in, line)) {
		if (!line.empty() && line.back() == '\r') line.pop_back();
		const size_t eq = line.find('=');
		if (eq == std::string::npos) continue;
		const std::string key = line.substr(0, eq), value = line.substr(eq + 1);

		if (key == "renderer") settings.renderer = value == "software" ? RendererChoice::SOFTWARE : RendererChoice::HARDWARE;
		else if (key == "location" && !value.empty()) settings.locations.push_back(fromUtf8(value));
	}
	return settings;
}


/*
	Writes the settings file, creating its folder. Written to a temporary file first and renamed
	over the old one, so a crash mid-write can't leave half a file.

	returns: Whether it was written.
*/
bool Settings::save() const {
	const fs::path target = file();
	std::error_code ec;
	fs::create_directories(target.parent_path(), ec);

	fs::path temporary = target;
	temporary += ".tmp";
	{
		std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
		if (!out) return false;
		out << "renderer=" << (renderer == RendererChoice::SOFTWARE ? "software" : "hardware") << '\n';
		for (const fs::path& location : locations) out << "location=" << toUtf8(location) << '\n';
		if (!out) return false;
	}
	fs::rename(temporary, target, ec);
	return !ec;
}


/*
	Adds a folder to search for models, unless it's already there.

	folder:  A folder of models, or one model's own folder.
	returns: Whether it was added.
*/
bool Settings::addLocation(const fs::path& folder) {
	const fs::path normal = folder.lexically_normal();
	if (std::find(locations.begin(), locations.end(), normal) != locations.end()) return false;
	locations.push_back(normal);
	return true;
}


void Settings::removeLocation(const fs::path& folder) {
	std::erase(locations, folder);
}


/*
	Whether a folder holds a model the engine can load: a config.json, and its weights either as
	one model.safetensors, as shards listed in an index, or as any .safetensors files.

	folder:  The folder to look in.
	returns: Whether it looks like a model.
*/
bool isModelFolder(const fs::path& folder) {
	std::error_code ec;
	if (!fs::is_regular_file(folder / "config.json", ec)) return false;
	if (fs::is_regular_file(folder / "model.safetensors", ec) || fs::is_regular_file(folder / "model.safetensors.index.json", ec))
		return true;
	for (const auto& entry : fs::directory_iterator(folder, ec))
		if (entry.path().extension() == ".safetensors") return true;
	return false;
}


static uint64_t weightBytes(const fs::path& folder) {
	uint64_t total = 0;
	std::error_code ec;
	for (const auto& entry : fs::directory_iterator(folder, ec))
		if (entry.path().extension() == ".safetensors") total += entry.file_size(ec);
	return total;
}


/*
	Every model in the saved folders. A saved folder that is itself a model counts as one;
	otherwise its immediate subfolders are checked. Missing folders are skipped, not removed, so a
	drive that's unplugged today keeps its models listed once it's back.

	locations: The saved folders.
	returns:   The models, by folder, sorted by name within each.
*/
std::vector<ModelEntry> findModels(const std::vector<fs::path>& locations) {
	std::vector<ModelEntry> models;
	for (const fs::path& location : locations) {
		std::error_code ec;
		if (!fs::is_directory(location, ec)) continue;

		const auto add = [&](const fs::path& folder) {
			models.push_back({toUtf8(folder.filename()), folder, location, weightBytes(folder)});
		};

		if (isModelFolder(location)) { add(location); continue; }

		const size_t first = models.size();
		for (const auto& entry : fs::directory_iterator(location, ec))
			if (entry.is_directory(ec) && isModelFolder(entry.path())) add(entry.path());
		std::sort(models.begin() + first, models.end(), [](const ModelEntry& a, const ModelEntry& b) { return a.name < b.name; });
	}
	return models;
}


/*
	A byte count the way a person reads it: "812 MB", "105.8 GB".

	bytes:   The count.
	returns: It, rounded, with a unit.
*/
std::string formatBytes(uint64_t bytes) {
	char out[32];
	if (bytes >= (uint64_t(1) << 30)) std::snprintf(out, sizeof(out), "%.1f GB", double(bytes) / double(uint64_t(1) << 30));
	else std::snprintf(out, sizeof(out), "%.0f MB", double(bytes) / double(1 << 20));
	return out;
}

} // namespace chat
