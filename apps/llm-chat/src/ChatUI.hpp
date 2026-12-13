/* ============================================================================================== //
	ChatUI.hpp
	The chat app's window: the saved model folders and their models down the left, the renderer
	choice under them, and the chat on the right.

	Harrison Day - 12/12/26
// ============================================================================================== */

#pragma once

#include "Settings.hpp"

#include <UILO.hpp>

#include <chrono>
#include <string>
#include <utility>
#include <vector>

namespace chat {

using namespace uilo;

class ChatUI {
public:
	bool init(uint32_t width, uint32_t height, const std::string& title, Settings& settings, RendererChoice running);
	void update();
	void render();

	bool isRunning() const { return m_uilo.isRunning(); }

private:
	using Clock = std::chrono::steady_clock;

	void buildBaseUI();
	Container* buildSidebar();
	Container* buildMainPanel();
	Container* buildFolderRow(const fs::path& location);
	Container* buildModelItem(const ModelEntry& model);

	void refreshModels();
	void refreshSelection();
	void refreshRendererButtons();

	void select(const fs::path& model);
	void addLocation();
	void removeLocation(const fs::path& location);
	void chooseRenderer(RendererChoice choice);

	static constexpr float SOFTWARE_MAX_FPS = 60.f;     // the software renderer has no vsync to wait on
	static constexpr int   IDLE_FRAME_MS    = 8;        // nap length when a frame is skipped

	Renderer       m_renderer;
	UILO           m_uilo;
	Settings*      m_settings = nullptr;
	RendererChoice m_running  = RendererChoice::HARDWARE;  // what this run opened with
	Clock::time_point m_lastDraw{};

	std::vector<ModelEntry> m_models;
	fs::path                m_selected;

	// Built once, refreshed in place
	Column* m_modelList      = nullptr;
	Button* m_hardware       = nullptr;
	Button* m_software       = nullptr;
	Text*   m_rendererNote   = nullptr;
	Text*   m_title          = nullptr;
	Text*   m_detail         = nullptr;
	std::vector<std::pair<fs::path, Column*>> m_items;  // each model's card in the list, to show the selection
};

} // namespace chat
