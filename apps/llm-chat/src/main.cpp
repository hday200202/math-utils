/* ============================================================================================== //
	main.cpp
	llm-chat: chat with a local model through util-libraries' inference engine, in a UILO window.

		llm-chat               opens with the saved renderer
		llm-chat --software    this run only: draw on the CPU
		llm-chat --hardware    this run only: draw on the GPU (Vulkan), falling back to software

	Harrison Day - 12/12/26
// ============================================================================================== */

#include "ChatUI.hpp"
#include "Settings.hpp"

#include <cstdlib>
#include <string>

/*
	UILO picks its renderer from UILO_RENDERER when the window opens, so the choice has to be in
	the environment before then. "auto" tries Vulkan and falls back to software.
*/
static void useRenderer(chat::RendererChoice choice) {
	const char* value = choice == chat::RendererChoice::SOFTWARE ? "software" : "auto";
#if defined(_WIN32)
	_putenv_s("UILO_RENDERER", value);
#else
	setenv("UILO_RENDERER", value, 1);
#endif
}


int main(int argc, char** argv) {
	chat::Settings settings = chat::Settings::load();

	chat::RendererChoice renderer = settings.renderer;
	for (int i = 1; i < argc; ++i) {
		const std::string arg = argv[i];
		if (arg == "--software") renderer = chat::RendererChoice::SOFTWARE;
		if (arg == "--hardware") renderer = chat::RendererChoice::HARDWARE;
	}
	useRenderer(renderer);

	chat::ChatUI ui;
	if (!ui.init(1100, 720, "LLM Chat", settings, renderer)) return 1;

	while (ui.isRunning()) {
		ui.update();
		ui.render();
	}
	return 0;
}
