/* ============================================================================================== //
	ChatUI.cpp
	The window's layout and what its sidebar does. Every look comes from a role in Theme.cpp.

	Harrison Day - 12/12/26
// ============================================================================================== */

#include "ChatUI.hpp"
#include "Theme.hpp"

#include <utils/FileDialog.hpp>

#include <thread>

namespace chat {

/*
	Opens the window and builds the UI on it.

	width, height: The window's starting size, in UI pixels.
	title:         The window's title.
	settings:      The saved settings; changed and saved as the user adds folders or picks a
	               renderer. Kept for the window's lifetime.
	running:       The renderer this run asked for, which may differ from the saved one when it
	               was given on the command line.
	returns:       Whether the window is open.
*/
bool ChatUI::init(uint32_t width, uint32_t height, const std::string& title, Settings& settings, RendererChoice running) {
	m_settings = &settings;
	m_running = running;

	if (!m_renderer.init(width, height, title)) return false;
	if (m_renderer.isSoftware()) m_renderer.setFramerateLimit(SOFTWARE_MAX_FPS);

	m_uilo.setRenderer(m_renderer);
	m_uilo.setScale(OS::scale());
	m_uilo.setTheme(buildTheme());

	buildBaseUI();
	refreshModels();
	refreshRendererButtons();

	m_uilo.setOnLiveResize([this] { m_uilo.update(); render(); });
	return m_uilo.isRunning();
}


void ChatUI::update() {
	if (!m_uilo.isRunning()) return;
	m_uilo.pollEvents();
	m_uilo.update();
}


/*
	Draws a frame when something on it changed, or at least once a second; otherwise naps. A still
	window then costs next to nothing, even on the software renderer.
*/
void ChatUI::render() {
	if (!m_uilo.isRunning()) return;
	if (!m_uilo.needsRedraw() && Clock::now() - m_lastDraw < std::chrono::seconds(1)) {
		std::this_thread::sleep_for(std::chrono::milliseconds(IDLE_FRAME_MS));
		return;
	}
	m_lastDraw = Clock::now();

	m_renderer.beginFrame();
	m_renderer.clear(m_uilo.getPalette().get("bg"));
	m_uilo.render();
	m_renderer.endFrame();
}


void ChatUI::buildBaseUI() {
	m_uilo.addPage(page(
		row(Modifier(), RowOptions(), contains{
			buildSidebar(),
			buildMainPanel()
		}),
		"main"
	));
	m_uilo.setPage("main");
}


/*
	The left side: the saved folders and their models, the button that adds a folder, and the
	renderer choice at the bottom.
*/
Container* ChatUI::buildSidebar() {
	return column(Modifier("sidebar"), ColumnOptions("sidebar"), contains{
		h3("Models"),
		caption("Add a folder of models, or one model's folder"),
		spacer(Modifier("gap.sm")),

		m_modelList = column(Modifier(), ColumnOptions("list"), contains{}),

		spacer(Modifier("gap.sm")),
		primaryButton("Add folder", [this] { addLocation(); }),

		spacer(Modifier("gap.lg")),
		caption("Renderer"),
		row(Modifier("bar"), RowOptions(), contains{
			m_hardware = ghostButton("Hardware", [this] { chooseRenderer(RendererChoice::HARDWARE); }),
			spacer(Modifier("hgap.sm")),
			m_software = ghostButton("Software", [this] { chooseRenderer(RendererChoice::SOFTWARE); }),
		}),
		m_rendererNote = caption(""),
	});
}


/*
	The right side. For now, which model is picked; the chat itself goes here next.
*/
Container* ChatUI::buildMainPanel() {
	return column(Modifier(), ColumnOptions("page"), contains{
		m_title = h2("No model selected"),
		m_detail = caption("Pick one on the left"),
		spacer(Modifier()),
	});
}


/*
	A saved folder's heading in the list: its path, and an x that takes it off the list. Removing a
	folder never touches the files in it.
*/
Container* ChatUI::buildFolderRow(const fs::path& location) {
	return row(Modifier("folderRow"), RowOptions(), contains{
		text(Modifier(), TextOptions("folderPath").setContent(toUtf8(location))),
		icon(
			Modifier("remove")
				.setCursor(CursorType::Hand)
				.setOnLeftClick([this, location](Element*) { removeLocation(location); })
				.setOnHoverEnter([](Icon* i) { i->getOptions().setColorRole("text"); })
				.setOnHoverExit([](Icon* i) { i->getOptions().setColorRole("textDim"); }),
			IconOptions("remove").setIcon("x")
		),
	});
}


/*
	One model in the list: its name, and its size on disk. Clicking it selects it.
*/
Container* ChatUI::buildModelItem(const ModelEntry& model) {
	const fs::path path = model.path;
	Column* item = column(
		Modifier("modelItem")
			.setCursor(CursorType::Hand)
			.setOnLeftClick([this, path](Element*) { select(path); })
			.setOnHoverEnter([](Column* c) { c->getOptions().setColorRole("hover"); })
			.setOnHoverExit([](Column* c) { c->getOptions().setColorRole("panelAlt"); }),
		ColumnOptions("modelItem"),
		contains{
			text(Modifier("itemName"), TextOptions("itemName").setContent(model.name)),
			text(Modifier("itemDetail"), TextOptions("itemDetail").setContent(formatBytes(model.bytes) + " of weights")),
		}
	);
	m_items.emplace_back(path, item);
	return item;
}


/*
	Rescans the saved folders and rebuilds the list: each folder's heading, then its models, or a
	note when it has none.
*/
void ChatUI::refreshModels() {
	for (Element* child : m_modelList->getChildren()) child->erase();
	m_items.clear();
	m_models = findModels(m_settings->locations);

	if (m_settings->locations.empty())
		m_modelList->addElement(caption("No folders yet"));

	for (const fs::path& location : m_settings->locations) {
		m_modelList->addElement(buildFolderRow(location));
		bool any = false;
		for (const ModelEntry& model : m_models) {
			if (model.location != location) continue;
			m_modelList->addElement(buildModelItem(model));
			m_modelList->addElement(spacer(Modifier("gap.xs")));
			any = true;
		}
		if (!any) m_modelList->addElement(caption("No models found here"));
		m_modelList->addElement(spacer(Modifier("gap.sm")));
	}
	refreshSelection();
}


// Outlines the selected model's card in the accent colour
void ChatUI::refreshSelection() {
	for (auto& [path, item] : m_items)
		item->getOptions().setOutlineColorRole(path == m_selected ? "accent" : "panelAlt");
}


/*
	The two renderer buttons: the saved choice filled in, the other outlined. The note says when the
	saved choice differs from what this run is using, since it only takes effect on the next start.
*/
void ChatUI::refreshRendererButtons() {
	const auto style = [](Button* b, bool chosen) {
		b->getOptions()
			.setColorRole(chosen ? "accent" : "")
			.setOutlineThickness(chosen ? 0.f : 1.f);
		if (Text* label = b->getOptions().getLabel()) label->getOptions().setColorRole(chosen ? "onAccent" : "text");
	};
	style(m_hardware, m_settings->renderer == RendererChoice::HARDWARE);
	style(m_software, m_settings->renderer == RendererChoice::SOFTWARE);

	const std::string now = m_renderer.isSoftware() ? "software" : "the GPU (Vulkan)";
	m_rendererNote->setString(m_settings->renderer == m_running
		? "Drawing with " + now
		: "Drawing with " + now + "; restart to switch");
}


void ChatUI::select(const fs::path& model) {
	m_selected = model;
	for (const ModelEntry& entry : m_models) {
		if (entry.path != model) continue;
		m_title->setString(entry.name);
		m_detail->setString(toUtf8(entry.path));
	}
	refreshSelection();
}


/*
	Asks for a folder with the system's folder picker and saves it. On Linux the picker needs a
	desktop portal, zenity or kdialog; without one the button does nothing.
*/
void ChatUI::addLocation() {
	if (!fileDialogsAvailable()) return;
	FileDialogOptions options;
	options.title = "Choose a folder of models";
	const auto folder = selectFolderDialog(options);
	if (!folder || !m_settings->addLocation(*folder)) return;
	m_settings->save();
	refreshModels();
}


void ChatUI::removeLocation(const fs::path& location) {
	m_settings->removeLocation(location);
	m_settings->save();
	refreshModels();
}


void ChatUI::chooseRenderer(RendererChoice choice) {
	m_settings->renderer = choice;
	m_settings->save();
	refreshRendererButtons();
}

} // namespace chat
