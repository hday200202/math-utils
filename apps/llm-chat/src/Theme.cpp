/* ============================================================================================== //
	Theme.cpp
	The roles ChatUI is built from, on top of UILO's default theme (Defaults.hpp), which already
	gives h1-h3, body, caption, label, card, primary and ghost.

	Harrison Day - 12/12/26
// ============================================================================================== */

#include "Theme.hpp"

namespace chat {

using namespace uilo;

/*
	The whole look. Roles a call site asks for by name:

	Surfaces   page (the chat side), sidebar, list (the scrolling model list)
	Models     folderRow + folderPath (a saved folder's heading), modelItem + itemName + itemDetail
	Boxes      bar (a row of buttons), primary / ghost (the buttons' size), remove (a small icon)
	Gaps       gap.xs .. gap.lg down a column, hgap.sm across a row

	returns: The theme, for UILO::setTheme.
*/
Theme buildTheme() {
	Theme theme = defaultTheme();

	// ---- Colours -----------------------------------------------------------
	Palette& p = theme.palette();
	p.set("bg",          Color::fromHex("#16181D"));
	p.set("panel",       Color::fromHex("#1F2128"));
	p.set("panelAlt",    Color::fromHex("#272A33"));
	p.set("hover",       Color::fromHex("#30343F"));
	p.set("outline",     Color::fromHex("#343842"));
	p.set("accent",      Color::fromHex("#8B6FE0"));
	p.set("accentHover", Color::fromHex("#9F87EA"));
	p.set("text",        Color::fromHex("#E6E8EC"));
	p.set("textDim",     Color::fromHex("#969CA8"));

	// ---- Shape -------------------------------------------------------------
	theme.edit<ButtonOptions>().setRounding(8.f);
	theme.edit<TextboxOptions>().setRounding(8.f);

	// ---- Gaps --------------------------------------------------------------
	theme.edit<Modifier>("gap.xs").setHeight(4_px);
	theme.edit<Modifier>("gap.sm").setHeight(8_px);
	theme.edit<Modifier>("gap.md").setHeight(16_px);
	theme.edit<Modifier>("gap.lg").setHeight(24_px);
	theme.edit<Modifier>("hgap.sm").setWidth(8_px);

	// ---- Surfaces ----------------------------------------------------------
	ColumnOptions& page = theme.edit<ColumnOptions>("page");
	page.setColorRole("bg");
	page.setInnerPadding(32.f);

	theme.edit<Modifier>("sidebar").setWidth(300_px);
	ColumnOptions& sidebar = theme.edit<ColumnOptions>("sidebar");
	sidebar.setColorRole("panel");
	sidebar.setInnerPadding(16.f);

	ColumnOptions& list = theme.edit<ColumnOptions>("list");
	list.setScrollable(true);
	list.setScrollSpeed(40.f);

	// ---- The model list ----------------------------------------------------
	theme.edit<Modifier>("folderRow").setHeight(28_px);
	TextOptions& folderPath = theme.edit<TextOptions>("folderPath");
	folderPath.setCharSize(12);
	folderPath.setColorRole("textDim");
	folderPath.setTextAlignY(Align::CenterY);

	Modifier& remove = theme.edit<Modifier>("remove");
	remove.setWidth(16_px);
	remove.setHeight(16_px);
	remove.setAlign(Align::CenterY);
	theme.edit<IconOptions>("remove").setColorRole("textDim");

	theme.edit<Modifier>("modelItem").setHeight(56_px);
	ColumnOptions& item = theme.edit<ColumnOptions>("modelItem");
	item.setColorRole("panelAlt");
	item.setRounding(8.f);
	item.setInnerPadding(10.f);
	item.setOutlineColorRole("panelAlt");
	item.setOutlineThickness(1.5f);

	theme.edit<Modifier>("itemName").setHeight(20_px);
	TextOptions& name = theme.edit<TextOptions>("itemName");
	name.setCharSize(15);
	name.setBold(true);
	name.setColorRole("text");

	theme.edit<Modifier>("itemDetail").setHeight(16_px);
	TextOptions& detail = theme.edit<TextOptions>("itemDetail");
	detail.setCharSize(12);
	detail.setColorRole("textDim");

	// ---- Buttons -----------------------------------------------------------
	theme.edit<Modifier>("bar").setHeight(36_px);
	theme.edit<Modifier>("primary").setHeight(36_px);
	theme.edit<Modifier>("ghost").setHeight(36_px);

	return theme;
}

} // namespace chat
