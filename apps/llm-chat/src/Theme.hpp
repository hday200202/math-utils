/* ============================================================================================== //
	Theme.hpp
	The chat app's stylesheet: every colour, size, radius and gap the UI uses, as named roles. The
	UI code (ChatUI) only names roles, so this is the one place to change how the app looks.

	Harrison Day - 12/12/26
// ============================================================================================== */

#pragma once

#include <UILO.hpp>

namespace chat {

uilo::Theme buildTheme();

} // namespace chat
