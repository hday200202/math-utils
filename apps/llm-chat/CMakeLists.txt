cmake_minimum_required(VERSION 3.24)
project(LLMChat LANGUAGES C CXX)
# Objective-C++ before SDL is added, so Ninja generates its rules on macOS
if(APPLE)
    enable_language(OBJCXX)
endif()

# UILO builds as C++23; the chat program itself is C++26, which the inference
# engine in ../../include needs (g++ 14+ or a current clang)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 23)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ext/UILO/CMakeLists.txt")
    message(FATAL_ERROR "ext/UILO is missing. Run ./build.sh, which fetches UILO and its dependencies.")
endif()

# ---- UILO ----------------------------------------------------------------
# The same build adaptation BOLOCR applies: SDL is built in this tree rather
# than from a cache under ext/UILO. Applied once, never over local edits.
find_package(Git REQUIRED)
set(_uilo "${CMAKE_CURRENT_SOURCE_DIR}/ext/UILO")
set(_uilo_patch "${CMAKE_CURRENT_SOURCE_DIR}/ext/uilo-build.patch")
execute_process(COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_uilo_patch}"
    WORKING_DIRECTORY "${_uilo}" RESULT_VARIABLE _uilo_patched OUTPUT_QUIET ERROR_QUIET)
if(NOT _uilo_patched EQUAL 0)
    execute_process(COMMAND "${GIT_EXECUTABLE}" apply "${_uilo_patch}"
        WORKING_DIRECTORY "${_uilo}" RESULT_VARIABLE _uilo_apply ERROR_VARIABLE _uilo_error)
    if(NOT _uilo_apply EQUAL 0)
        message(FATAL_ERROR "Could not apply the UILO build patch: ${_uilo_error}")
    endif()
endif()

# Without the Vulkan loader there is still the software renderer
set(_vulkan "${_uilo}/ext/VALO/ext/vulkan")
if(WIN32 AND NOT EXISTS "${_vulkan}/Lib/vulkan-1.lib" AND NOT EXISTS "${_vulkan}/Lib/vulkan-1.dll")
    message(STATUS "No Windows Vulkan loader; building the software renderer only")
    set(VALO_VULKAN OFF)
endif()
add_subdirectory(ext/UILO)

# Keep UILO's archive in this build tree instead of ext/UILO/lib
foreach(_kind ARCHIVE LIBRARY RUNTIME)
    set_target_properties(uilo PROPERTIES ${_kind}_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/uilo")
    foreach(_config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set_target_properties(uilo PROPERTIES ${_kind}_OUTPUT_DIRECTORY_${_config} "${CMAKE_CURRENT_BINARY_DIR}/uilo")
    endforeach()
endforeach()

# ---- the chat program ----------------------------------------------------
file(GLOB CHAT_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
add_executable(llm-chat WIN32 ${CHAT_SOURCES})
set_target_properties(llm-chat PROPERTIES
    CXX_STANDARD 26
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin/$<CONFIG>")
target_include_directories(llm-chat PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
target_link_libraries(llm-chat PRIVATE uilo)
if(NOT MSVC)
    target_compile_options(llm-chat PRIVATE -Wall -O3 -march=native)
endif()
if(MINGW)
    # A WIN32 program with an ordinary main(), statically linked so the exe
    # runs without MSYS2's DLLs beside it
    target_link_options(llm-chat PRIVATE -mwindows -static)
endif()

# Built under build/<config>, then copied to bin/, so bin/ always holds the
# configuration built last
add_custom_command(TARGET llm-chat POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_SOURCE_DIR}/bin"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:llm-chat>"
        "${CMAKE_CURRENT_SOURCE_DIR}/bin/$<TARGET_FILE_NAME:llm-chat>")
