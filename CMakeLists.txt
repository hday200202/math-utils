# util-libraries: header-only libraries, their tests, and the llm binary.
#
# Driven by ./build.sh <target> <build_type>; see there. One build tree per
# build type under build/, and every program lands in bin/<type>/ exactly
# where the old makefile put it, so ./bin/release/llm keeps working.
#
#   build types   debug    -O0 -g
#                 release  -O3, -march=native where the makefile had it
#                 rdbi     -O2 -g (release with debug info)
#
# GPU backend, chosen at configure time (-DAI_GPU_BACKEND=...):
#
#   auto   Metal on macOS when xcrun has it, else HIP when hipcc is found,
#          else the CPU stub
#   cpu    src/gpu/Stub.cpp: --gpu still parses and is told no
#   hip    src/gpu/Kernels.hip through hipcc
#   metal  src/gpu/Metal.mm with the offline Kernels.metal embedded
#
# There is one llm binary, not two: include/ai/gpu/Device.hpp is plain C++
# and entirely inline, so only the backend differs, at link time.
#
# LINUX AND WINDOWS DIFFER IN ONE PLACE. Linux links the HIP object straight
# into the executable. Windows cannot: hipcc emits host code against the
# MSVC C++ ABI and this project is MinGW g++ against libstdc++, so the
# backend becomes a DLL beside the executable and the two sides meet across
# the C entry points in include/ai/gpu/DeviceABI.h.

cmake_minimum_required(VERSION 3.24)
project(util-libraries LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)                 # -std=c++26, as the makefile had
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The flags come from the table below, not from CMake's per-config defaults
# (which would add -DNDEBUG to release and change what asserts do)
foreach(_config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_CXX_FLAGS_${_config} "")
endforeach()

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
string(TOLOWER "${CMAKE_BUILD_TYPE}" _type)
if(_type STREQUAL "debug")
    set(KIND debug)
    set(OPT -O0 -g)
elseif(_type STREQUAL "relwithdebinfo")
    set(KIND rdbi)
    set(OPT -O2 -g)
else()
    set(KIND release)
    set(OPT -O3)
endif()
set(OUT_DIR "${CMAKE_SOURCE_DIR}/bin/${KIND}")

# Vec3/Vec4 expose anonymous-union swizzles and intentionally support flat
# aggregate initialisation; clang asks for redundant nested braces
set(EXTRA_WARN "")
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(EXTRA_WARN -Wno-missing-braces)
endif()


# ========================================================================= #
#   GPU backend
# ========================================================================= #

set(AI_GPU_BACKEND "auto" CACHE STRING "GPU backend: auto, cpu, hip or metal")
set_property(CACHE AI_GPU_BACKEND PROPERTY STRINGS auto cpu hip metal)
set(GPU_ARCH "" CACHE STRING "HIP offload arch, eg. gfx1150 (detected when empty)")

# hipcc: on PATH, or where the HIP SDK installs - including the per-user
# unpack under LOCALAPPDATA - for a terminal opened before the install
set(_hip_hints "")
if(DEFINED ENV{HIP_PATH})
    list(APPEND _hip_hints "$ENV{HIP_PATH}/bin")
endif()
if(WIN32)
    file(GLOB _hip_globbed LIST_DIRECTORIES true
        "$ENV{LOCALAPPDATA}/AMD/ROCm/PFiles64/AMD/ROCm/*/bin"
        "C:/Program Files/AMD/ROCm/*/bin")
    list(SORT _hip_globbed ORDER DESCENDING)    # newest version first
    list(APPEND _hip_hints ${_hip_globbed})
else()
    list(APPEND _hip_hints /opt/rocm/bin)
endif()
find_program(HIPCC NAMES hipcc hipcc.exe hipcc.bat HINTS ${_hip_hints})

set(BACKEND "${AI_GPU_BACKEND}")
if(BACKEND STREQUAL "auto")
    set(BACKEND cpu)
    if(APPLE)
        execute_process(COMMAND xcrun -f metallib RESULT_VARIABLE _no_metal OUTPUT_QUIET ERROR_QUIET)
        if(_no_metal EQUAL 0)
            set(BACKEND metal)
        endif()
    elseif(HIPCC)
        set(BACKEND hip)
    endif()
endif()
if(NOT BACKEND MATCHES "^(cpu|hip|metal)$")
    message(FATAL_ERROR "AI_GPU_BACKEND must be auto, cpu, hip or metal")
endif()
if(BACKEND STREQUAL "metal" AND NOT APPLE)
    message(FATAL_ERROR "the Metal backend needs macOS")
endif()
if(BACKEND STREQUAL "hip" AND NOT HIPCC)
    message(FATAL_ERROR "the HIP backend needs hipcc; install the HIP SDK or set HIP_PATH")
endif()

# GPU_SOURCES / GPU_LINK / GPU_DEFS are what a program using the backend
# adds; GPU_DEPENDS is the target that must be built first
set(GPU_SOURCES "")
set(GPU_LINK "")
set(GPU_DEFS "")
set(GPU_DEPENDS "")

if(BACKEND STREQUAL "hip")
    # ask the machine which card it has; gfx1100 (RDNA3) when nothing answers
    if(NOT GPU_ARCH)
        get_filename_component(_hip_bin "${HIPCC}" DIRECTORY)
        foreach(_probe rocminfo hipInfo "${_hip_bin}/hipInfo")
            execute_process(COMMAND ${_probe} OUTPUT_VARIABLE _info ERROR_QUIET RESULT_VARIABLE _rc)
            if(_rc EQUAL 0 AND _info MATCHES "gfx[0-9a-f]+")
                set(GPU_ARCH "${CMAKE_MATCH_0}")
                break()
            endif()
        endforeach()
        if(NOT GPU_ARCH)
            set(GPU_ARCH gfx1100)
        endif()
    endif()
    message(STATUS "GPU backend: HIP (${GPU_ARCH}) via ${HIPCC}")

    set(_hip_src "${CMAKE_SOURCE_DIR}/src/gpu/Kernels.hip")
    set(_hip_deps "${_hip_src}" "${CMAKE_SOURCE_DIR}/include/ai/gpu/DeviceABI.h")
    if(WIN32)
        # -fno-cuda-host-device-constexpr: MSVC 14.51 (VS 2026) declares
        # constexpr isless/isgreater/... under clang, and HIP would otherwise
        # make every constexpr function __host__ __device__, colliding with
        # the device versions in clang's HIP math headers. The kernels use
        # no std math. dllexport is fine on the host; the device pass warns.
        set(_dll "${OUT_DIR}/gpu-kernels.dll")
        add_custom_command(OUTPUT "${_dll}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${OUT_DIR}"
            COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} -std=c++17 -O3 -shared
                    -Xclang -fno-cuda-host-device-constexpr -Wno-ignored-attributes
                    -DAI_GPU_BUILDING_DLL "${_hip_src}" -o "${_dll}"
            DEPENDS ${_hip_deps}
            COMMENT "HIP kernels for ${GPU_ARCH} -> gpu-kernels.dll"
            VERBATIM)
        add_custom_target(gpu-kernels DEPENDS "${_dll}")
        set(GPU_LINK "${_dll}")                 # MinGW links straight to a DLL
        set(GPU_DEFS AI_GPU_USE_DLL)
    else()
        set(_obj "${CMAKE_BINARY_DIR}/gpu-kernels.o")
        add_custom_command(OUTPUT "${_obj}"
            COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} -std=c++17 -O3 -fPIC -c "${_hip_src}" -o "${_obj}"
            DEPENDS ${_hip_deps}
            COMMENT "HIP kernels for ${GPU_ARCH}"
            VERBATIM)
        add_custom_target(gpu-kernels DEPENDS "${_obj}")
        get_filename_component(_rocm "${HIPCC}" DIRECTORY)
        set(GPU_LINK "${_obj}" "-L${_rocm}/../lib" amdhip64)
    endif()
    set(GPU_DEPENDS gpu-kernels)

elseif(BACKEND STREQUAL "metal")
    message(STATUS "GPU backend: Metal")
    enable_language(OBJCXX)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(_m "${CMAKE_BINARY_DIR}/metal")
    # the offline library is embedded, so moving the binary never loses it
    add_custom_command(OUTPUT "${_m}/metal_library.h"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_m}"
        COMMAND xcrun metal -std=metal3.0 -O3 -fno-fast-math -c "${CMAKE_SOURCE_DIR}/src/gpu/Kernels.metal" -o "${_m}/kernels.air"
        COMMAND xcrun metallib "${_m}/kernels.air" -o "${_m}/kernels.metallib"
        COMMAND Python3::Interpreter "${CMAKE_SOURCE_DIR}/tools/embed_metal.py" "${_m}/kernels.metallib" "${_m}/metal_library.h"
        DEPENDS "${CMAKE_SOURCE_DIR}/src/gpu/Kernels.metal" "${CMAKE_SOURCE_DIR}/tools/embed_metal.py"
        COMMENT "Metal kernels"
        VERBATIM)
    add_library(metal-backend OBJECT "${CMAKE_SOURCE_DIR}/src/gpu/Metal.mm" "${_m}/metal_library.h")
    set_target_properties(metal-backend PROPERTIES OBJCXX_STANDARD 20)
    target_include_directories(metal-backend PRIVATE "${_m}")
    target_compile_options(metal-backend PRIVATE -O3 -fobjc-arc -Wall -Werror)
    set(GPU_SOURCES $<TARGET_OBJECTS:metal-backend>)
    set(GPU_LINK "-framework Metal" "-framework Foundation")
    set(GPU_DEPENDS metal-backend)

else()
    message(STATUS "GPU backend: none (CPU stub)")
    set(GPU_SOURCES "${CMAKE_SOURCE_DIR}/src/gpu/Stub.cpp")
endif()


# ========================================================================= #
#   Programs
#
#   util_program(name source [NATIVE] [WARN] [GPU|STUB])
#     NATIVE  -march=native in release, where the makefile had it
#     WARN    -Wall (every target is -Werror; a few never had -Wall)
#     GPU     the selected backend; STUB always the CPU stub
# ========================================================================= #

function(util_program name source)
    cmake_parse_arguments(P "NATIVE;WARN;GPU;STUB;NOWERROR" "" "" ${ARGN})
    set(_sources "${CMAKE_SOURCE_DIR}/src/${source}")
    if(P_STUB)
        list(APPEND _sources "${CMAKE_SOURCE_DIR}/src/gpu/Stub.cpp")
    elseif(P_GPU)
        list(APPEND _sources ${GPU_SOURCES})
    endif()

    add_executable(${name} ${_sources})
    target_include_directories(${name} PRIVATE "${CMAKE_SOURCE_DIR}/src" "${CMAKE_SOURCE_DIR}/include")
    set(_flags ${OPT} ${EXTRA_WARN})
    if(NOT P_NOWERROR)
        list(APPEND _flags -Werror)
    endif()
    if(P_WARN)
        list(APPEND _flags -Wall)
    endif()
    if(P_NATIVE AND KIND STREQUAL "release")
        list(APPEND _flags -march=native)
    endif()
    target_compile_options(${name} PRIVATE ${_flags})
    set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${OUT_DIR}")

    if(P_GPU)
        target_compile_definitions(${name} PRIVATE ${GPU_DEFS})
        target_link_libraries(${name} PRIVATE ${GPU_LINK})
        if(GPU_DEPENDS)
            add_dependencies(${name} ${GPU_DEPENDS})
        endif()
    endif()
endfunction()

# demos
util_program(demo           demo.cpp)
util_program(time           time.cpp           NOWERROR)
util_program(random         random.cpp         WARN)
util_program(neuralnet      neuralnet.cpp      WARN)

# library tests
util_program(quat-testing   quat-testing.cpp   WARN)
util_program(tensor-testing tensor-testing.cpp WARN NATIVE)
util_program(json-testing   json-testing.cpp   WARN NATIVE)
util_program(image-testing  image-testing.cpp  WARN NATIVE)

# the inference engine. The architecture and vision suites stay on the stub:
# they test the model and the loader, and have no business needing ROCm
util_program(llm            LLM.cpp            WARN NATIVE GPU)
util_program(llm-testing    llm-testing.cpp    WARN NATIVE STUB)
util_program(vision-testing vision-testing.cpp WARN NATIVE STUB)

# which backend this tree has, for build.sh to read back
file(WRITE "${CMAKE_BINARY_DIR}/backend.txt" "${BACKEND}")

# GPU correctness and bandwidth: only meaningful with a backend
if(NOT BACKEND STREQUAL "cpu")
    util_program(gpu-testing gpu-testing.cpp   WARN NATIVE GPU)
endif()

# what 'all' means to build.sh: everything the makefile's 'all' built
add_custom_target(default-set DEPENDS quat-testing tensor-testing json-testing image-testing
                                      llm llm-testing vision-testing)
