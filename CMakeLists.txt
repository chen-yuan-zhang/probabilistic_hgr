cmake_minimum_required(VERSION 3.16)

### if no build type is set, it is "Release"
if (NOT CMAKE_BUILD_TYPE OR CMAKE_BUILD_TYPE STREQUAL "")
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "" FORCE)
endif()

FIND_PACKAGE(Boost)
IF (Boost_FOUND)
    INCLUDE_DIRECTORIES(${Boost_INCLUDE_DIR})
    ADD_DEFINITIONS( "-DHAS_BOOST" )
ENDIF()

if (${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
    set(MACOSX TRUE)
endif()

list(APPEND compiler_flags -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -pedantic "$<$<CONFIG:DEBUG>:-Og;-ggdb3>" "$<$<CONFIG:RELEASE>:-O2>")
IF ( MACOSX )
   list(APPEND linker_flags "$<$<CONFIG:RELEASE>:-flto>")
ELSE()
   list(APPEND linker_flags "$<$<CONFIG:RELEASE>:-flto;-static;-static-libgcc>")
ENDIF()

project(probabilistic_hgr)

set(CMAKE_CXX_STANDARD 14)

add_subdirectory(verifier)

# ---------------------------------------------------------------------------
# pandaPIpgrRepairVerify — the observation-enforcing (PGR) encoder.
#
# This target, the verifier/ subproject and main.cpp come from upstream
# pandaPIpgrRepairVerify (BSD 3-Clause, see LICENSE.pandaPIpgrRepairVerify).
# prefEncoding/, htnModel/ and utils/ are this repository's modified copies.
# ---------------------------------------------------------------------------
add_executable(pandaPIpgrRepairVerify main.cpp
        htnModel/Model.cpp htnModel/ProgressionNetwork.cpp
        prefEncoding/GroundPrefixEncoding.cpp prefEncoding/GroundPrefixEncoding.h
        utils/noDelIntSet.h utils/FlexIntStack.h utils/IntUtil.h utils/StringUtil.h
        utils/noDelIntSet.cpp utils/FlexIntStack.cpp utils/IntUtil.cpp utils/StringUtil.cpp
        )
target_link_libraries(pandaPIpgrRepairVerify
    PUBLIC
        to_verifier)
target_compile_options(pandaPIpgrRepairVerify PUBLIC ${compiler_flags})
target_link_options(pandaPIpgrRepairVerify  PUBLIC ${linker_flags})

# ---------------------------------------------------------------------------
# Estimators specific to this repository. These need C++17, so they are built
# as their own targets rather than under the upstream C++14 settings above.
# ./build.sh compiles exactly these four with plain g++ if you prefer.
# ---------------------------------------------------------------------------
set(HGR_SHARED
    htnModel/Model.cpp htnModel/ProgressionNetwork.cpp
    utils/noDelIntSet.cpp utils/FlexIntStack.cpp utils/IntUtil.cpp utils/StringUtil.cpp
)

foreach(tgt compute_normalized_likelihood compute_monroe posterior_helper)
    add_executable(${tgt} ${tgt}.cpp ${HGR_SHARED})
    target_include_directories(${tgt} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    set_target_properties(${tgt} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
endforeach()

# compute_posterior is self-contained (no HTN model needed).
add_executable(compute_posterior compute_posterior.cpp)
set_target_properties(compute_posterior PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
