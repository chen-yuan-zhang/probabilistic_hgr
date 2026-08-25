# Vendored from upstream pandaPIpgrRepairVerify (BSD 3-Clause).
# Local change: ${pandaPIpgrRepairVerify_SOURCE_DIR} -> ${CMAKE_SOURCE_DIR},
# so the include paths do not depend on the top-level project() name.
project(to-verifier)


# commands for the util library
file(GLOB UTIL_SOURCE_FILES 
    "util/*.cpp"
    "../htnModel/Model.cpp" 
    "../htnModel/ProgressionNetwork.cpp"
    "../utils/*.cpp"
)

add_library(util
    ${UTIL_SOURCE_FILES}
)

target_include_directories(util
    PUBLIC
        ${CMAKE_SOURCE_DIR}/verifier/
        ${CMAKE_SOURCE_DIR}/to_verifier/
        ${CMAKE_SOURCE_DIR}/util
        ${CMAKE_SOURCE_DIR}/htnModel
        ${CMAKE_SOURCE_DIR}/utils
        util/
)

# commands for the TO verifier
file(GLOB TO_SOURCE_FILES 
    "to_verifier/*.cpp" 
)

add_library(to_verifier
    ${TO_SOURCE_FILES}
)

target_include_directories(to_verifier
    PUBLIC
        ${CMAKE_SOURCE_DIR}/verifier/
        ${CMAKE_SOURCE_DIR}/to_verifier/
        ${CMAKE_SOURCE_DIR}/htnModel
        ${CMAKE_SOURCE_DIR}/utils
        ${CMAKE_SOURCE_DIR}/
        to_verifier
)

target_link_libraries(to_verifier
    PUBLIC
        util
)
