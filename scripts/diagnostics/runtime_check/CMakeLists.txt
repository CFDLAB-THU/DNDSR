cmake_minimum_required(VERSION 3.21)
project(DNDSRuntimeCheck LANGUAGES CXX)

# Standalone host diagnostic. DNDSR itself never links LLVM or Clang.
find_package(LLVM CONFIG REQUIRED)
find_package(Clang CONFIG REQUIRED HINTS "${LLVM_DIR}/../clang")
add_executable(dnds-runtime-check RuntimeCheck.cpp)
target_compile_features(dnds-runtime-check PRIVATE cxx_std_17)
target_include_directories(dnds-runtime-check SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
target_link_libraries(dnds-runtime-check PRIVATE clang-cpp LLVM)

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME runtime_check_contracts
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify.py"
            "$<TARGET_FILE:dnds-runtime-check>")
endif()
