cmake_minimum_required(VERSION 3.21)
project(DNDSCudaCopyCheck LANGUAGES CXX)

# A developer diagnostic. The solver has no LLVM dependency.
find_package(LLVM CONFIG REQUIRED)
find_package(Clang CONFIG REQUIRED HINTS "${LLVM_DIR}/../clang")
add_executable(dnds-cuda-copy-check CudaCopyCheck.cpp)
target_compile_features(dnds-cuda-copy-check PRIVATE cxx_std_17)
target_include_directories(dnds-cuda-copy-check SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
target_link_libraries(dnds-cuda-copy-check PRIVATE clang-cpp LLVM)

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME cuda_copy_check_contracts
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify.py"
                "$<TARGET_FILE:dnds-cuda-copy-check>")
endif()
