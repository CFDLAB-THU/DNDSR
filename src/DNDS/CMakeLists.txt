# message("source dir is ${PROJECT_SOURCE_DIR}")

# project(DNDS LANGUAGES CXX)

set(DNDS_PCH_CPPS
Support/PCH/EigenPCH.cpp
Support/PCH/ExprtkPCH.cpp)
set(DNDS_PCH_HPPS
Support/PCH/EigenPCH.hpp
Support/PCH/ExprtkPCH.hpp)

dnds_add_lib_pch(dnds_PCHs "${DNDS_PCH_CPPS}" "${DNDS_PCH_HPPS}" "" 
    OFF OFF) # SHARED,FAST
set(DNDS_PCH_TARGETS dnds_PCHs)
dnds_variable_to_parent_scope(DNDS_PCH_TARGETS)

dnds_add_lib_pch(dnds_PCHs_fast "${DNDS_PCH_CPPS}" "${DNDS_PCH_HPPS}" ""
    OFF ON) # SHARED,FAST
set(DNDS_PCH_TARGETS_FAST dnds_PCHs_fast)
dnds_variable_to_parent_scope(DNDS_PCH_TARGETS_FAST)

set(LIBNAME dnds)
find_package(Threads REQUIRED)
if(DNDS_USE_CALIPER)
    find_package(caliper CONFIG REQUIRED HINTS "${DNDS_CFD_EXTERNALS_INSTALL}/share/cmake/caliper")
endif()

set(LINKS
${DNDS_EXTERNAL_LIBS}
Threads::Threads
)
if(DNDS_USE_NCCL)
    find_path(DNDS_NCCL_INCLUDE_DIR nccl.h HINTS ${NCCL_ROOT} ENV NCCL_ROOT PATH_SUFFIXES include)
    find_library(DNDS_NCCL_LIBRARY NAMES nccl libnccl.so.2 HINTS ${NCCL_ROOT} ENV NCCL_ROOT PATH_SUFFIXES lib lib64)
    if(NOT EXISTS "${DNDS_NCCL_INCLUDE_DIR}/nccl.h" OR NOT EXISTS "${DNDS_NCCL_LIBRARY}")
        message(FATAL_ERROR "NCCL is enabled (the CUDA default), but headers/runtime were not found. Set NCCL_ROOT or DNDS_NCCL_INCLUDE_DIR/DNDS_NCCL_LIBRARY, or explicitly opt out with -DDNDS_USE_NCCL=OFF.")
    endif()
    add_library(DNDS_NCCL UNKNOWN IMPORTED GLOBAL)
    set_target_properties(DNDS_NCCL PROPERTIES IMPORTED_LOCATION "${DNDS_NCCL_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${DNDS_NCCL_INCLUDE_DIR}")
endif()

if(DNDS_COMMUNICATION_AUDIT)
    set_property(SOURCE Diagnostics/Timeline.cpp Runtime/Execution/EagerEngine.cpp Runtime/Communication/NCCLTransfer.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS DNDS_COMMUNICATION_AUDIT=1)
endif()
set(CPPS
MPI/MPI.cpp
Core/Defines.cpp
Core/Errors.cpp
Core/FormatSpec.cpp
IO/CsvRecords.cpp
Config/EnvReader.cpp
Config/EnvValue.cpp
Device/DeviceStorage.cpp
Runtime/Storage/Buffer.cpp
Runtime/Storage/AllocationDiagnostics.cpp
Runtime/Storage/AllocationReport.cpp
Runtime/Execution/EagerEngine.cpp
Runtime/Execution/AccessTracking.cpp
Runtime/Execution/CUDAExecution.cpp
Runtime/Execution/CUDAStream.cpp
Runtime/Communication/Exchange.cpp
Runtime/Storage/ElementSchema.cpp
Runtime/Communication/RowTransfer.cpp
Runtime/Communication/RowTransfer_Route.cpp
Runtime/Communication/MPIGlobalReduction.cpp
Runtime/Communication/NCCLTransfer.cpp
Algebra/DofAlgebra.cpp
Algebra/AmgXPreconditioner.cpp
Algebra/AmgXDiagnostics.cpp
Algebra/BatchedSVD.cpp
Algebra/LocalProducts.cpp
Diagnostics/Profiling.cpp
Diagnostics/Timeline.cpp
Math/HardEigen.cpp
Serializer/SerializerBase.cpp
Serializer/SerializerJSON.cpp
Serializer/SerializerH5.cpp
Config/ExprtkWrapper.cpp
Config/JsonSchema.cpp
Config/JsonPointer.cpp
Legacy/Vector.cpp
Legacy/ArrayDOF_inst/ArrayDOF_op_1.cpp
Legacy/ArrayDOF_inst/ArrayDOF_op_2.cpp
Legacy/ArrayDOF_inst/ArrayDOF_op_3.cpp
Legacy/ArrayDOF_inst/ArrayDOF_op_4.cpp
Legacy/ArrayDOF_inst/ArrayDOF_op_5.cpp
Legacy/ArrayDOF_inst/ArrayDOF_op_6.cpp
Legacy/ArrayDOF_inst/ArrayDOF_op_7.cpp
Legacy/ArrayDOF_inst/ArrayDOF_op_8.cpp
Legacy/ArrayDOF_inst/ArrayDOF_op_D.cpp
Legacy/ArrayDOF_inst/ArrayDOF_op_I.cpp
)

if(DNDS_USE_SYCL)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-fsycl" DNDS_CXX_HAS_FSYCL)
    if(NOT DNDS_CXX_HAS_FSYCL)
        message(FATAL_ERROR "DNDS_USE_SYCL requires a DPC++ CMAKE_CXX_COMPILER supporting -fsycl")
    endif()
    get_filename_component(_sycl_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
    find_library(DNDS_SYCL_LIBRARY NAMES sycl HINTS "${_sycl_bin}/../lib" REQUIRED)
    set(DNDS_SYCL_KERNEL_FLAGS "" CACHE STRING "DPC++ target and backend flags for Runtime arithmetic kernels")
    list(APPEND CPPS Runtime/Execution/SYCLExecution.cpp Runtime/Execution/SYCLLauncher.cpp Algebra/DofAlgebra_SYCL.cpp)
    list(APPEND LINKS "${DNDS_SYCL_LIBRARY}")
    set_source_files_properties(Algebra/DofAlgebra_SYCL.cpp PROPERTIES COMPILE_OPTIONS "-fsycl;${DNDS_SYCL_KERNEL_FLAGS}")
    set_source_files_properties(Runtime/Execution/SYCLExecution.cpp Runtime/Execution/SYCLLauncher.cpp PROPERTIES COMPILE_OPTIONS "-fsycl")
endif()

if (DNDS_USE_CUDA)
    if(DNDS_USE_AMGX)
        list(APPEND CPPS Algebra/AmgXPreconditioner_Inverse.cu)
    endif()
    list(APPEND CPPS Algebra/DofAlgebra_CUDA.cu)
    list(APPEND CPPS Algebra/LocalProducts_CUDA.cu)
    list(APPEND CPPS Runtime/Communication/RowTransfer_CUDA.cu)
    list(APPEND CPPS Device/DeviceStorage_CUDA.cu)
    list(APPEND CPPS
        Legacy/ArrayDOF_inst/ArrayDOF_op_1.cu
        Legacy/ArrayDOF_inst/ArrayDOF_op_2.cu
        Legacy/ArrayDOF_inst/ArrayDOF_op_3.cu
        Legacy/ArrayDOF_inst/ArrayDOF_op_4.cu
        Legacy/ArrayDOF_inst/ArrayDOF_op_5.cu
        Legacy/ArrayDOF_inst/ArrayDOF_op_6.cu
        Legacy/ArrayDOF_inst/ArrayDOF_op_7.cu
        Legacy/ArrayDOF_inst/ArrayDOF_op_8.cu
        Legacy/ArrayDOF_inst/ArrayDOF_op_D.cu
        Legacy/ArrayDOF_inst/ArrayDOF_op_I.cu)
endif()

message(STATUS "DNDS_PCH_TARGETS ${DNDS_PCH_TARGETS}")
message(STATUS "DNDS_PCH_TARGETS_FAST ${DNDS_PCH_TARGETS_FAST}")
message(STATUS "CMAKE_DISABLE_PRECOMPILE_HEADERS ${CMAKE_DISABLE_PRECOMPILE_HEADERS}")

dnds_add_lib_pair(${LIBNAME} "${CPPS}" "${LINKS}" "${LINKS}" "${DNDS_PCH_TARGETS_FAST}"
    ON ON)  # FAST, EXCLUDE
set(_dnds_compile_targets ${LIBNAME} ${LIBNAME}_shared)
if(TARGET ${LIBNAME}_objects)
    list(APPEND _dnds_compile_targets ${LIBNAME}_objects)
endif()
# MPI types and inline operations occur in public Runtime and algebra headers.
target_link_libraries(dnds INTERFACE MPI::MPI_CXX)
target_link_libraries(dnds_shared INTERFACE MPI::MPI_CXX)
if(DNDS_USE_SYCL)
    target_link_options(dnds INTERFACE -fsycl ${DNDS_SYCL_KERNEL_FLAGS})
    target_link_options(dnds_shared PRIVATE -fsycl ${DNDS_SYCL_KERNEL_FLAGS})
    foreach(_target IN LISTS _dnds_compile_targets)
        target_compile_definitions(${_target} PUBLIC DNDS_USE_SYCL)
    endforeach()
    # DPC++ treats its own lib directory as implicit at link time. That
    # directory may be private to the user and absent from the system loader.
    get_filename_component(_dnds_sycl_libdir "${DNDS_SYCL_LIBRARY}" DIRECTORY)
    target_link_options(dnds INTERFACE "LINKER:-rpath,${_dnds_sycl_libdir}")
    set_property(TARGET dnds_shared APPEND PROPERTY BUILD_RPATH "${_dnds_sycl_libdir}")
    set_property(TARGET dnds_shared APPEND PROPERTY INSTALL_RPATH "${_dnds_sycl_libdir}")
endif()
if(DNDS_USE_CALIPER)
    foreach(_target IN LISTS _dnds_compile_targets)
        target_link_libraries(${_target} PRIVATE caliper)
        target_compile_definitions(${_target} PRIVATE DNDS_USE_CALIPER)
    endforeach()
endif()
if(DNDS_USE_CUDA)
    foreach(_target IN LISTS _dnds_compile_targets)
        target_link_libraries(${_target} PRIVATE CUDA::cusolver)
    endforeach()
    # Installed Python libraries must keep the toolkit selected at configure
    # time, including transitive AmgX libraries. The host may have several
    # same-soname CUDA releases in ldconfig; none is an implicit substitute.
    get_target_property(_DNDS_CUDART_LIBRARY CUDA::cudart IMPORTED_LOCATION)
    get_filename_component(_DNDS_CUDA_RUNTIME_DIR "${_DNDS_CUDART_LIBRARY}" DIRECTORY)
    set_property(TARGET ${LIBNAME}_shared APPEND PROPERTY INSTALL_RPATH "${_DNDS_CUDA_RUNTIME_DIR}")
endif()
if(DNDS_USE_AMGX)
    # Other native dependencies may expose an older amgx_c.h earlier on the
    # include path. Use the selected provider's header only in its adapter TU.
    set_property(SOURCE Algebra/AmgXPreconditioner.cpp APPEND PROPERTY COMPILE_DEFINITIONS
        "DNDS_AMGX_C_HEADER=\"${DNDS_AMGX_INCLUDE_DIR}/amgx_block_inverse.h\"")
    foreach(_target IN LISTS _dnds_compile_targets)
        target_link_libraries(${_target} PRIVATE DNDS::AmgX)
    endforeach()
    get_filename_component(_DNDS_AMGX_LIBRARY_DIR "${DNDS_AMGX_LIBRARY}" DIRECTORY)
    # An ELF executable linking the shared Runtime resolves its indirect
    # libamgxsh dependency at link time too. Prefer the verified fork when an
    # older same-SONAME provider is installed alongside the mesh dependencies.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_link_options(${LIBNAME}_shared INTERFACE "LINKER:-rpath-link,${_DNDS_AMGX_LIBRARY_DIR}")
    endif()
    set_property(TARGET ${LIBNAME}_shared APPEND PROPERTY INSTALL_RPATH "${_DNDS_AMGX_LIBRARY_DIR}")
endif()
if(DNDS_USE_NCCL)
    # The static-library helper links dependencies INTERFACE-only. This source
    # also needs the provider headers while compiling the library itself.
    foreach(_target IN LISTS _dnds_compile_targets)
        target_link_libraries(${_target} PRIVATE DNDS_NCCL)
        target_compile_definitions(${_target} PRIVATE DNDS_USE_NCCL)
    endforeach()
    # NCCL is an explicit external dependency, not a copied Torch payload.
    # Preserve the configured runtime location for the locally installed Python
    # package too; installing strips the ordinary build-tree RPATH.
    get_filename_component(_DNDS_NCCL_LIBRARY_DIR "${DNDS_NCCL_LIBRARY}" DIRECTORY)
    set_property(TARGET ${LIBNAME}_shared APPEND PROPERTY INSTALL_RPATH "${_DNDS_NCCL_LIBRARY_DIR}")
endif()

# install(TARGETS ${LIBNAME}
#     LIBRARY DESTINATION "DNDSR/lib"
#     ARCHIVE DESTINATION "DNDSR/lib"
#     COMPONENT libs
# )

install(TARGETS ${LIBNAME}_shared
    LIBRARY DESTINATION "DNDSR/lib"
    ARCHIVE DESTINATION "DNDSR/lib"
    COMPONENT py OPTIONAL
)

# Also install into the python package tree for editable installs
install(TARGETS ${LIBNAME}_shared
    LIBRARY DESTINATION "${PROJECT_SOURCE_DIR}/python/DNDSR/_lib"
    COMPONENT py OPTIONAL
)


set(CPPS_BIND
Bindings/dnds_pybind11.cpp
Runtime/Interop/Runtime_bind.cpp
Algebra/Algebra_bind.cpp
Runtime/Execution/Eager_bind.cpp
Runtime/Interop/MPI_bind.cpp
Runtime/Interop/DLPack_bind.cpp
Bindings/Defines_bind.cpp
Bindings/MPI_bind.cpp
Legacy/Array_bind.cpp
Legacy/ArrayDerived/ArrayAdjacency_bind.cpp
Legacy/ArrayDerived/ArrayEigenMatrix_bind.cpp
Legacy/ArrayDerived/ArrayEigenUniMatrixBatch_bind.cpp
Legacy/ArrayDerived/ArrayEigenVector_bind.cpp
Legacy/ArrayDOF_bind.cpp
Legacy/Array_bind_offset/Array_bind_1.cpp
Legacy/Array_bind_offset/Array_bind_2.cpp
Legacy/Array_bind_offset/Array_bind_3.cpp
Legacy/Array_bind_offset/Array_bind_4.cpp
Legacy/Array_bind_offset/Array_bind_5.cpp
Legacy/Array_bind_offset/Array_bind_6.cpp
Legacy/Array_bind_offset/Array_bind_7.cpp
Legacy/ArrayDerived/ArrayEigenMatrix_bind_cols/ArrayEigenMatrix_bind_n1.cpp
Legacy/ArrayDerived/ArrayEigenMatrix_bind_cols/ArrayEigenMatrix_bind_n2.cpp
Legacy/ArrayDerived/ArrayEigenMatrix_bind_cols/ArrayEigenMatrix_bind_n3.cpp
Legacy/ArrayDerived/ArrayEigenMatrix_bind_cols/ArrayEigenMatrix_bind_n4.cpp
Legacy/ArrayDerived/ArrayEigenMatrix_bind_cols/ArrayEigenMatrix_bind_n5.cpp
Legacy/ArrayDerived/ArrayEigenMatrix_bind_cols/ArrayEigenMatrix_bind_n6.cpp
Legacy/ArrayDerived/ArrayEigenMatrix_bind_cols/ArrayEigenMatrix_bind_n7.cpp
Legacy/ArrayDerived/ArrayEigenMatrix_bind_cols/ArrayEigenMatrix_bind_n8.cpp
Legacy/ArrayDerived/ArrayEigenMatrix_bind_cols/ArrayEigenMatrix_bind_nD.cpp
Legacy/ArrayDerived/ArrayEigenMatrix_bind_cols/ArrayEigenMatrix_bind_nI.cpp
Legacy/ArrayDerived/ArrayEigenUniMatrixBatch_bind_cols/ArrayEigenUniMatrixBatch_bind_n1.cpp
Legacy/ArrayDerived/ArrayEigenUniMatrixBatch_bind_cols/ArrayEigenUniMatrixBatch_bind_n2.cpp
Legacy/ArrayDerived/ArrayEigenUniMatrixBatch_bind_cols/ArrayEigenUniMatrixBatch_bind_n3.cpp
Legacy/ArrayDerived/ArrayEigenUniMatrixBatch_bind_cols/ArrayEigenUniMatrixBatch_bind_n4.cpp
Legacy/ArrayDerived/ArrayEigenUniMatrixBatch_bind_cols/ArrayEigenUniMatrixBatch_bind_n5.cpp
Legacy/ArrayDerived/ArrayEigenUniMatrixBatch_bind_cols/ArrayEigenUniMatrixBatch_bind_n6.cpp
Legacy/ArrayDerived/ArrayEigenUniMatrixBatch_bind_cols/ArrayEigenUniMatrixBatch_bind_n7.cpp
Legacy/ArrayDerived/ArrayEigenUniMatrixBatch_bind_cols/ArrayEigenUniMatrixBatch_bind_n8.cpp
Legacy/ArrayDerived/ArrayEigenUniMatrixBatch_bind_cols/ArrayEigenUniMatrixBatch_bind_nD.cpp
Legacy/ArrayDOF_bind_cols/ArrayDOF_bind_n1.cpp
Legacy/ArrayDOF_bind_cols/ArrayDOF_bind_n2.cpp
Legacy/ArrayDOF_bind_cols/ArrayDOF_bind_n3.cpp
Legacy/ArrayDOF_bind_cols/ArrayDOF_bind_n4.cpp
Legacy/ArrayDOF_bind_cols/ArrayDOF_bind_n5.cpp
Legacy/ArrayDOF_bind_cols/ArrayDOF_bind_n6.cpp
Legacy/ArrayDOF_bind_cols/ArrayDOF_bind_n7.cpp
Legacy/ArrayDOF_bind_cols/ArrayDOF_bind_n8.cpp
Legacy/ArrayDOF_bind_cols/ArrayDOF_bind_nD.cpp
Legacy/ArrayDOF_bind_cols/ArrayDOF_bind_nI.cpp
Serializer/Serializer_bind.cpp
)


dnds_add_py_module(${LIBNAME}_pybind11 "${CPPS_BIND}" "${LIBNAME}_shared;${LINKS}" "${DNDS_PCH_TARGETS_FAST}"
    ON ON ON)  # SHARED,FAST, EXCLUDE


install(
  TARGETS ${LIBNAME}_pybind11
  DESTINATION "DNDSR/DNDS/_ext"
  COMPONENT py OPTIONAL
)
install(
  TARGETS ${LIBNAME}_pybind11
  DESTINATION "${PROJECT_SOURCE_DIR}/python/DNDSR/DNDS/_ext"
  COMPONENT py OPTIONAL
)

# install(FILES ${DNDS_EXTERNAL_LIBS_REAL}
#     DESTINATION "${CMAKE_CURRENT_SOURCE_DIR}/_internal"
# )


# # this might not be a good idea.
# install(
#     RUNTIME_DEPENDENCY_SET DNDS_LIB_DEPENDENCY_XXX
#     DESTINATION ${CMAKE_CURRENT_SOURCE_DIR}/_internal
#     # POST_EXCLUDE_REGEXES ${DNDS_EXTERNAL_LIBS_DIRS_REGEX}
#     )


