# CMakeLists.txt for C++ unit tests (doctest)
#
# Usage:
#   cmake -DDNDS_BUILD_TESTS=ON ..
#   cmake --build . -t all_unit_tests -j8
#   ctest --test-dir . --output-on-failure
#
# For aggregated doctest summary (test cases + assertions):
#   python scripts/ctest_summary.py [ctest args...]
#
# Aggregate targets:
#   dnds_unit_tests  — only DNDS/ tests
#   geom_unit_tests  — only Geom/ tests
#   all_unit_tests   — everything
#
# MPI tests are registered for each np in DNDS_TEST_NP_LIST.
# Set via environment variable: DNDS_TEST_NP_LIST="1;2;4" cmake ..
# Default: 1;2;4;8
#
# OpenMP threads can be configured via DNDS_TEST_OMP_THREADS (default: 2).

# --- Read NP list from env, default to 1;2;4;8 ---
if(DEFINED ENV{DNDS_TEST_NP_LIST})
    set(DNDS_TEST_NP_LIST "$ENV{DNDS_TEST_NP_LIST}")
else()
    set(DNDS_TEST_NP_LIST "1;2;4;8")
endif()
message(STATUS "DNDS_TEST_NP_LIST: ${DNDS_TEST_NP_LIST}")

# --- Read OMP threads from env, default to 2 ---
if(DEFINED ENV{DNDS_TEST_OMP_THREADS})
    set(DNDS_TEST_OMP_THREADS "$ENV{DNDS_TEST_OMP_THREADS}")
else()
    set(DNDS_TEST_OMP_THREADS "2")
endif()
message(STATUS "DNDS_TEST_OMP_THREADS: ${DNDS_TEST_OMP_THREADS}")

# These independent numerical/admission oracles exercise NaNs, signed zero,
# strict singular-value cutoffs, tiny representable singular modes and
# exact boundary injection across different Cartesian bank profiles.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(
        CFV/test_SmallFilteredInverse.cpp CFV/SmallFilteredInverseFixture.cpp
        CFV/test_CartesianBankCapabilities.cpp
        CFV/CartesianSweepStorageCases.cpp CFV/CartesianRadialCases.cpp
        CFV/CartesianReconstructionAMGFixture.cpp CFV/CartesianReconstructionAMGExportCases.cpp
        CFV/CartesianReconstructionAMGProviderCases.cpp
        Geom/test_CartesianSolidSnapshot.cpp
        Cauchy/CartesianTreeDomainCases.cpp Cauchy/CartesianTreeDomainAdvancedCases.cpp
        Cauchy/CartesianTreeOutputCases.cpp Cauchy/CartesianTreeMigrationCases.cpp
        Cauchy/CartesianTreePseudoTimeScaleCases.cpp Cauchy/CartesianTreeWallCases.cpp
        Cauchy/CartesianTreeRHSProfileCases.cpp Cauchy/CartesianTreeRANSCases.cpp
        Cauchy/CartesianTreeAMGCases.cpp
        PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
endif()
if(DNDS_USE_CUDA)
    set_source_files_properties(CFV/test_SmallFilteredInverse_CUDA.cu PROPERTIES
        COMPILE_OPTIONS "--ftz=false;--fmad=false")
endif()

# --- Detect OpenMPI and add --oversubscribe if needed ---
# OpenMPI requires --oversubscribe when np > physical cores (common in CI/testing).
# MPICH/Intel MPI do not need (or recognize) this flag.
#
# Also support DNDS_TEST_MPIEXTRA: space-separated flags appended to every
# add_test MPI command (e.g. "--oversubscribe").  On GitHub runners set
# OMPI_MCA_rmaps_base_oversubscribe=1 as a belt-and-suspenders fallback.
if(NOT "$ENV{DNDS_TEST_MPIEXTRA}" STREQUAL "")
    separate_arguments(_DNDS_MPIEXTRA UNIX_COMMAND "$ENV{DNDS_TEST_MPIEXTRA}")
    list(APPEND MPIEXEC_PREFLAGS ${_DNDS_MPIEXTRA})
    message(STATUS "DNDS_TEST_MPIEXTRA: appending ${_DNDS_MPIEXTRA} to MPIEXEC_PREFLAGS")
elseif(MPIEXEC_EXECUTABLE)
    execute_process(
        COMMAND ${MPIEXEC_EXECUTABLE} --version
        OUTPUT_VARIABLE _MPIEXEC_VERSION_OUTPUT
        ERROR_VARIABLE _MPIEXEC_VERSION_OUTPUT
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(_MPIEXEC_VERSION_OUTPUT MATCHES "Open MPI")
        message(STATUS "Detected OpenMPI: adding --oversubscribe to MPIEXEC_PREFLAGS for tests")
        list(APPEND MPIEXEC_PREFLAGS "--oversubscribe")
    endif()
endif()

# --- Timeout per np ---
function(_dnds_np_timeout NP OUT_VAR)
    if(NP LESS_EQUAL 2)
        set(${OUT_VAR} ${DNDS_TEST_TIMEOUT} PARENT_SCOPE)
    elseif(NP LESS_EQUAL 4)
        math(EXPR _t "${DNDS_TEST_TIMEOUT} * 3 / 2")
        set(${OUT_VAR} ${_t} PARENT_SCOPE)
    else()
        math(EXPR _t "${DNDS_TEST_TIMEOUT} * 2")
        set(${OUT_VAR} ${_t} PARENT_SCOPE)
    endif()
endfunction()

find_path(DNDS_EXTERNAL_INCLUDE_DOCTEST doctest.h PATHS
    "${PROJECT_SOURCE_DIR}/external/doctest"
    NO_DEFAULT_PATH REQUIRED)

# Keep the executable owner explicit even for tests launched by MPI or a script.
function(dnds_register_test owner name)
    cmake_parse_arguments(PARSE_ARGV 2 test "" "" "COMMAND")
    add_test(NAME ${name} COMMAND ${test_COMMAND})
    set_property(TEST ${name} PROPERTY DNDS_TEST_TARGET ${owner})
    # Give script-launched and directly registered MPI tests the same slot
    # accounting as the module helpers. Explicit properties may override it.
    if(name MATCHES "_np([1-9][0-9]*)$")
        set_property(TEST ${name} PROPERTY PROCESSORS ${CMAKE_MATCH_1})
    endif()
    # Multi-rank device fixtures select GPUs by local rank. Concurrent tests
    # would reuse the same devices, including the AmgX and NCCL cases.
    if(DNDS_USE_CUDA AND name MATCHES "(^|_)(cuda|nccl|amgx|device|reduction_backends)(_|$)")
        set_property(TEST ${name} PROPERTY RESOURCE_LOCK dnds_gpu)
    endif()
endfunction()

# --- helper: add a serial unit test executable (DNDS) ---
function(dnds_add_unit_test TEST_NAME SRC_FILE LIBS)
    cmake_parse_arguments(PARSE_ARGV 3 test "TARGET_LINK_ONLY" "" "TEST_ARGS")
    set(TARGET_NAME "dnds_test_${TEST_NAME}")
    add_executable(${TARGET_NAME} ${SRC_FILE})
    set_property(GLOBAL APPEND PROPERTY DNDS_CPP_TEST_TARGETS ${TARGET_NAME})
    target_include_directories(${TARGET_NAME} PRIVATE
        ${DNDS_EXTERNAL_INCLUDE_DOCTEST}
        ${DNDS_EXTERNAL_INCLUDES}
        ${DNDS_INCLUDES})
    target_link_libraries(${TARGET_NAME} PRIVATE ${LIBS})
    if(NOT test_TARGET_LINK_ONLY)
        target_link_libraries(${TARGET_NAME} PRIVATE ${DNDS_EXTERNAL_LIBS})
    endif()
    if(DNDS_USE_CCACHE)
        set_property(TARGET ${TARGET_NAME} PROPERTY CXX_COMPILER_LAUNCHER ${DNDS_CCACHE_EXEC})
    endif()
    set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        EXCLUDE_FROM_ALL ON)
    dnds_register_test(${TARGET_NAME} dnds_${TEST_NAME} COMMAND ${TARGET_NAME} ${test_TEST_ARGS})
    _dnds_maybe_set_timeout(dnds_${TEST_NAME} ${DNDS_TEST_TIMEOUT})
    set_tests_properties(dnds_${TEST_NAME} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
endfunction()

# --- helper: add an MPI unit test executable (DNDS) ---
# MPI tests run all TEST_CASEs together per NP value (avoids mpirun overhead per test case).
function(dnds_add_mpi_test TEST_NAME SRC_FILE LIBS)
    cmake_parse_arguments(PARSE_ARGV 3 _test "LOCAL_CASES_ONCE" "" "")
    set(TARGET_NAME "dnds_test_${TEST_NAME}")
    add_executable(${TARGET_NAME} ${SRC_FILE})
    set_property(GLOBAL APPEND PROPERTY DNDS_CPP_TEST_TARGETS ${TARGET_NAME})
    target_include_directories(${TARGET_NAME} PRIVATE
        ${DNDS_EXTERNAL_INCLUDE_DOCTEST}
        ${DNDS_EXTERNAL_INCLUDES}
        ${DNDS_INCLUDES})
    target_link_libraries(${TARGET_NAME} PRIVATE ${LIBS} ${DNDS_EXTERNAL_LIBS})
    if(DNDS_USE_CCACHE)
        set_property(TARGET ${TARGET_NAME} PROPERTY CXX_COMPILER_LAUNCHER ${DNDS_CCACHE_EXEC})
    endif()
    set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        EXCLUDE_FROM_ALL ON)
    # Keep rank-local cases at np1, or at the first configured rank count
    # when np1 is absent. MPI-dependent cases still run at every count.
    if(_test_LOCAL_CASES_ONCE AND DNDS_TEST_NP_LIST)
        if("1" IN_LIST DNDS_TEST_NP_LIST)
            set(_local_case_np 1)
        else()
            list(GET DNDS_TEST_NP_LIST 0 _local_case_np)
        endif()
    endif()
    foreach(NP ${DNDS_TEST_NP_LIST})
        set(_case_filter)
        if(DEFINED _local_case_np AND NOT NP EQUAL _local_case_np)
            set(_case_filter --test-suite-exclude=rank-local)
        endif()
        _dnds_np_timeout(${NP} _TIMEOUT)
        dnds_register_test(${TARGET_NAME} dnds_${TEST_NAME}_np${NP}
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${NP}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${TARGET_NAME}> ${MPIEXEC_POSTFLAGS} ${_case_filter})
        _dnds_maybe_set_timeout(dnds_${TEST_NAME}_np${NP} ${_TIMEOUT})
        set_tests_properties(dnds_${TEST_NAME}_np${NP} PROPERTIES
            PROCESSORS ${NP}
            ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
    endforeach()
endfunction()

# --- helper: add a serial unit test executable (Geom) ---
function(geom_add_unit_test TEST_NAME SRC_FILE LIBS)
    set(TARGET_NAME "geom_test_${TEST_NAME}")
    add_executable(${TARGET_NAME} ${SRC_FILE})
    set_property(GLOBAL APPEND PROPERTY DNDS_CPP_TEST_TARGETS ${TARGET_NAME})
    target_include_directories(${TARGET_NAME} PRIVATE
        ${DNDS_EXTERNAL_INCLUDE_DOCTEST}
        ${DNDS_EXTERNAL_INCLUDES}
        ${DNDS_INCLUDES})
    target_link_libraries(${TARGET_NAME} PRIVATE ${LIBS} ${DNDS_EXTERNAL_LIBS})
    if(DNDS_USE_CCACHE)
        set_property(TARGET ${TARGET_NAME} PROPERTY CXX_COMPILER_LAUNCHER ${DNDS_CCACHE_EXEC})
    endif()
    set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        EXCLUDE_FROM_ALL ON)
    dnds_register_test(${TARGET_NAME} geom_${TEST_NAME} COMMAND ${TARGET_NAME})
    _dnds_maybe_set_timeout(geom_${TEST_NAME} ${DNDS_TEST_TIMEOUT})
    set_tests_properties(geom_${TEST_NAME} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
endfunction()

# --- helper: add an MPI unit test executable (Geom) ---
# MPI tests run all TEST_CASEs together per NP value (avoids mpirun overhead per test case).
function(geom_add_mpi_test TEST_NAME SRC_FILE LIBS)
    cmake_parse_arguments(PARSE_ARGV 3 _test "LOCAL_CASES_ONCE" "" "")
    set(TARGET_NAME "geom_test_${TEST_NAME}")
    add_executable(${TARGET_NAME} ${SRC_FILE})
    set_property(GLOBAL APPEND PROPERTY DNDS_CPP_TEST_TARGETS ${TARGET_NAME})
    target_include_directories(${TARGET_NAME} PRIVATE
        ${DNDS_EXTERNAL_INCLUDE_DOCTEST}
        ${DNDS_EXTERNAL_INCLUDES}
        ${DNDS_INCLUDES})
    target_link_libraries(${TARGET_NAME} PRIVATE ${LIBS} ${DNDS_EXTERNAL_LIBS})
    if(DNDS_USE_CCACHE)
        set_property(TARGET ${TARGET_NAME} PROPERTY CXX_COMPILER_LAUNCHER ${DNDS_CCACHE_EXEC})
    endif()
    set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        EXCLUDE_FROM_ALL ON)
    if(_test_LOCAL_CASES_ONCE AND DNDS_TEST_NP_LIST)
        if("1" IN_LIST DNDS_TEST_NP_LIST)
            set(_local_case_np 1)
        else()
            list(GET DNDS_TEST_NP_LIST 0 _local_case_np)
        endif()
    endif()
    foreach(NP ${DNDS_TEST_NP_LIST})
        set(_case_filter)
        if(DEFINED _local_case_np AND NOT NP EQUAL _local_case_np)
            set(_case_filter --test-suite-exclude=rank-local)
        endif()
        _dnds_np_timeout(${NP} _TIMEOUT)
        dnds_register_test(${TARGET_NAME} geom_${TEST_NAME}_np${NP}
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${NP}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${TARGET_NAME}> ${MPIEXEC_POSTFLAGS} ${_case_filter})
        _dnds_maybe_set_timeout(geom_${TEST_NAME}_np${NP} ${_TIMEOUT})
        set_tests_properties(geom_${TEST_NAME}_np${NP} PROPERTIES
            PROCESSORS ${NP}
            ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
    endforeach()
endfunction()

# ===================================================================
# Aggregate targets
# ===================================================================
add_custom_target(dnds_unit_tests)   # DNDS/ tests only
add_custom_target(geom_unit_tests)   # Geom/ tests only
add_custom_target(all_unit_tests)    # everything
add_dependencies(all_unit_tests dnds_unit_tests geom_unit_tests)

# ===================================================================
# DNDS core tests
# ===================================================================
dnds_add_unit_test(array "DNDS/test_Array.cpp" "dnds")
dnds_add_unit_test(core_algorithms "DNDS/test_CoreAlgorithms.cpp" "dnds")
add_dependencies(dnds_unit_tests dnds_test_core_algorithms)
dnds_add_unit_test(runtime "DNDS/test_Runtime.cpp" "dnds")
dnds_add_unit_test(runtime_array "DNDS/test_RuntimeArray.cpp" "dnds")
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 14)
    # Check each expected diagnostic at its source line. Never link or execute
    # the deliberately dangling examples, or change production warning flags.
    dnds_register_test(dnds_test_runtime_array dnds_borrowed_view_lifetimes
        COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -fsyntax-only -Xclang -verify
            -Wno-unknown-warning-option -Wdangling -Wreturn-stack-address
            "-I$<JOIN:$<TARGET_PROPERTY:dnds_test_runtime_array,INCLUDE_DIRECTORIES>,$<SEMICOLON>-I>"
            "${CMAKE_CURRENT_SOURCE_DIR}/DNDS/verify_BorrowedViews.cpp"
            COMMAND_EXPAND_LISTS)
endif()
dnds_add_unit_test(runtime_element_schema "DNDS/test_RuntimeElementSchema.cpp" "dnds")
add_dependencies(dnds_unit_tests dnds_test_runtime_element_schema)
dnds_add_unit_test(legacy_array_bridge "DNDS/test_LegacyArrayBridge.cpp" "dnds")
add_dependencies(dnds_unit_tests dnds_test_legacy_array_bridge)
dnds_add_unit_test(runtime_row_builder "DNDS/test_RuntimeRowBuilder.cpp" "dnds")
dnds_add_unit_test(runtime_engine "DNDS/test_EagerEngine.cpp" "dnds")
dnds_add_unit_test(access_tracking "DNDS/test_AccessTracking.cpp" "dnds")
dnds_add_unit_test(cauchy_config "Cauchy/test_Config.cpp" "cauchy;cfv;geom;dnds")
dnds_add_unit_test(cauchy_progress_output "Cauchy/test_ProgressOutput.cpp" "cauchy;cfv;geom;dnds")
dnds_add_unit_test(cauchy_config_shared "Cauchy/test_ConfigShared.cpp" "cauchy_shared" TARGET_LINK_ONLY)
# Reproduce a real pybind-style consumer of exported native configuration APIs.
set_target_properties(dnds_test_cauchy_config_shared PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
add_dependencies(dnds_unit_tests dnds_test_cauchy_config_shared)
dnds_add_unit_test(cauchy_physics "Cauchy/test_PerfectGas.cpp" "cauchy;cfv;geom;dnds")
dnds_add_unit_test(cauchy_state_input "Cauchy/test_StateInput.cpp" "cauchy;physics;cfv;geom;dnds")
dnds_add_unit_test(cauchy_rans_state "Cauchy/test_EquationRANS.cpp" "cauchy;physics;cfv;geom;dnds")
# Header-policy-only executable: the feature switch must not mix with a Cauchy
# library compiled without it. No Cauchy implementation is linked here.
dnds_add_unit_test(cauchy_rans_reconstruction_reduced "Cauchy/test_RANSReconstructionReduced.cpp" "physics;dnds")
target_compile_definitions(dnds_test_cauchy_rans_reconstruction_reduced PRIVATE USE_NS_SA_NUT_REDUCED_ORDER)
dnds_add_unit_test(cauchy_derived_fields "Cauchy/test_DerivedFields.cpp" "cauchy;cfv;geom;dnds")
if(DNDS_USE_CANTERA)
    set_property(TEST dnds_cauchy_derived_fields APPEND PROPERTY ENVIRONMENT
        "DNDS_MECH_PATH=${DNDS_CANTERA_DATA_DIR}" "CANTERA_DATA=${DNDS_CANTERA_DATA_DIR}")
    dnds_add_mpi_test(cauchy_equation_source "Cauchy/test_EquationSource.cpp" "cauchy;physics;cfv;geom;dnds")
    foreach(NP ${DNDS_TEST_NP_LIST})
        set_property(TEST dnds_cauchy_equation_source_np${NP} APPEND PROPERTY ENVIRONMENT
            "DNDS_MECH_PATH=${DNDS_CANTERA_DATA_DIR}" "CANTERA_DATA=${DNDS_CANTERA_DATA_DIR}")
    endforeach()
endif()
dnds_add_unit_test(cauchy_rigid_motion "Cauchy/test_RigidMotion.cpp" "cauchy;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_boundary_inputs "Cauchy/test_BoundaryInputs.cpp" "cauchy;cfv;geom;dnds" LOCAL_CASES_ONCE)
dnds_add_mpi_test(cauchy_wall_distance "Cauchy/test_WallDistanceSamples.cpp" "cauchy;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_rans_fv "Cauchy/test_RANSFiniteVolume.cpp" "cauchy;physics;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_static_overset "Cauchy/test_StaticOverset.cpp" "cauchy;cfv;geom;dnds")
target_sources(dnds_test_cauchy_static_overset PRIVATE Cauchy/MovingOversetCases.cpp)
dnds_add_mpi_test(cauchy_overset_physics "Cauchy/test_OversetPhysics.cpp" "cauchy;cfv;geom;dnds")
if(DNDS_COMMUNICATION_AUDIT)
    set_property(SOURCE Cauchy/test_Multidomain.cpp APPEND PROPERTY COMPILE_DEFINITIONS DNDS_COMMUNICATION_AUDIT=1)
endif()
dnds_add_mpi_test(cauchy_multidomain "Cauchy/test_Multidomain.cpp" "cauchy;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_migration "Cauchy/test_Migration.cpp" "cauchy;cfv;geom;dnds")
# Fixture-only exact predicates use CGAL's header-only Boost backend. Disable
# automatic GMP selection too: the CORE setting alone leaves that enabled when
# GMP/MPFR headers happen to exist, introducing an undeclared link dependency.
target_compile_definitions(dnds_test_cauchy_multidomain PRIVATE CGAL_CORE_USE_BOOST_BACKEND=1 CGAL_DISABLE_GMP=1)
dnds_add_mpi_test(cauchy_equation_dofs "Cauchy/test_EquationDofs.cpp" "cauchy;cfv;geom;dnds")
dnds_add_unit_test(cauchy_riemann "Cauchy/test_Riemann.cpp" "cauchy;cfv;geom;dnds")
dnds_add_unit_test(cauchy_riemann_legacy "Cauchy/test_RiemannLegacy.cpp" "cauchy;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_finite_volume "Cauchy/test_FiniteVolume.cpp" "cauchy;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_immersed_wall "Cauchy/test_ImmersedWall.cpp" "cauchy;physics;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_cartesian_rhs "Cauchy/test_CartesianTreeRHS.cpp" "cauchy;physics;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_cartesian_geometry "Cauchy/test_CartesianGeometry.cpp" "cauchy;cfv;geom;dnds")
target_sources(dnds_test_cauchy_cartesian_geometry PRIVATE Cauchy/CartesianTreePeriodicGeometryCases.cpp)
target_compile_definitions(dnds_test_cauchy_cartesian_geometry PRIVATE CGAL_CORE_USE_BOOST_BACKEND=1 CGAL_DISABLE_GMP=1)
target_sources(dnds_test_cauchy_cartesian_rhs PRIVATE
    Cauchy/CartesianTreeFixture.cpp Cauchy/CartesianTreeRHSCases.cpp Cauchy/CartesianTreeBoundaryCases.cpp
    Cauchy/CartesianTreeStateCases.cpp Cauchy/CartesianTreeNonlinearCases.cpp
    Cauchy/CartesianTreeJacobianOracle.cpp Cauchy/CartesianTreeJacobianFixture.cpp Cauchy/CartesianTreeJacobianCases.cpp
    Cauchy/CartesianTreeP1Fixture.cpp Cauchy/CartesianTreeP1Cases.cpp
    Cauchy/CartesianTreeModalOracle.cpp Cauchy/CartesianTreeModalFixture.cpp Cauchy/CartesianTreeModalCases.cpp
    Cauchy/CartesianTreeLimitedVRCases.cpp Cauchy/CartesianTreeMultigridCases.cpp
    Cauchy/CartesianTreeSourceCases.cpp
    Cauchy/CartesianTreeSourceTimeCases.cpp
    Cauchy/CartesianTreePeriodicCases.cpp
    Cauchy/CartesianTreeDomainCases.cpp Cauchy/CartesianTreeDomainAdvancedCases.cpp
    Cauchy/CartesianTreeOutputCases.cpp Cauchy/CartesianTreeMigrationCases.cpp
    Cauchy/CartesianTreePseudoTimeScaleCases.cpp Cauchy/CartesianTreeWallCases.cpp
    Cauchy/CartesianTreeRHSProfileCases.cpp Cauchy/CartesianTreeRANSCases.cpp
    CFV/CartesianPolynomialFixture.cpp)
target_compile_definitions(dnds_test_cauchy_cartesian_rhs PRIVATE CGAL_CORE_USE_BOOST_BACKEND=1 CGAL_DISABLE_GMP=1 DNDS_TEST_SOURCE_ROOT="${PROJECT_SOURCE_DIR}")
if(TEST dnds_cauchy_finite_volume_np2)
    # Exercise opt-in communication execution without weakening the remaining
    # FUNNELED test placements or relying on an MPI-vendor environment override.
    set_property(TEST dnds_cauchy_finite_volume_np2 APPEND PROPERTY ENVIRONMENT "DNDS_TEST_COMMUNICATION_WORKER=1")
endif()
dnds_add_mpi_test(cauchy_finite_volume_physics "Cauchy/test_FiniteVolumePhysics.cpp" "cauchy;cfv;geom;dnds")
target_compile_definitions(dnds_test_cauchy_finite_volume_physics PRIVATE DNDS_TEST_SOURCE_ROOT="${PROJECT_SOURCE_DIR}")
if(DNDS_USE_CANTERA)
    foreach(NP ${DNDS_TEST_NP_LIST})
        set_property(TEST dnds_cauchy_finite_volume_physics_np${NP} dnds_cauchy_overset_physics_np${NP} APPEND PROPERTY ENVIRONMENT
            "DNDS_MECH_PATH=${DNDS_CANTERA_DATA_DIR}" "CANTERA_DATA=${DNDS_CANTERA_DATA_DIR}")
    endforeach()
endif()
dnds_add_mpi_test(cauchy_limited_vr "Cauchy/test_LimitedVR.cpp" "cauchy;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_limited_vr_checkpoint "Cauchy/test_LimitedVRCheckpoint.cpp" "cauchy;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_foundation "Cauchy/test_Foundation.cpp" "cauchy;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_interface_iteration "Cauchy/test_InterfaceIteration.cpp" "cauchy;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_linear "Cauchy/test_LinearProblem.cpp" "cauchy;cfv;geom;dnds")
if(DNDS_USE_OMP AND DNDS_DIST_MT_USE_OMP)
    dnds_register_test(dnds_test_cauchy_linear dnds_cauchy_sgs_subpartitions_omp_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:dnds_test_cauchy_linear> "--test-case=SGS mesh subpartitions*" ${MPIEXEC_POSTFLAGS})
    set_tests_properties(dnds_cauchy_sgs_subpartitions_omp_np2 PROPERTIES
        PROCESSORS 4 TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=2;DNDS_DIST_OMP_NUM_THREADS=2")
endif()
dnds_add_mpi_test(cauchy_linear_solver "Cauchy/test_LinearSolver.cpp" "cauchy;cfv;geom;dnds")
dnds_register_test(dnds_test_cauchy_linear_solver dnds_cauchy_linear_solver_abort_np2
    COMMAND ${CMAKE_COMMAND}
        "-DTEST_COMMAND=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2;${MPIEXEC_PREFLAGS};$<TARGET_FILE:dnds_test_cauchy_linear_solver>;--test-case=Fixed-count final finite check*;${MPIEXEC_POSTFLAGS}"
        "-DEXPECTED_DIAGNOSTIC=nonfinite fixed-count linear correction"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/ExpectMPIFailure.cmake)
set_tests_properties(dnds_cauchy_linear_solver_abort_np2 PROPERTIES
    TIMEOUT 30 PROCESSORS 2 ENVIRONMENT "OMP_NUM_THREADS=1;DNDS_TEST_LINEAR_FATAL_LOCAL=1")
dnds_add_mpi_test(cauchy_nonlinear "Cauchy/test_NonlinearSolver.cpp" "cauchy;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_polynomial_multigrid "Cauchy/test_PolynomialMultigrid.cpp" "cauchy;cfv;geom;dnds")
add_executable(dnds_test_distributed_failure Cauchy/test_DistributedFailure.cpp)
target_include_directories(dnds_test_distributed_failure PRIVATE ${DNDS_EXTERNAL_INCLUDES} ${DNDS_INCLUDES})
target_link_libraries(dnds_test_distributed_failure PRIVATE cauchy cfv geom dnds ${DNDS_EXTERNAL_LIBS})
set_target_properties(dnds_test_distributed_failure PROPERTIES EXCLUDE_FROM_ALL ON)
foreach(NP ${DNDS_TEST_NP_LIST})
    if(NP GREATER 1)
        foreach(MODE factory transfer reducer-completion solver-checked-preflight solver-unchecked-preflight solver-worker)
            dnds_register_test(dnds_test_distributed_failure dnds_distributed_failure_${MODE}_np${NP}
                COMMAND ${CMAKE_COMMAND} "-DMPIEXEC=${MPIEXEC_EXECUTABLE}" "-DNP_FLAG=${MPIEXEC_NUMPROC_FLAG}"
                    "-DNP=${NP}" "-DMPI_FLAGS=${MPIEXEC_PREFLAGS}" "-DFIXTURE=$<TARGET_FILE:dnds_test_distributed_failure>"
                    "-DMODE=${MODE}" -P ${CMAKE_CURRENT_SOURCE_DIR}/Cauchy/ExpectDistributedFailure.cmake)
            set_tests_properties(dnds_distributed_failure_${MODE}_np${NP} PROPERTIES
                TIMEOUT 30 PROCESSORS ${NP} ENVIRONMENT "OMP_NUM_THREADS=1")
        endforeach()
    endif()
endforeach()
dnds_add_mpi_test(cauchy_implicit_domain "Cauchy/test_ImplicitDomain.cpp" "cauchy;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_checkpoint "Cauchy/test_Checkpoint.cpp" "cauchy;cfv;geom;dnds")
if(DNDS_USE_OMP AND DNDS_DIST_MT_USE_OMP AND TEST dnds_cauchy_checkpoint_np1)
    # Exercise boundary-only flux recording with a distributed worker team.
    set_property(TEST dnds_cauchy_checkpoint_np1 APPEND PROPERTY ENVIRONMENT
        "DNDS_DIST_OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
endif()
dnds_add_mpi_test(cauchy_control_and_boundary_flux "Cauchy/test_ControlAndBoundaryFlux.cpp" "cauchy;cfv;geom;dnds")
target_include_directories(dnds_test_cauchy_control_and_boundary_flux SYSTEM PRIVATE "${DNDS_EXTERNAL_INCLUDE_HTTPLIB}")
if(WIN32)
    target_link_libraries(dnds_test_cauchy_control_and_boundary_flux PRIVATE ws2_32)
endif()
if(DNDS_USE_CANTERA)
    foreach(NP ${DNDS_TEST_NP_LIST})
        set_property(TEST dnds_cauchy_checkpoint_np${NP} APPEND PROPERTY ENVIRONMENT
            "DNDS_MECH_PATH=${DNDS_CANTERA_DATA_DIR}" "CANTERA_DATA=${DNDS_CANTERA_DATA_DIR}")
    endforeach()
endif()
dnds_add_mpi_test(cauchy_physical_timestep "Cauchy/test_PhysicalTimeStep.cpp" "cauchy;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_viscous_flux "Cauchy/test_ViscousFlux.cpp" "cauchy;cfv;geom;dnds")
dnds_add_mpi_test(cauchy_auxiliary_preparation "Cauchy/test_AuxiliaryPreparation.cpp" "cauchy;cfv;geom;dnds")
target_compile_definitions(dnds_test_cauchy_checkpoint PRIVATE DNDS_TEST_SOURCE_ROOT="${PROJECT_SOURCE_DIR}")
dnds_add_mpi_test(cauchy_jacobian "Cauchy/test_Jacobian.cpp" "cauchy;cfv;geom;dnds" LOCAL_CASES_ONCE)
add_custom_target(cauchy_unit_tests)
if(Python_EXECUTABLE)
    add_dependencies(cauchy_unit_tests cauchy_solver)
    foreach(NP 1 2)
        dnds_register_test(cauchy_solver cauchy_frontend_np${NP}
            COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/Cauchy/frontend_smoke.py
                --exe $<TARGET_FILE:cauchy_solver> --source ${PROJECT_SOURCE_DIR}
                --mpi ${MPIEXEC_EXECUTABLE} --np ${NP})
        set_tests_properties(cauchy_frontend_np${NP} PROPERTIES TIMEOUT 240
            ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;OMPI_MCA_rmaps_base_oversubscribe=1")
    endforeach()
endif()
if(DNDS_USE_CANTERA)
    add_dependencies(cauchy_unit_tests dnds_test_cauchy_equation_source)
endif()
add_dependencies(cauchy_unit_tests dnds_test_cauchy_equation_dofs dnds_test_cauchy_finite_volume_physics)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_cartesian_rhs dnds_test_cauchy_cartesian_geometry dnds_test_cauchy_immersed_wall)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_wall_distance)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_rans_state dnds_test_cauchy_state_input dnds_test_cauchy_rans_reconstruction_reduced)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_rans_fv)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_interface_iteration)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_limited_vr dnds_test_cauchy_limited_vr_checkpoint)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_config dnds_test_cauchy_config_shared dnds_test_cauchy_progress_output dnds_test_cauchy_physics dnds_test_cauchy_derived_fields dnds_test_cauchy_riemann dnds_test_cauchy_riemann_legacy dnds_test_cauchy_finite_volume dnds_test_cauchy_foundation dnds_test_cauchy_linear dnds_test_cauchy_linear_solver dnds_test_cauchy_jacobian)
add_dependencies(all_unit_tests cauchy_unit_tests)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_nonlinear)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_polynomial_multigrid)
add_dependencies(cauchy_unit_tests dnds_test_distributed_failure)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_implicit_domain)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_checkpoint dnds_test_cauchy_control_and_boundary_flux)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_physical_timestep)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_rigid_motion)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_boundary_inputs)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_multidomain dnds_test_cauchy_static_overset dnds_test_cauchy_overset_physics)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_migration)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_viscous_flux)
add_dependencies(cauchy_unit_tests dnds_test_cauchy_auxiliary_preparation)
if(DNDS_UNSAFE_MATH_OPT)
    foreach(test_name IN ITEMS cauchy_physics cauchy_rans_state cauchy_equation_dofs cauchy_interface_iteration cauchy_finite_volume_physics)
        target_compile_definitions(dnds_test_${test_name} PRIVATE DNDS_TEST_UNSAFE_MATH_OPT)
    endforeach()
endif()
add_dependencies(dnds_unit_tests dnds_test_access_tracking)
add_dependencies(dnds_unit_tests dnds_test_runtime_engine)
add_dependencies(dnds_unit_tests dnds_test_runtime_row_builder)
add_dependencies(dnds_unit_tests dnds_test_runtime_array)
# Separate extension exercises sharing across pybind modules, not test-only
# methods embedded in the production Runtime binding. Build/install the normal
# Python modules first, then set PYTHONPATH to include this target's directory.
# Do not apply pybind11's host LTO/strip extras to the CUDA device-link object.
pybind11_add_module(runtime_array_bridge_test MODULE EXCLUDE_FROM_ALL NO_EXTRAS DNDS/RuntimeArrayBridge_bind.cpp)
target_include_directories(runtime_array_bridge_test PRIVATE ${DNDS_EXTERNAL_INCLUDES} ${DNDS_INCLUDES})
target_link_libraries(runtime_array_bridge_test PRIVATE dnds_shared ${DNDS_EXTERNAL_LIBS})
if(DNDS_USE_CUDA)
    add_executable(cfv_test_distributed_interface_sampling_cuda EXCLUDE_FROM_ALL CFV/test_DistributedInterfaceSamplingCUDA.cu)
    target_include_directories(cfv_test_distributed_interface_sampling_cuda PRIVATE ${DNDS_EXTERNAL_INCLUDE_DOCTEST} ${DNDS_EXTERNAL_INCLUDES} ${DNDS_INCLUDES})
    target_link_libraries(cfv_test_distributed_interface_sampling_cuda PRIVATE cfv geom dnds ${DNDS_EXTERNAL_LIBS})
    dnds_register_test(cfv_test_distributed_interface_sampling_cuda cfv_distributed_interface_sampling_cuda_np1 COMMAND $<TARGET_FILE:cfv_test_distributed_interface_sampling_cuda>)
    dnds_register_test(cfv_test_distributed_interface_sampling_cuda cfv_distributed_interface_sampling_cuda_np2 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
        ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py $<TARGET_FILE:cfv_test_distributed_interface_sampling_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(cfv_distributed_interface_sampling_cuda_np1 cfv_distributed_interface_sampling_cuda_np2 PROPERTIES TIMEOUT 180 ENVIRONMENT "OMP_NUM_THREADS=1")
    target_sources(runtime_array_bridge_test PRIVATE DNDS/RuntimeArrayBridge_CUDA.cu ../demos/MockStencil.cu)
endif()
set_target_properties(runtime_array_bridge_test PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
# The registered Python tests exercise this extension too. Building the full
# test target must make it available even in a fresh separate build directory.
add_dependencies(all_unit_tests runtime_array_bridge_test)
dnds_add_unit_test(config "DNDS/test_Config.cpp" "dnds")
dnds_add_unit_test(csv_log "DNDS/test_CsvLog.cpp" "dnds")
add_dependencies(dnds_unit_tests dnds_test_csv_log)
dnds_add_unit_test(hard_eigen "DNDS/test_HardEigen.cpp" "dnds")
add_dependencies(dnds_unit_tests dnds_test_hard_eigen)
dnds_add_mpi_test(object_contracts "DNDS/test_ObjectContracts.cpp" "dnds" LOCAL_CASES_ONCE)
target_sources(dnds_test_object_contracts PRIVATE DNDS/test_LocalChecks.cpp)

dnds_add_mpi_test(serializer "DNDS/test_Serializer.cpp" "dnds" LOCAL_CASES_ONCE)
dnds_add_mpi_test(mpi "DNDS/test_MPI.cpp" "dnds")
dnds_add_mpi_test(runtime_exchange "DNDS/test_RuntimeExchange.cpp" "dnds")
dnds_add_mpi_test(runtime_row_transfer "DNDS/test_RuntimeRowTransfer.cpp" "dnds")
if(Python_EXECUTABLE)
    dnds_register_test(dnds_test_runtime_row_transfer dnds_runtime_preflight_off_failure_np2
        COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/check_preflight_failfast.py
                --mpi ${MPIEXEC_EXECUTABLE} --exe $<TARGET_FILE:dnds_test_runtime_row_transfer>)
    set_tests_properties(dnds_runtime_preflight_off_failure_np2 PROPERTIES TIMEOUT 25
        PROCESSORS 2 ENVIRONMENT "OMP_NUM_THREADS=1;OMPI_MCA_rmaps_base_oversubscribe=1")
endif()
dnds_register_test(dnds_test_runtime_row_transfer dnds_runtime_row_transfer_abort_np2
    COMMAND ${CMAKE_COMMAND}
        "-DTEST_COMMAND=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2;${MPIEXEC_PREFLAGS};$<TARGET_FILE:dnds_test_runtime_row_transfer>;--test-abort-transfer-conflict;${MPIEXEC_POSTFLAGS}"
        "-DEXPECTED_DIAGNOSTIC=transfer access/stream preflight failed on a rank"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/ExpectMPIFailure.cmake)
set_tests_properties(dnds_runtime_row_transfer_abort_np2 PROPERTIES
    TIMEOUT 30 PROCESSORS 2 ENVIRONMENT "OMP_NUM_THREADS=1")
dnds_add_mpi_test(native_dof_algebra "DNDS/test_NativeDofAlgebra.cpp" "dnds" LOCAL_CASES_ONCE)
add_dependencies(dnds_unit_tests dnds_test_native_dof_algebra)
dnds_add_mpi_test(runtime_transient "DNDS/test_RuntimeTransient.cpp" "dnds")
dnds_add_mpi_test(sparse_batch_exchange "DNDS/test_SparseBatchExchange.cpp" "dnds")
dnds_add_mpi_test(id_row_transfer "DNDS/test_IdRowTransfer.cpp" "dnds")
add_dependencies(dnds_unit_tests dnds_test_id_row_transfer)
add_dependencies(dnds_unit_tests dnds_test_sparse_batch_exchange)
add_dependencies(dnds_unit_tests dnds_test_runtime_transient)
dnds_add_mpi_test(runtime_array_io "DNDS/test_RuntimeArrayIO.cpp" "dnds")
dnds_add_mpi_test(runtime_native_io "DNDS/test_RuntimeNativeIO.cpp" "dnds")
add_dependencies(dnds_unit_tests dnds_test_runtime_native_io)
add_dependencies(dnds_unit_tests dnds_test_runtime_row_transfer dnds_test_runtime_array_io)
dnds_add_mpi_test(array_transformer "DNDS/test_ArrayTransformer.cpp" "dnds")
dnds_add_mpi_test(array_derived "DNDS/test_ArrayDerived.cpp" "dnds")
dnds_add_mpi_test(array_dof "DNDS/test_ArrayDOF.cpp" "dnds")
dnds_add_mpi_test(index_mapping "DNDS/test_IndexMapping.cpp" "dnds")
dnds_add_mpi_test(permutation_transfer "DNDS/test_PermutationTransfer.cpp" "dnds")

if(DNDS_USE_CUDA)
    if(DNDS_USE_NCCL)
        add_executable(dnds_test_nccl_transfer EXCLUDE_FROM_ALL DNDS/test_NCCLTransfer.cu)
        target_include_directories(dnds_test_nccl_transfer PRIVATE ${DNDS_EXTERNAL_INCLUDE_DOCTEST} ${DNDS_EXTERNAL_INCLUDES} ${DNDS_INCLUDES})
        target_link_libraries(dnds_test_nccl_transfer PRIVATE dnds ${DNDS_EXTERNAL_LIBS})
        dnds_register_test(dnds_test_nccl_transfer dnds_nccl_transfer_np1 COMMAND $<TARGET_FILE:dnds_test_nccl_transfer>)
        dnds_register_test(dnds_test_nccl_transfer dnds_nccl_transfer_np2 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py $<TARGET_FILE:dnds_test_nccl_transfer> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(dnds_nccl_transfer_np1 dnds_nccl_transfer_np2 PROPERTIES TIMEOUT 180 ENVIRONMENT "OMP_NUM_THREADS=1")
        add_dependencies(dnds_unit_tests dnds_test_nccl_transfer)
    endif()
    add_executable(dnds_test_device_packing EXCLUDE_FROM_ALL DNDS/test_DevicePacking.cu)
    target_include_directories(dnds_test_device_packing PRIVATE ${DNDS_EXTERNAL_INCLUDE_DOCTEST} ${DNDS_EXTERNAL_INCLUDES} ${DNDS_INCLUDES})
    target_link_libraries(dnds_test_device_packing PRIVATE dnds ${DNDS_EXTERNAL_LIBS})
    dnds_register_test(dnds_test_device_packing dnds_device_packing_np1 COMMAND $<TARGET_FILE:dnds_test_device_packing>)
    dnds_register_test(dnds_test_device_packing dnds_device_packing_np2 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
        ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py $<TARGET_FILE:dnds_test_device_packing> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(dnds_device_packing_np1 dnds_device_packing_np2 PROPERTIES TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1")
    add_dependencies(dnds_unit_tests dnds_test_device_packing)
    dnds_add_unit_test(runtime_cuda "DNDS/test_Runtime_CUDA.cu" "dnds")
    dnds_add_unit_test(native_dof_algebra_cuda "DNDS/test_NativeDofAlgebra_CUDA.cu" "dnds")
    add_dependencies(dnds_unit_tests dnds_test_native_dof_algebra_cuda)
    dnds_add_unit_test(runtime_cuda_engine "DNDS/test_CUDAExecution.cu" "dnds")

    # Consolidated Cauchy CUDA test binaries (6 cohesive executables on non-default streams).
    dnds_add_unit_test(cauchy_point_physics_cuda "Cauchy/test_PointPhysics_CUDA.cu" "cauchy;physics;cfv;geom;dnds")
    target_sources(dnds_test_cauchy_point_physics_cuda PRIVATE
        Cauchy/test_CharacteristicsCUDA.cu
        Cauchy/test_AuxiliaryCUDA.cu
        Cauchy/test_GradientCUDA.cu
        Cauchy/test_SourceCUDA.cu
        Cauchy/test_PositivityCUDA.cu
        Cauchy/test_LimitedVRCUDA.cu)
    add_dependencies(cauchy_unit_tests dnds_test_cauchy_point_physics_cuda)

    dnds_add_unit_test(cauchy_rhs_cuda "Cauchy/test_RHSCUDA.cu" "cauchy;physics;cfv;geom;dnds")
    # Bound the duration of the two expensive Cartesian CUDA groups. Keep
    # complementary filters so new files run in the main group by default.
    set(_cartesian_physics "*CartesianTreeJacobianCases.cpp,*CartesianTreeRANSCases.cpp,*CartesianTreeRHSProfileCases.cpp")
    set(_cartesian_main_args "--source-file-exclude=${_cartesian_physics}")
    set(_cartesian_physics_args "--source-file=${_cartesian_physics}")
    dnds_add_unit_test(cauchy_cartesian_rhs_cuda "Cauchy/test_CartesianTreeRHS_CUDA.cu" "cauchy;physics;cfv;geom;dnds"
        TEST_ARGS "${_cartesian_main_args}")
    dnds_register_test(dnds_test_cauchy_cartesian_rhs_cuda dnds_cauchy_cartesian_rhs_cuda_physics
        COMMAND dnds_test_cauchy_cartesian_rhs_cuda "${_cartesian_physics_args}")
    _dnds_maybe_set_timeout(dnds_cauchy_cartesian_rhs_cuda_physics ${DNDS_TEST_TIMEOUT})
    set_tests_properties(dnds_cauchy_cartesian_rhs_cuda_physics PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
    target_sources(dnds_test_cauchy_cartesian_rhs_cuda PRIVATE
        Cauchy/CartesianTreeFixture.cpp Cauchy/CartesianTreeRHSCases.cpp Cauchy/CartesianTreeBoundaryCases.cpp
        Cauchy/CartesianTreeStateCases.cpp Cauchy/CartesianTreeNonlinearCases.cpp
        Cauchy/CartesianTreeJacobianOracle.cpp Cauchy/CartesianTreeJacobianFixture.cpp Cauchy/CartesianTreeJacobianCases.cpp
        Cauchy/CartesianTreeP1Fixture.cpp Cauchy/CartesianTreeP1Cases.cpp
        Cauchy/CartesianTreeModalOracle.cpp Cauchy/CartesianTreeModalFixture.cpp Cauchy/CartesianTreeModalCases.cpp
        Cauchy/CartesianTreeLimitedVRCases.cpp Cauchy/CartesianTreeMultigridCases.cpp
        Cauchy/CartesianTreeSourceCases.cpp
        Cauchy/CartesianTreeSourceTimeCases.cpp
        Cauchy/CartesianTreePeriodicCases.cpp
        Cauchy/CartesianTreeDomainCases.cpp Cauchy/CartesianTreeDomainAdvancedCases.cpp
        Cauchy/CartesianTreeOutputCases.cpp Cauchy/CartesianTreeMigrationCases.cpp
        Cauchy/CartesianTreePseudoTimeScaleCases.cpp Cauchy/CartesianTreeWallCases.cpp
        Cauchy/CartesianTreeRHSProfileCases.cpp Cauchy/CartesianTreeRANSCases.cpp
        CFV/CartesianPolynomialFixture.cpp
        Cauchy/CartesianTreeCUDAAdmission.cu Cauchy/CartesianTreeCellProjection.cu)
    target_compile_definitions(dnds_test_cauchy_cartesian_rhs_cuda PRIVATE CGAL_CORE_USE_BOOST_BACKEND=1 CGAL_DISABLE_GMP=1 DNDS_TEST_SOURCE_ROOT="${PROJECT_SOURCE_DIR}")
    if(DNDS_CAUCHY_CUDA_REDUCED_PRECISION)
        target_compile_definitions(dnds_test_cauchy_cartesian_rhs_cuda PRIVATE DNDS_CAUCHY_CUDA_REDUCED_PRECISION)
    endif()
    if(DNDS_USE_AMGX)
        target_sources(dnds_test_cauchy_cartesian_rhs_cuda PRIVATE Cauchy/CartesianTreeAMGCases.cpp)
        target_compile_definitions(dnds_test_cauchy_cartesian_rhs_cuda PRIVATE DNDS_USE_AMGX)
    else()
        # The optional reconstruction provider has a single-rank contract.
        foreach(_group IN ITEMS main physics)
            set(_test dnds_cauchy_cartesian_rhs_cuda_np2)
            if(_group STREQUAL "physics")
                set(_test dnds_cauchy_cartesian_rhs_cuda_physics_np2)
            endif()
            dnds_register_test(dnds_test_cauchy_cartesian_rhs_cuda ${_test}
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                    ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
                    $<TARGET_FILE:dnds_test_cauchy_cartesian_rhs_cuda> "${_cartesian_${_group}_args}" ${MPIEXEC_POSTFLAGS})
            set_tests_properties(${_test} PROPERTIES
                PROCESSORS 2 TIMEOUT 600 LABELS "cuda;cauchy;mpi" ENVIRONMENT "OMP_NUM_THREADS=1")
        endforeach()
    endif()
    add_dependencies(cauchy_unit_tests dnds_test_cauchy_cartesian_rhs_cuda)
    target_sources(dnds_test_cauchy_rhs_cuda PRIVATE
        Cauchy/test_RHSFacePackagesCUDA.cu
        Cauchy/test_StateCUDA.cu)
    add_dependencies(cauchy_unit_tests dnds_test_cauchy_rhs_cuda)

    dnds_add_unit_test(cauchy_linear_inverse_cuda "Cauchy/test_LinearInverseCUDA.cu" "cauchy;physics;cfv;geom;dnds")
    target_sources(dnds_test_cauchy_linear_inverse_cuda PRIVATE
        Cauchy/LinearInverseReference.cpp
        Cauchy/test_LinearBlockCUDA.cpp
        Cauchy/test_FrozenJacobianCUDA.cu)
    add_dependencies(cauchy_unit_tests dnds_test_cauchy_linear_inverse_cuda)

    dnds_add_unit_test(cauchy_linear_solver_cuda "Cauchy/test_LinearSolverCUDA.cu" "cauchy;physics;cfv;geom;dnds")
    add_dependencies(cauchy_unit_tests dnds_test_cauchy_linear_solver_cuda)
    if(DNDS_USE_NCCL)
        dnds_register_test(dnds_test_cauchy_linear_solver_cuda dnds_cauchy_reduction_backends_np2
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
                $<TARGET_FILE:dnds_test_cauchy_linear_solver_cuda> "--test-case=Numerical reductions on two GPUs*" ${MPIEXEC_POSTFLAGS})
    endif()
    if(DNDS_USE_AMGX)
        dnds_register_test(dnds_test_cauchy_linear_solver_cuda dnds_cauchy_amgx_local_upload_np2
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
                $<TARGET_FILE:dnds_test_cauchy_linear_solver_cuda> "--test-case=Rank-local AmgX upload*" ${MPIEXEC_POSTFLAGS})
    endif()
    dnds_register_test(dnds_test_cauchy_linear_solver_cuda dnds_cauchy_linear_solver_cuda_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
            $<TARGET_FILE:dnds_test_cauchy_linear_solver_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(dnds_cauchy_linear_solver_cuda dnds_cauchy_linear_solver_cuda_np2 PROPERTIES
        TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;DNDS_DIST_OMP_NUM_THREADS=1" LABELS "cuda;mpi")

    dnds_add_unit_test(cauchy_domain_cuda "Cauchy/test_DomainCUDA.cpp" "cauchy;physics;cfv;geom;dnds")
    target_sources(dnds_test_cauchy_domain_cuda PRIVATE Cauchy/test_TimeFASCUDA.cu)
    add_dependencies(cauchy_unit_tests dnds_test_cauchy_domain_cuda)
    dnds_register_test(dnds_test_cauchy_domain_cuda dnds_cauchy_domain_cuda_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
            $<TARGET_FILE:dnds_test_cauchy_domain_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(dnds_cauchy_domain_cuda dnds_cauchy_domain_cuda_np2 PROPERTIES
        TIMEOUT 600 ENVIRONMENT "OMP_NUM_THREADS=1;DNDS_DIST_OMP_NUM_THREADS=1" LABELS "cuda;mpi")

    dnds_add_unit_test(cauchy_spatial_schedule_cuda "Cauchy/test_SpatialScheduleCUDA.cu" "cauchy;physics;cfv;geom;dnds")
    target_sources(dnds_test_cauchy_spatial_schedule_cuda PRIVATE
        Cauchy/test_InterfaceCUDA.cu Cauchy/StaticCouplingCUDA.cpp)
    set_source_files_properties(Cauchy/StaticCouplingCUDA.cpp PROPERTIES
        COMPILE_DEFINITIONS "CGAL_CORE_USE_BOOST_BACKEND=1;CGAL_DISABLE_GMP=1")
    add_dependencies(cauchy_unit_tests dnds_test_cauchy_spatial_schedule_cuda)
    dnds_register_test(dnds_test_cauchy_spatial_schedule_cuda dnds_cauchy_spatial_schedule_cuda_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
            $<TARGET_FILE:dnds_test_cauchy_spatial_schedule_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(dnds_cauchy_spatial_schedule_cuda_np2 PROPERTIES
        TIMEOUT 300 ENVIRONMENT "OMP_NUM_THREADS=1;DNDS_DIST_OMP_NUM_THREADS=1" LABELS "cuda;mpi")

    set_tests_properties(dnds_runtime_cuda_engine PROPERTIES TIMEOUT 60)
    add_dependencies(dnds_unit_tests dnds_test_runtime_cuda_engine)
    add_dependencies(dnds_unit_tests dnds_test_runtime_cuda)
    if(DNDS_USE_AMGX)
        dnds_add_unit_test(amgx_preconditioner "DNDS/test_AmgXPreconditioner.cpp" "dnds")
        add_dependencies(dnds_unit_tests dnds_test_amgx_preconditioner)
    endif()
    dnds_add_unit_test(array_dof_cuda "DNDS/test_ArrayDOF_CUDA.cu" "dnds")
    add_dependencies(dnds_unit_tests dnds_test_array_dof_cuda)
endif()

set(DNDS_TEST_TARGETS
    dnds_test_runtime
    dnds_test_runtime_exchange
    dnds_test_array
    dnds_test_config
    dnds_test_object_contracts
    dnds_test_serializer
    dnds_test_mpi
    dnds_test_array_transformer
    dnds_test_array_derived
    dnds_test_array_dof
    dnds_test_index_mapping
    dnds_test_permutation_transfer
)
foreach(T ${DNDS_TEST_TARGETS})
    add_dependencies(dnds_unit_tests ${T})
endforeach()

# ===================================================================
# Geom tests
# ===================================================================
geom_add_unit_test(elements "Geom/test_Elements.cpp" "geom;dnds")
geom_add_unit_test(p1_geometry_queries "Geom/test_P1GeometryQueries.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_p1_geometry_queries)
geom_add_unit_test(p1_boundary_queries "Geom/test_P1BoundaryQueries.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_p1_boundary_queries)
geom_add_unit_test(analytic_size_field "Geom/test_AnalyticSizeField.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_analytic_size_field)
geom_add_mpi_test(distributed_wall_search "Geom/test_DistributedWallSearch.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_distributed_wall_search)
geom_add_mpi_test(boundary_cgns "Geom/test_BoundaryCGNS.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_boundary_cgns)
geom_add_mpi_test(prepared_boundary_queries "Geom/test_PreparedBoundaryQueries.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_prepared_boundary_queries)
geom_add_mpi_test(prepared_cartesian_wall "Geom/test_PreparedCartesianWall.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_prepared_cartesian_wall)
geom_add_mpi_test(prepared_wall_sizing "Geom/test_PreparedWallSizing.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_prepared_wall_sizing)
geom_add_mpi_test(cartesian_solid "Geom/test_CartesianSolid.cpp" "geom;dnds")
geom_add_mpi_test(cartesian_solid_snapshot "Geom/test_CartesianSolidSnapshot.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_cartesian_solid_snapshot)
add_dependencies(geom_unit_tests geom_test_cartesian_solid)
geom_add_mpi_test(foreground_snapshot "Geom/test_ForegroundSnapshot.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_foreground_snapshot)
geom_add_mpi_test(tree_overset_assembly "Geom/test_TreeOversetAssembly.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_tree_overset_assembly)
geom_add_mpi_test(tree_overset_partition "Geom/test_TreeOversetPartition.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_tree_overset_partition)
geom_add_unit_test(dyadic_tree "Geom/test_DyadicTree.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_dyadic_tree)
geom_add_mpi_test(distributed_dyadic_tree "Geom/test_DistributedDyadicTree.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_distributed_dyadic_tree)
geom_add_mpi_test(tree_predicate_queries "Geom/test_TreePredicateQueries.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_tree_predicate_queries)
geom_add_mpi_test(cartesian_tree_mesh "Geom/test_CartesianTreeMesh.cpp" "geom;dnds")
target_sources(geom_test_cartesian_tree_mesh PRIVATE Geom/test_CartesianClosure.cpp Geom/test_CartesianTransition.cpp Geom/test_CartesianPlacement.cpp Geom/test_CartesianPeriodic.cpp)
add_dependencies(geom_unit_tests geom_test_cartesian_tree_mesh)
geom_add_mpi_test(cartesian_solid_placement "Geom/test_CartesianSolidPlacement.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_cartesian_solid_placement)
if(DNDS_USE_CUDA)
    geom_add_unit_test(cartesian_solid_placement_cuda "Geom/test_CartesianSolidPlacement_CUDA.cu" "geom;dnds")
    add_dependencies(geom_unit_tests geom_test_cartesian_solid_placement_cuda)
    set_tests_properties(geom_cartesian_solid_placement_cuda PROPERTIES LABELS "cuda;geom")
    dnds_register_test(geom_test_cartesian_solid_placement_cuda geom_cartesian_solid_placement_cuda_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
            $<TARGET_FILE:geom_test_cartesian_solid_placement_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(geom_cartesian_solid_placement_cuda_np2 PROPERTIES
        PROCESSORS 2 TIMEOUT 180 LABELS "cuda;geom;mpi" ENVIRONMENT "OMP_NUM_THREADS=1")
    geom_add_unit_test(cartesian_tree_mesh_cuda "Geom/test_CartesianTreeMesh_CUDA.cu" "geom;dnds")
    target_sources(geom_test_cartesian_tree_mesh_cuda PRIVATE Geom/test_CartesianPeriodic_CUDA.cu)
    add_dependencies(geom_unit_tests geom_test_cartesian_tree_mesh_cuda)
    set_tests_properties(geom_cartesian_tree_mesh_cuda PROPERTIES LABELS "cuda;geom")
    dnds_register_test(geom_test_cartesian_tree_mesh_cuda geom_cartesian_tree_mesh_cuda_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
            $<TARGET_FILE:geom_test_cartesian_tree_mesh_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(geom_cartesian_tree_mesh_cuda_np2 PROPERTIES
        PROCESSORS 2 TIMEOUT 180 LABELS "cuda;geom;mpi" ENVIRONMENT "OMP_NUM_THREADS=1")
endif()
geom_add_mpi_test(material_sizing "Geom/test_MaterialSizing.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_material_sizing)
geom_add_mpi_test(distributed_size_field "Geom/test_DistributedSizeField.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_distributed_size_field)
geom_add_unit_test(bounding_box_tree "Geom/test_BoundingBoxTree.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_bounding_box_tree)
geom_add_unit_test(quadrature "Geom/test_Quadrature.cpp" "geom;dnds")
target_sources(geom_test_quadrature PRIVATE Geom/test_QuadratureCachePeer.cpp Geom/test_LocalPerformance.cpp)
geom_add_mpi_test(mesh_pipeline "Geom/test_MeshPipeline.cpp" "geom;dnds")
geom_add_mpi_test(boundary_interface "Geom/test_BoundaryInterface.cpp" "geom;dnds")
geom_add_mpi_test(surface_point_map "Geom/test_SurfacePointMap.cpp" "geom;dnds" LOCAL_CASES_ONCE)
add_dependencies(geom_unit_tests geom_test_surface_point_map)
geom_add_mpi_test(entity_work_partition "Geom/test_EntityWorkPartition.cpp" "geom;dnds")
geom_add_mpi_test(mesh_locality_ordering "Geom/test_MeshLocalityOrdering.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_mesh_locality_ordering)
geom_add_mpi_test(distributed_boundary_interface "Geom/test_DistributedBoundaryInterface.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_distributed_boundary_interface)
add_dependencies(geom_unit_tests geom_test_entity_work_partition)
add_dependencies(geom_unit_tests geom_test_boundary_interface)
geom_add_mpi_test(mesh_distributed_read "Geom/test_MeshDistributedRead.cpp" "geom;dnds")
geom_add_mpi_test(mesh_connectivity "Geom/test_MeshConnectivity.cpp" "geom;dnds")
geom_add_mpi_test(mesh_connectivity_ghost "Geom/test_MeshConnectivity_Ghost.cpp" "geom;dnds" LOCAL_CASES_ONCE)
geom_add_mpi_test(mesh_connectivity_interpolate "Geom/test_MeshConnectivity_Interpolate.cpp" "geom;dnds")
geom_add_mpi_test(mesh_reorder "Geom/test_MeshReorder.cpp" "geom;dnds")
geom_add_unit_test(mesh_cgns_multizone "Geom/test_MeshCGNSMultiZone.cpp" "geom;dnds")
set_property(TEST geom_mesh_cgns_multizone APPEND PROPERTY ENVIRONMENT "DNDS_EXTERNAL_LIB_CGNS=${DNDS_EXTERNAL_LIB_CGNS}")
geom_add_mpi_test(mesh_facade "Geom/test_MeshFacade.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_mesh_facade)
geom_add_mpi_test(mesh_facade_pipeline "Geom/test_MeshFacadePipeline.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_mesh_facade_pipeline)
geom_add_mpi_test(mesh_facade_overlap "Geom/test_MeshFacadeOverlap.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_mesh_facade_overlap)
geom_add_mpi_test(mesh_preflight "Geom/test_MeshPreflight.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_mesh_preflight)

# Consolidated Geom Native MPI test binaries (9 cohesive executables with LOCAL_CASES_ONCE).
geom_add_mpi_test(native_construction "Geom/test_NativeMeshConstruction.cpp" "geom;dnds" LOCAL_CASES_ONCE)
target_sources(geom_test_native_construction PRIVATE
    Geom/test_NativeMeshBuilder.cpp
    Geom/test_NativeMeshSnapshot.cpp
    Geom/test_NativeMeshAssertions.cpp)
add_dependencies(geom_unit_tests geom_test_native_construction)

geom_add_mpi_test(native_connectivity "Geom/test_NativeConnectivity.cpp" "geom;dnds" LOCAL_CASES_ONCE)
target_sources(geom_test_native_connectivity PRIVATE
    Geom/test_NativeRelationConversion.cpp
    Geom/test_NativeRelationRegistry.cpp
    Geom/test_NativeMeshScenarios.cpp)
add_dependencies(geom_unit_tests geom_test_native_connectivity)

geom_add_mpi_test(native_topology "Geom/test_NativeMeshTopology.cpp" "geom;dnds" LOCAL_CASES_ONCE)
add_dependencies(geom_unit_tests geom_test_native_topology)

geom_add_mpi_test(native_transition "Geom/test_NativeMeshTransition.cpp" "geom;dnds" LOCAL_CASES_ONCE)
target_sources(geom_test_native_transition PRIVATE
    Geom/test_NativeTransitionRebuild.cpp
    Geom/test_NativeMeshLocalReorder.cpp)
add_dependencies(geom_unit_tests geom_test_native_transition)

geom_add_mpi_test(native_preparation "Geom/test_NativeMeshPreparation.cpp" "geom;dnds" LOCAL_CASES_ONCE)
target_sources(geom_test_native_preparation PRIVATE
    Geom/test_NativeMeshPartitionGraph.cpp
    Geom/test_NativeMeshCaches.cpp)
add_dependencies(geom_unit_tests geom_test_native_preparation)

geom_add_mpi_test(native_periodic "Geom/test_NativeMeshPeriodic.cpp" "geom;dnds" LOCAL_CASES_ONCE)
target_sources(geom_test_native_periodic PRIVATE
    Geom/test_NativeMeshPeriodicImport.cpp)
add_dependencies(geom_unit_tests geom_test_native_periodic)

geom_add_mpi_test(native_refinement "Geom/test_NativeMeshRefinement.cpp" "geom;dnds" LOCAL_CASES_ONCE)
target_sources(geom_test_native_refinement PRIVATE
    Geom/test_NativeMeshExtraction.cpp)
add_dependencies(geom_unit_tests geom_test_native_refinement)

geom_add_mpi_test(native_geometry "Geom/test_NativeMeshSmoothing.cpp" "geom;dnds" LOCAL_CASES_ONCE)
target_sources(geom_test_native_geometry PRIVATE
    Geom/test_NativeMeshWallDist.cpp)
add_dependencies(geom_unit_tests geom_test_native_geometry)

geom_add_mpi_test(native_io "Geom/test_NativeMeshArchive.cpp" "geom;dnds" LOCAL_CASES_ONCE)
target_sources(geom_test_native_io PRIVATE
    Geom/test_NativeMeshLegacyArchive.cpp
    Geom/test_NativeMeshCGNS.cpp
    Geom/test_NativeMeshOpenFOAM.cpp
    Geom/test_NativeMeshSerialOutput.cpp)
add_dependencies(geom_unit_tests geom_test_native_io)

geom_add_mpi_test(mesh_edit "Geom/test_MeshEdit.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_mesh_edit)
geom_add_mpi_test(mesh_transition "Geom/test_MeshTransition.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_mesh_transition)
geom_add_mpi_test(mesh_mutation "Geom/test_MeshMutation.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_mesh_mutation)
geom_add_mpi_test(mesh_geometry_edit "Geom/test_MeshGeometryEdit.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_mesh_geometry_edit)
geom_add_mpi_test(mesh_current_output "Geom/test_MeshCurrentOutput.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_mesh_current_output)
geom_add_mpi_test(mesh_field_checkpoint "Geom/test_MeshFieldCheckpoint.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_mesh_field_checkpoint)
geom_add_mpi_test(mesh_entity_field "Geom/test_MeshEntityField.cpp" "geom;dnds")
add_dependencies(geom_unit_tests geom_test_mesh_entity_field)
if(DNDS_USE_CUDA)
    geom_add_unit_test(mesh_facade_cuda "Geom/test_MeshFacade_CUDA.cu" "geom;dnds")
    target_sources(geom_test_mesh_facade_cuda PRIVATE Geom/MeshViewKernel.cu)
    add_dependencies(geom_unit_tests geom_test_mesh_facade_cuda)
    add_executable(geom_test_mesh_facade_overlap_cuda EXCLUDE_FROM_ALL Geom/test_MeshFacadeOverlap_CUDA.cu)
    target_include_directories(geom_test_mesh_facade_overlap_cuda PRIVATE
        ${DNDS_EXTERNAL_INCLUDE_DOCTEST} ${DNDS_EXTERNAL_INCLUDES} ${DNDS_INCLUDES})
    target_link_libraries(geom_test_mesh_facade_overlap_cuda PRIVATE geom dnds ${DNDS_EXTERNAL_LIBS})
    target_sources(geom_test_mesh_facade_overlap_cuda PRIVATE Geom/MeshFacadeOverlapKernel.cu)
    dnds_register_test(geom_test_mesh_facade_overlap_cuda geom_mesh_facade_overlap_cuda_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
            $<TARGET_FILE:geom_test_mesh_facade_overlap_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(geom_mesh_facade_overlap_cuda_np2 PROPERTIES
        PROCESSORS 2 TIMEOUT 180 ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
    add_dependencies(geom_unit_tests geom_test_mesh_facade_overlap_cuda)
    add_executable(geom_test_mesh_entity_field_cuda EXCLUDE_FROM_ALL Geom/test_MeshEntityField_CUDA.cu)
    target_include_directories(geom_test_mesh_entity_field_cuda PRIVATE
        ${DNDS_EXTERNAL_INCLUDE_DOCTEST} ${DNDS_EXTERNAL_INCLUDES} ${DNDS_INCLUDES})
    target_link_libraries(geom_test_mesh_entity_field_cuda PRIVATE geom dnds ${DNDS_EXTERNAL_LIBS})
    dnds_register_test(geom_test_mesh_entity_field_cuda geom_mesh_entity_field_cuda_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
            $<TARGET_FILE:geom_test_mesh_entity_field_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(geom_mesh_entity_field_cuda_np2 PROPERTIES
        PROCESSORS 2 TIMEOUT 180 ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
    add_dependencies(geom_unit_tests geom_test_mesh_entity_field_cuda)
endif()

set(GEOM_TEST_TARGETS
    geom_test_elements
    geom_test_quadrature
    geom_test_mesh_pipeline
    geom_test_mesh_distributed_read
    geom_test_mesh_connectivity
    geom_test_mesh_connectivity_ghost
    geom_test_mesh_connectivity_interpolate
    geom_test_mesh_reorder
    geom_test_mesh_cgns_multizone
)
foreach(T ${GEOM_TEST_TARGETS})
    add_dependencies(geom_unit_tests ${T})
endforeach()

# ===================================================================
# CFV tests
# ===================================================================

# --- helper: add a serial unit test executable (CFV) ---
function(cfv_add_unit_test TEST_NAME SRC_FILE LIBS)
    set(TARGET_NAME "cfv_test_${TEST_NAME}")
    add_executable(${TARGET_NAME} ${SRC_FILE})
    set_property(GLOBAL APPEND PROPERTY DNDS_CPP_TEST_TARGETS ${TARGET_NAME})
    target_include_directories(${TARGET_NAME} PRIVATE
        ${DNDS_EXTERNAL_INCLUDE_DOCTEST}
        ${DNDS_EXTERNAL_INCLUDES}
        ${DNDS_INCLUDES})
    target_link_libraries(${TARGET_NAME} PRIVATE ${LIBS} ${DNDS_EXTERNAL_LIBS})
    if(DNDS_USE_CCACHE)
        set_property(TARGET ${TARGET_NAME} PROPERTY CXX_COMPILER_LAUNCHER ${DNDS_CCACHE_EXEC})
    endif()
    set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        EXCLUDE_FROM_ALL ON)
    dnds_register_test(${TARGET_NAME} cfv_${TEST_NAME} COMMAND ${TARGET_NAME})
    _dnds_maybe_set_timeout(cfv_${TEST_NAME} ${DNDS_TEST_TIMEOUT})
    set_tests_properties(cfv_${TEST_NAME} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
endfunction()

# --- helper: add an MPI unit test executable (CFV) ---
# MPI tests run all TEST_CASEs together per NP value (avoids mpirun overhead per test case).
function(cfv_add_mpi_test TEST_NAME SRC_FILE LIBS)
    set(TARGET_NAME "cfv_test_${TEST_NAME}")
    add_executable(${TARGET_NAME} ${SRC_FILE})
    set_property(GLOBAL APPEND PROPERTY DNDS_CPP_TEST_TARGETS ${TARGET_NAME})
    target_include_directories(${TARGET_NAME} PRIVATE
        ${DNDS_EXTERNAL_INCLUDE_DOCTEST}
        ${DNDS_EXTERNAL_INCLUDES}
        ${DNDS_INCLUDES})
    target_link_libraries(${TARGET_NAME} PRIVATE ${LIBS} ${DNDS_EXTERNAL_LIBS})
    if(DNDS_USE_CCACHE)
        set_property(TARGET ${TARGET_NAME} PROPERTY CXX_COMPILER_LAUNCHER ${DNDS_CCACHE_EXEC})
    endif()
    set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        EXCLUDE_FROM_ALL ON)
    foreach(NP ${DNDS_TEST_NP_LIST})
        _dnds_np_timeout(${NP} _TIMEOUT)
        dnds_register_test(${TARGET_NAME} cfv_${TEST_NAME}_np${NP}
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${NP}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${TARGET_NAME}> ${MPIEXEC_POSTFLAGS} ${ARGN})
        _dnds_maybe_set_timeout(cfv_${TEST_NAME}_np${NP} ${_TIMEOUT})
        set_tests_properties(cfv_${TEST_NAME}_np${NP} PROPERTIES
            PROCESSORS ${NP}
            ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
    endforeach()
endfunction()

add_custom_target(cfv_unit_tests)
if(DNDS_USE_CUDA)
    add_dependencies(cfv_unit_tests cfv_test_distributed_interface_sampling_cuda)
endif()
add_dependencies(all_unit_tests cfv_unit_tests)

cfv_add_mpi_test(reconstruction "CFV/test_Reconstruction.cpp" "cfv;geom;dnds")
cfv_add_mpi_test(fv_facility "CFV/test_FVFacility.cpp" "cfv;geom;dnds")
cfv_add_mpi_test(distributed_interface_sampling "CFV/test_DistributedInterfaceSampling.cpp" "cfv;geom;dnds")
cfv_add_mpi_test(reconstruction_overlap "CFV/test_ReconstructionOverlap.cpp" "cfv;geom;dnds")
# Keep the rank-coverage lane single-threaded even when the runner uses a
# distributed OpenMP team for the rest of the suite.
foreach(NP ${DNDS_TEST_NP_LIST})
    set_property(TEST cfv_reconstruction_overlap_np${NP} APPEND PROPERTY
        ENVIRONMENT "DNDS_DIST_OMP_NUM_THREADS=1")
endforeach()
if(DNDS_USE_OMP AND DNDS_DIST_MT_USE_OMP)
    dnds_register_test(cfv_test_reconstruction_overlap cfv_reconstruction_overlap_omp2_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:cfv_test_reconstruction_overlap> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(cfv_reconstruction_overlap_omp2_np2 PROPERTIES
        TIMEOUT 180 PROCESSORS 4
        ENVIRONMENT "OMP_NUM_THREADS=2;DNDS_DIST_OMP_NUM_THREADS=2")
endif()
cfv_add_mpi_test(gradient_plan "CFV/test_GradientPlan.cpp" "cfv;geom;dnds")
cfv_add_mpi_test(limited_vr "CFV/test_LimitedVR.cpp" "cfv;geom;dnds")
cfv_add_mpi_test(fv_completion "CFV/test_FVCompletion.cpp" "cfv;geom;dnds")
cfv_add_mpi_test(parent_range_transfer "CFV/test_ParentRangeTransfer.cpp" "cfv;geom;dnds")
cfv_add_mpi_test(immersed_extension "CFV/test_ImmersedExtension.cpp" "cfv;geom;dnds")
target_sources(cfv_test_immersed_extension PRIVATE CFV/ImmersedRowCases.cpp)
cfv_add_mpi_test(cell_average_transfer "CFV/test_CellAverageTransfer.cpp" "cfv;geom;dnds")
add_dependencies(cfv_unit_tests cfv_test_parent_range_transfer cfv_test_cell_average_transfer cfv_test_immersed_extension)
target_sources(cfv_test_fv_completion PRIVATE CFV/test_ReconstructionCapabilities.cpp)
add_dependencies(cfv_unit_tests cfv_test_fv_completion)
add_dependencies(cfv_unit_tests cfv_test_gradient_plan)
add_dependencies(cfv_unit_tests cfv_test_limited_vr)
add_dependencies(cfv_unit_tests cfv_test_reconstruction_overlap)
add_dependencies(cfv_unit_tests cfv_test_distributed_interface_sampling)
cfv_add_unit_test(limiters "CFV/test_Limiters.cpp" "cfv;geom;dnds")
cfv_add_unit_test(reconstruction_math "CFV/test_ReconstructionMath.cpp" "dnds")
target_sources(cfv_test_reconstruction_math PRIVATE CFV/test_SmallFilteredInverse.cpp CFV/SmallFilteredInverseFixture.cpp)
add_dependencies(cfv_unit_tests cfv_test_reconstruction_math)
cfv_add_unit_test(cartesian_taylor_basis "CFV/test_CartesianTaylorBasis.cpp" "cfv;geom;dnds")
add_dependencies(cfv_unit_tests cfv_test_cartesian_taylor_basis)
cfv_add_unit_test(quadrature_layout "CFV/test_QuadratureLayout.cpp" "dnds")
add_dependencies(cfv_unit_tests cfv_test_quadrature_layout)
cfv_add_unit_test(cartesian_stencil_template "CFV/test_CartesianStencilTemplate.cpp" "cfv;geom;dnds")
add_dependencies(cfv_unit_tests cfv_test_cartesian_stencil_template)
cfv_add_mpi_test(cartesian_finite_volume "CFV/test_CartesianFiniteVolume.cpp" "cfv;geom;dnds")
add_dependencies(cfv_unit_tests cfv_test_cartesian_finite_volume)
cfv_add_mpi_test(cartesian_reconstruction "CFV/test_CartesianReconstruction.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_reconstruction PRIVATE CFV/CartesianReconstructionFixture.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_reconstruction)
cfv_add_mpi_test(cartesian_polynomial "CFV/test_CartesianPolynomial.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_polynomial PRIVATE CFV/CartesianPolynomialFixture.cpp CFV/test_CartesianPolynomialSampling.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_polynomial)
cfv_add_mpi_test(cartesian_secondary "CFV/test_CartesianSecondary.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_secondary PRIVATE CFV/CartesianPolynomialFixture.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_secondary)
cfv_add_mpi_test(cartesian_wbap "CFV/test_CartesianWBAP.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_wbap PRIVATE CFV/CartesianPolynomialFixture.cpp CFV/CartesianWBAPFixture.cpp CFV/CartesianWBAPCases.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_wbap)
cfv_add_mpi_test(cartesian_linear "CFV/test_CartesianLinear.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_linear PRIVATE CFV/CartesianPolynomialFixture.cpp CFV/CartesianLinearCases.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_linear)
cfv_add_mpi_test(cartesian_bank_capabilities "CFV/test_CartesianBankCapabilities.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_bank_capabilities PRIVATE CFV/CartesianPolynomialFixture.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_bank_capabilities)
cfv_add_mpi_test(cartesian_sor "CFV/test_CartesianSOR.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_sor PRIVATE CFV/CartesianPolynomialFixture.cpp CFV/CartesianSORCases.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_sor)
cfv_add_mpi_test(cartesian_limited_sweep "CFV/test_CartesianLimitedSweep.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_limited_sweep PRIVATE CFV/CartesianPolynomialFixture.cpp CFV/CartesianLimitedSweepCases.cpp CFV/CartesianSweepStorageCases.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_limited_sweep)
cfv_add_mpi_test(cartesian_lvr_scalar "CFV/test_CartesianLVRScalar.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_lvr_scalar PRIVATE CFV/CartesianLVRScalarCases.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_lvr_scalar)
cfv_add_mpi_test(cartesian_gradient "CFV/test_CartesianGradient.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_gradient PRIVATE CFV/CartesianGradientFixture.cpp CFV/CartesianGradientCases.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_gradient)
cfv_add_mpi_test(cartesian_solid_numerics "CFV/test_CartesianSolidNumerics.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_solid_numerics PRIVATE
    CFV/CartesianSolidNumericsFixture.cpp CFV/CartesianSolidGradientCases.cpp CFV/CartesianSolidReconstructionCases.cpp CFV/CartesianSolidPairedCases.cpp
    CFV/CartesianGradientFixture.cpp CFV/CartesianPolynomialFixture.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_solid_numerics)
cfv_add_mpi_test(cartesian_functionals "CFV/test_CartesianFunctionals.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_functionals PRIVATE
    CFV/CartesianFunctionalFixture.cpp CFV/CartesianFunctionalCases.cpp CFV/CartesianFunctionalPairedCases.cpp
    CFV/CartesianPeriodicNumerics.cpp CFV/CartesianPeriodicCases.cpp CFV/CartesianPeriodicPairedCases.cpp
    CFV/CartesianReconstructionAMGFixture.cpp CFV/CartesianReconstructionAMGExportCases.cpp
    CFV/CartesianSolidNumericsFixture.cpp CFV/CartesianGradientFixture.cpp CFV/CartesianPolynomialFixture.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_functionals)
cfv_add_mpi_test(cartesian_volume "CFV/test_CartesianVolume.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_volume PRIVATE CFV/CartesianPolynomialFixture.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_volume)
cfv_add_mpi_test(cartesian_radial "CFV/test_CartesianRadial.cpp" "cfv;geom;dnds")
target_sources(cfv_test_cartesian_radial PRIVATE CFV/CartesianRadialCases.cpp)
add_dependencies(cfv_unit_tests cfv_test_cartesian_radial)
foreach(NP ${DNDS_TEST_NP_LIST})
    set_tests_properties(cfv_cartesian_sor_np${NP} cfv_cartesian_limited_sweep_np${NP} cfv_cartesian_lvr_scalar_np${NP} cfv_cartesian_gradient_np${NP} cfv_cartesian_solid_numerics_np${NP} cfv_cartesian_functionals_np${NP} cfv_cartesian_volume_np${NP} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=2;DNDS_DIST_OMP_NUM_THREADS=2")
endforeach()
dnds_register_test(cfv_test_cartesian_sor cfv_cartesian_sor_serial_np2
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:cfv_test_cartesian_sor> ${MPIEXEC_POSTFLAGS})
set_tests_properties(cfv_cartesian_sor_serial_np2 PROPERTIES
    PROCESSORS 2 TIMEOUT 600 LABELS "cpp;cfv;mpi" ENVIRONMENT "OMP_NUM_THREADS=1;DNDS_DIST_OMP_NUM_THREADS=1")
dnds_register_test(cfv_test_fv_completion cfv_fv_completion_omp2_np2
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:cfv_test_fv_completion> ${MPIEXEC_POSTFLAGS})
set_tests_properties(cfv_fv_completion_omp2_np2 PROPERTIES
    PROCESSORS 2 TIMEOUT 600 LABELS "cpp;cfv;mpi" ENVIRONMENT "OMP_NUM_THREADS=2;DNDS_DIST_OMP_NUM_THREADS=2")
if(DNDS_USE_CUDA)
    cfv_add_unit_test(quadrature_layout_cuda "CFV/test_QuadratureLayout_CUDA.cu" "dnds")
    add_dependencies(cfv_unit_tests cfv_test_quadrature_layout_cuda)
    set_tests_properties(cfv_quadrature_layout_cuda PROPERTIES LABELS "cuda;cfv")
    cfv_add_unit_test(cartesian_taylor_basis_cuda "CFV/test_CartesianTaylorBasis_CUDA.cu" "cfv;geom;dnds")
    target_sources(cfv_test_cartesian_taylor_basis_cuda PRIVATE CFV/test_SmallFilteredInverse_CUDA.cu CFV/SmallFilteredInverseFixture.cpp)
    add_dependencies(cfv_unit_tests cfv_test_cartesian_taylor_basis_cuda)
    set_tests_properties(cfv_cartesian_taylor_basis_cuda PROPERTIES LABELS "cuda;cfv")
endif()
cfv_add_mpi_test(reconstruction3d "CFV/test_Reconstruction3D.cpp" "cfv;geom;dnds" "--test-suite=integration")
# The same binary has a generated 64-cell contract fixture. Keep this routine
# registration separate from the unchanged 32^3 numerical integration fixture.
foreach(NP ${DNDS_TEST_NP_LIST})
    dnds_register_test(cfv_test_reconstruction3d cfv_reconstruction3d_contract_np${NP}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${NP}
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:cfv_test_reconstruction3d>
                ${MPIEXEC_POSTFLAGS} --test-suite-exclude=integration)
    _dnds_np_timeout(${NP} _TIMEOUT)
    _dnds_maybe_set_timeout(cfv_reconstruction3d_contract_np${NP} ${_TIMEOUT})
    set_tests_properties(cfv_reconstruction3d_contract_np${NP} PROPERTIES
        PROCESSORS ${NP} ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
endforeach()


set(CFV_TEST_TARGETS
    cfv_test_fv_facility
    cfv_test_reconstruction
    cfv_test_limiters
    cfv_test_reconstruction3d
)

# --- CUDA CFV tests ---
if(DNDS_USE_CUDA)
    # helper: add a CUDA MPI test executable for CFV
    function(cfv_add_cuda_mpi_test TEST_NAME SRC_FILE LIBS)
        set(TARGET_NAME "cfv_test_${TEST_NAME}")
        add_executable(${TARGET_NAME} ${SRC_FILE})
        set_property(GLOBAL APPEND PROPERTY DNDS_CPP_TEST_TARGETS ${TARGET_NAME})
        target_include_directories(${TARGET_NAME} PRIVATE
            ${DNDS_EXTERNAL_INCLUDE_DOCTEST}
            ${DNDS_EXTERNAL_INCLUDES}
            ${DNDS_INCLUDES})
        target_link_libraries(${TARGET_NAME} PRIVATE ${LIBS} ${DNDS_EXTERNAL_LIBS})
        if(DNDS_USE_CCACHE)
            set_property(TARGET ${TARGET_NAME} PROPERTY CXX_COMPILER_LAUNCHER ${DNDS_CCACHE_EXEC})
        endif()
        set_target_properties(${TARGET_NAME} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            EXCLUDE_FROM_ALL ON)
        # np=1 only for CUDA tests (single GPU)
        dnds_register_test(${TARGET_NAME} cfv_${TEST_NAME}_np1
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${TARGET_NAME}> ${MPIEXEC_POSTFLAGS})
        _dnds_maybe_set_timeout(cfv_${TEST_NAME}_np1 ${DNDS_TEST_TIMEOUT})
        set_tests_properties(cfv_${TEST_NAME}_np1 PROPERTIES
            PROCESSORS 1
            ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
    endfunction()

    cfv_add_cuda_mpi_test(reconstruction_cuda "CFV/test_ReconstructionCUDA.cu" "cfv;geom;dnds")
    cfv_add_cuda_mpi_test(cartesian_finite_volume_cuda "CFV/test_CartesianFiniteVolume_CUDA.cu" "cfv;geom;dnds")
    cfv_add_cuda_mpi_test(cartesian_reconstruction_cuda "CFV/test_CartesianReconstruction_CUDA.cu" "cfv;geom;dnds")
    target_sources(cfv_test_cartesian_reconstruction_cuda PRIVATE CFV/CartesianReconstructionFixture.cpp)
    add_dependencies(cfv_unit_tests cfv_test_cartesian_reconstruction_cuda)
    set_tests_properties(cfv_cartesian_reconstruction_cuda_np1 PROPERTIES LABELS "cuda;cfv")
    cfv_add_cuda_mpi_test(cartesian_polynomial_cuda "CFV/test_CartesianPolynomial_CUDA.cu" "cfv;geom;dnds")
    target_sources(cfv_test_cartesian_polynomial_cuda PRIVATE CFV/CartesianPolynomialFixture.cpp CFV/test_CartesianPolynomialSampling.cpp)
    target_compile_definitions(cfv_test_cartesian_polynomial_cuda PRIVATE DNDS_CARTESIAN_SAMPLING_TEST_CUDA)
    add_dependencies(cfv_unit_tests cfv_test_cartesian_polynomial_cuda)
    set_tests_properties(cfv_cartesian_polynomial_cuda_np1 PROPERTIES LABELS "cuda;cfv")
    cfv_add_cuda_mpi_test(cartesian_wbap_cuda "CFV/test_CartesianWBAP_CUDA.cu" "cfv;geom;dnds")
    target_sources(cfv_test_cartesian_wbap_cuda PRIVATE CFV/CartesianPolynomialFixture.cpp CFV/CartesianWBAPFixture.cpp CFV/CartesianWBAPCases.cpp)
    add_dependencies(cfv_unit_tests cfv_test_cartesian_wbap_cuda)
    set_tests_properties(cfv_cartesian_wbap_cuda_np1 PROPERTIES LABELS "cuda;cfv")
    cfv_add_cuda_mpi_test(cartesian_linear_cuda "CFV/test_CartesianLinear_CUDA.cu" "cfv;geom;dnds")
    target_sources(cfv_test_cartesian_linear_cuda PRIVATE CFV/CartesianPolynomialFixture.cpp CFV/CartesianLinearCases.cpp)
    add_dependencies(cfv_unit_tests cfv_test_cartesian_linear_cuda)
    set_tests_properties(cfv_cartesian_linear_cuda_np1 PROPERTIES LABELS "cuda;cfv")
    cfv_add_cuda_mpi_test(cartesian_sor_cuda "CFV/test_CartesianSOR_CUDA.cu" "cfv;geom;dnds")
    target_sources(cfv_test_cartesian_sor_cuda PRIVATE CFV/CartesianPolynomialFixture.cpp CFV/CartesianSORCases.cpp)
    add_dependencies(cfv_unit_tests cfv_test_cartesian_sor_cuda)
    set_tests_properties(cfv_cartesian_sor_cuda_np1 PROPERTIES LABELS "cuda;cfv")
    cfv_add_cuda_mpi_test(cartesian_limited_sweep_cuda "CFV/test_CartesianLimitedSweep_CUDA.cu" "cfv;geom;dnds")
    target_sources(cfv_test_cartesian_limited_sweep_cuda PRIVATE CFV/CartesianPolynomialFixture.cpp CFV/CartesianLimitedSweepCases.cpp CFV/CartesianSweepStorageCases.cpp)
    add_dependencies(cfv_unit_tests cfv_test_cartesian_limited_sweep_cuda)
    set_tests_properties(cfv_cartesian_limited_sweep_cuda_np1 PROPERTIES LABELS "cuda;cfv")
    cfv_add_cuda_mpi_test(cartesian_lvr_scalar_cuda "CFV/test_CartesianLVRScalar_CUDA.cu" "cfv;geom;dnds")
    target_sources(cfv_test_cartesian_lvr_scalar_cuda PRIVATE CFV/CartesianLVRScalarCases.cpp)
    add_dependencies(cfv_unit_tests cfv_test_cartesian_lvr_scalar_cuda)
    set_tests_properties(cfv_cartesian_lvr_scalar_cuda_np1 PROPERTIES LABELS "cuda;cfv")
    cfv_add_cuda_mpi_test(cartesian_gradient_cuda "CFV/test_CartesianGradient_CUDA.cu" "cfv;geom;dnds")
    target_sources(cfv_test_cartesian_gradient_cuda PRIVATE CFV/CartesianGradientFixture.cpp CFV/CartesianGradientCases.cpp)
    add_dependencies(cfv_unit_tests cfv_test_cartesian_gradient_cuda)
    set_tests_properties(cfv_cartesian_gradient_cuda_np1 PROPERTIES LABELS "cuda;cfv")
    cfv_add_cuda_mpi_test(cartesian_solid_numerics_cuda "CFV/test_CartesianSolidNumerics_CUDA.cu" "cfv;geom;dnds")
    target_sources(cfv_test_cartesian_solid_numerics_cuda PRIVATE
        CFV/CartesianSolidNumericsFixture.cpp CFV/CartesianSolidGradientCases.cpp CFV/CartesianSolidReconstructionCases.cpp CFV/CartesianSolidPairedCases.cpp
        CFV/CartesianGradientFixture.cpp CFV/CartesianPolynomialFixture.cpp)
    add_dependencies(cfv_unit_tests cfv_test_cartesian_solid_numerics_cuda)
    set_tests_properties(cfv_cartesian_solid_numerics_cuda_np1 PROPERTIES LABELS "cuda;cfv")
    cfv_add_cuda_mpi_test(cartesian_functionals_cuda "CFV/test_CartesianFunctionals_CUDA.cu" "cfv;geom;dnds")
    target_sources(cfv_test_cartesian_functionals_cuda PRIVATE
        CFV/CartesianFunctionalFixture.cpp CFV/CartesianFunctionalCases.cpp CFV/CartesianFunctionalPairedCases.cpp
        CFV/CartesianPeriodicNumerics.cpp CFV/CartesianPeriodicCases.cpp CFV/CartesianPeriodicPairedCases.cpp
        CFV/CartesianSolidNumericsFixture.cpp CFV/CartesianGradientFixture.cpp CFV/CartesianPolynomialFixture.cpp)
    add_dependencies(cfv_unit_tests cfv_test_cartesian_functionals_cuda)
    set_tests_properties(cfv_cartesian_functionals_cuda_np1 PROPERTIES LABELS "cuda;cfv")
    cfv_add_cuda_mpi_test(cartesian_volume_cuda "CFV/test_CartesianVolume_CUDA.cu" "cfv;geom;dnds")
    target_sources(cfv_test_cartesian_volume_cuda PRIVATE CFV/CartesianPolynomialFixture.cpp)
    add_dependencies(cfv_unit_tests cfv_test_cartesian_volume_cuda)
    cfv_add_cuda_mpi_test(cartesian_radial_cuda "CFV/test_CartesianRadial_CUDA.cu" "cfv;geom;dnds")
    target_sources(cfv_test_cartesian_radial_cuda PRIVATE CFV/CartesianRadialCases.cpp)
    add_dependencies(cfv_unit_tests cfv_test_cartesian_radial_cuda)
    set_tests_properties(cfv_cartesian_radial_cuda_np1 PROPERTIES LABELS "cuda;cfv")
    foreach(profile IN ITEMS radial functionals limited_sweep)
        set(target cfv_test_cartesian_${profile}_cuda)
        set(registration cfv_cartesian_${profile}_cuda_np2)
        dnds_register_test(${target} ${registration}
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
                $<TARGET_FILE:${target}> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(${registration} PROPERTIES
            PROCESSORS 2 TIMEOUT 600 LABELS "cuda;cfv;mpi" ENVIRONMENT "OMP_NUM_THREADS=1")
    endforeach()
    set_tests_properties(cfv_cartesian_volume_cuda_np1 PROPERTIES LABELS "cuda;cfv")
    dnds_register_test(cfv_test_cartesian_wbap_cuda cfv_cartesian_wbap_cuda_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
            $<TARGET_FILE:cfv_test_cartesian_wbap_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(cfv_cartesian_wbap_cuda_np2 PROPERTIES
        PROCESSORS 2 TIMEOUT 600 LABELS "cuda;cfv;mpi" ENVIRONMENT "OMP_NUM_THREADS=1")
    dnds_register_test(cfv_test_cartesian_polynomial_cuda cfv_cartesian_polynomial_cuda_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
            $<TARGET_FILE:cfv_test_cartesian_polynomial_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(cfv_cartesian_polynomial_cuda_np2 PROPERTIES
        PROCESSORS 2 TIMEOUT 600 LABELS "cuda;cfv;mpi" ENVIRONMENT "OMP_NUM_THREADS=1")
    dnds_register_test(cfv_test_cartesian_reconstruction_cuda cfv_cartesian_reconstruction_cuda_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
            $<TARGET_FILE:cfv_test_cartesian_reconstruction_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(cfv_cartesian_reconstruction_cuda_np2 PROPERTIES
        PROCESSORS 2 TIMEOUT 180 LABELS "cuda;cfv;mpi" ENVIRONMENT "OMP_NUM_THREADS=1")
    add_dependencies(cfv_unit_tests cfv_test_cartesian_finite_volume_cuda)
    set_tests_properties(cfv_cartesian_finite_volume_cuda_np1 PROPERTIES LABELS "cuda;cfv")
    dnds_register_test(cfv_test_cartesian_finite_volume_cuda cfv_cartesian_finite_volume_cuda_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
            $<TARGET_FILE:cfv_test_cartesian_finite_volume_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(cfv_cartesian_finite_volume_cuda_np2 PROPERTIES
        PROCESSORS 2 TIMEOUT 180 LABELS "cuda;cfv;mpi" ENVIRONMENT "OMP_NUM_THREADS=1")
    if(DNDS_USE_AMGX)
        # The provider is an implementation-private DNDS dependency. Its macro
        # is not transitive; explicitly enable the downstream VR AMG test body.
        target_compile_definitions(cfv_test_reconstruction_cuda PRIVATE DNDS_USE_AMGX)
        cfv_add_cuda_mpi_test(cartesian_reconstruction_amg_cuda "CFV/test_CartesianReconstructionAMG_CUDA.cu" "cfv;geom;dnds")
        target_sources(cfv_test_cartesian_reconstruction_amg_cuda PRIVATE
            CFV/CartesianReconstructionAMGFixture.cpp CFV/CartesianReconstructionAMGProviderCases.cpp
            CFV/CartesianPeriodicNumerics.cpp CFV/CartesianFunctionalFixture.cpp
            CFV/CartesianSolidNumericsFixture.cpp CFV/CartesianGradientFixture.cpp CFV/CartesianPolynomialFixture.cpp)
        target_compile_definitions(cfv_test_cartesian_reconstruction_amg_cuda PRIVATE DNDS_USE_AMGX)
        add_dependencies(cfv_unit_tests cfv_test_cartesian_reconstruction_amg_cuda)
        set_tests_properties(cfv_cartesian_reconstruction_amg_cuda_np1 PROPERTIES LABELS "cuda;cfv;amgx" TIMEOUT 600)
    endif()
    cfv_add_cuda_mpi_test(limited_vr_cuda "CFV/test_LimitedVRCUDA.cu" "cfv;geom;dnds")
    cfv_add_cuda_mpi_test(characteristic_cuda "CFV/test_CharacteristicCUDA.cu" "cfv;geom;dnds")
    dnds_register_test(cfv_test_limited_vr_cuda cfv_limited_vr_cuda_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
            $<TARGET_FILE:cfv_test_limited_vr_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(cfv_limited_vr_cuda_np2 PROPERTIES PROCESSORS 2 TIMEOUT 180 ENVIRONMENT "OMP_NUM_THREADS=1")
    dnds_register_test(cfv_test_reconstruction_cuda cfv_reconstruction_cuda_np2
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
            $<TARGET_FILE:cfv_test_reconstruction_cuda> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(cfv_reconstruction_cuda_np2 PROPERTIES PROCESSORS 2 TIMEOUT 180 ENVIRONMENT "OMP_NUM_THREADS=1")
    # The default executable already compares every supported sweep kernel.
    # Repeat only provider-sensitive cases for NCCL.
    if(DNDS_USE_NCCL)
        foreach(_np 1 2)
            dnds_register_test(cfv_test_reconstruction_cuda cfv_reconstruction_nccl_np${_np}
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${_np} ${MPIEXEC_PREFLAGS}
                    ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/demos/one_rank_per_gpu.py
                    $<TARGET_FILE:cfv_test_reconstruction_cuda> ${MPIEXEC_POSTFLAGS} --test-suite=halo)
            set_tests_properties(cfv_reconstruction_nccl_np${_np} PROPERTIES PROCESSORS ${_np}
                TIMEOUT 180 ENVIRONMENT "OMP_NUM_THREADS=1;DNDS_TEST_TRANSFER_PROVIDER=nccl")
        endforeach()
    endif()
    list(APPEND CFV_TEST_TARGETS cfv_test_reconstruction_cuda
        cfv_test_limited_vr_cuda cfv_test_characteristic_cuda)
endif()

foreach(T ${CFV_TEST_TARGETS})
    add_dependencies(cfv_unit_tests ${T})
endforeach()

# ===================================================================
# Euler tests
# ===================================================================

# --- helper: add a serial unit test executable (Euler) ---
# Gas.hpp functions are header-only; link cfv;geom;dnds for types.
function(euler_add_unit_test TEST_NAME SRC_FILE LIBS)
    set(TARGET_NAME "euler_test_${TEST_NAME}")
    add_executable(${TARGET_NAME} ${SRC_FILE})
    set_property(GLOBAL APPEND PROPERTY DNDS_CPP_TEST_TARGETS ${TARGET_NAME})
    target_include_directories(${TARGET_NAME} PRIVATE
        ${DNDS_EXTERNAL_INCLUDE_DOCTEST}
        ${DNDS_EXTERNAL_INCLUDES}
        ${DNDS_INCLUDES})
    target_link_libraries(${TARGET_NAME} PRIVATE ${LIBS} ${DNDS_EXTERNAL_LIBS})
    if(DNDS_USE_CCACHE)
        set_property(TARGET ${TARGET_NAME} PROPERTY CXX_COMPILER_LAUNCHER ${DNDS_CCACHE_EXEC})
    endif()
    set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        EXCLUDE_FROM_ALL ON)
    dnds_register_test(${TARGET_NAME} euler_${TEST_NAME} COMMAND ${TARGET_NAME})
    _dnds_maybe_set_timeout(euler_${TEST_NAME} ${DNDS_TEST_TIMEOUT})
    set_tests_properties(euler_${TEST_NAME} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS};DNDS_MECH_PATH=${DNDS_CANTERA_DATA_DIR};CANTERA_DATA=${DNDS_CANTERA_DATA_DIR}")
endfunction()

# --- helper: add an MPI unit test executable (Euler) ---
function(euler_register_mpi_run target name np)
    dnds_register_test(${target} ${name}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${target}> ${MPIEXEC_POSTFLAGS} ${ARGN})
    _dnds_np_timeout(${np} _timeout)
    _dnds_maybe_set_timeout(${name} ${_timeout})
    set_tests_properties(${name} PROPERTIES PROCESSORS ${np}
        ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS};DNDS_MECH_PATH=${DNDS_CANTERA_DATA_DIR};CANTERA_DATA=${DNDS_CANTERA_DATA_DIR}")
endfunction()

function(euler_add_mpi_test TEST_NAME SRC_FILE LIBS)
    set(TARGET_NAME "euler_test_${TEST_NAME}")
    add_executable(${TARGET_NAME} ${SRC_FILE})
    set_property(GLOBAL APPEND PROPERTY DNDS_CPP_TEST_TARGETS ${TARGET_NAME})
    target_include_directories(${TARGET_NAME} PRIVATE
        ${DNDS_EXTERNAL_INCLUDE_DOCTEST}
        ${DNDS_EXTERNAL_INCLUDES}
        ${DNDS_INCLUDES})
    target_link_libraries(${TARGET_NAME} PRIVATE ${LIBS} ${DNDS_EXTERNAL_LIBS})
    if(DNDS_USE_CCACHE)
        set_property(TARGET ${TARGET_NAME} PROPERTY CXX_COMPILER_LAUNCHER ${DNDS_CCACHE_EXEC})
    endif()
    set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        EXCLUDE_FROM_ALL ON)
    foreach(NP ${DNDS_TEST_NP_LIST})
        set(name euler_${TEST_NAME}_np${NP})
        if(TEST_NAME STREQUAL "evaluator_pipeline" AND NP EQUAL 2)
            # Run both disjoint sets once in the full tier. Other rank counts
            # keep the complete pipeline for qualification.
            euler_register_mpi_run(${TARGET_NAME} euler_evaluator_small_np2 2 --test-suite-exclude=large-mesh)
            euler_register_mpi_run(${TARGET_NAME} ${name} 2 --test-suite=large-mesh)
        else()
            euler_register_mpi_run(${TARGET_NAME} ${name} ${NP})
        endif()
    endforeach()
endfunction()

add_custom_target(euler_unit_tests)
add_dependencies(all_unit_tests euler_unit_tests)

euler_add_unit_test(gas_thermo "Euler/test_GasThermo.cpp" "cfv;geom;dnds")
euler_add_unit_test(riemann_solvers "Euler/test_RiemannSolvers.cpp" "cfv;geom;dnds")
euler_add_unit_test(rans "Euler/test_RANS.cpp" "cfv;geom;dnds")
euler_add_unit_test(rans_model "Physics/test_RANSModel.cpp" "physics;dnds")
add_dependencies(euler_unit_tests euler_test_rans_model)
euler_add_unit_test(rotating_frame "Euler/test_RotatingFrame.cpp" "cfv;geom;dnds")
euler_add_unit_test(limited_vr "Euler/test_LimitedVR.cpp" "cfv;geom;dnds")
if(DNDS_USE_CANTERA)
    euler_add_unit_test(shared_physics "Physics/test_Properties.cpp" "physics;cfv;geom;dnds")
    # Keep the historical target/CTest name for existing test runners; the
    # unchanged physical backend fixtures now use the canonical shared module.
    euler_add_unit_test(source_chemical "Physics/test_ChemicalSource.cpp" "physics;cfv;geom;dnds")
    euler_add_unit_test(reactive_split_indicator "Euler/test_ReactiveSplitIndicator.cpp" "euler_library_NS_EX;euler_library_fast_NS_EX;cfv;geom;dnds")
    euler_add_unit_test(physics_properties "Euler/test_PhysicsProperties.cpp" "euler_library_chemical;cfv;geom;dnds")
    euler_add_unit_test(chem_ode "Euler/test_ChemODE.cpp" "euler_library_chemical;cfv;geom;dnds")
    target_compile_definitions(euler_test_chem_ode PRIVATE CT_USE_SYSTEM_FMT=1)
    euler_add_mpi_test(evaluator_reactive "Euler/test_EulerEvaluatorReactive.cpp"
        "euler_library_NS_EX;euler_library_fast_NS_EX;cfv;geom;dnds")
endif()

# EulerEvaluator pipeline test: full NS/SA/3D libraries plus the public
# two-equation face-flux probe.
euler_add_mpi_test(evaluator_pipeline "Euler/test_EulerEvaluator.cpp"
    "euler_library_NS;euler_library_fast_NS;euler_library_NS_SA;euler_library_fast_NS_SA;euler_library_NS_3D;euler_library_fast_NS_3D;euler_library_fast_NS_2EQ;cfv;geom;dnds")
foreach(NP ${DNDS_TEST_NP_LIST})
    if(TEST euler_evaluator_pipeline_np${NP})
        _dnds_maybe_set_timeout(euler_evaluator_pipeline_np${NP} ${DNDS_TEST_TIMEOUT_PIPELINE})
    endif()
endforeach()

set(EULER_TEST_TARGETS
    euler_test_gas_thermo
    euler_test_riemann_solvers
    euler_test_rans
    euler_test_rotating_frame
    euler_test_limited_vr
    euler_test_evaluator_pipeline
)
if(DNDS_USE_CANTERA)
    list(APPEND EULER_TEST_TARGETS
        euler_test_shared_physics
        euler_test_source_chemical
        euler_test_reactive_split_indicator
        euler_test_physics_properties
        euler_test_chem_ode
        euler_test_evaluator_reactive)
endif()
foreach(T ${EULER_TEST_TARGETS})
    add_dependencies(euler_unit_tests ${T})
endforeach()

# ===================================================================
# Solver tests (ODE, Linear, Direct, Scalar)
# ===================================================================

add_custom_target(solver_unit_tests)
add_dependencies(all_unit_tests solver_unit_tests)

# Solver tests run in one process. Individual kernels may use OpenMP.
function(solver_add_unit_test TEST_NAME SRC_FILE LIBS)
    set(TARGET_NAME "solver_test_${TEST_NAME}")
    add_executable(${TARGET_NAME} ${SRC_FILE})
    set_property(GLOBAL APPEND PROPERTY DNDS_CPP_TEST_TARGETS ${TARGET_NAME})
    target_include_directories(${TARGET_NAME} PRIVATE
        ${DNDS_EXTERNAL_INCLUDE_DOCTEST}
        ${DNDS_EXTERNAL_INCLUDES}
        ${DNDS_INCLUDES})
    target_link_libraries(${TARGET_NAME} PRIVATE ${LIBS} ${DNDS_EXTERNAL_LIBS})
    if(DNDS_USE_CCACHE)
        set_property(TARGET ${TARGET_NAME} PROPERTY CXX_COMPILER_LAUNCHER ${DNDS_CCACHE_EXEC})
    endif()
    set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        EXCLUDE_FROM_ALL ON)
    dnds_register_test(${TARGET_NAME} solver_${TEST_NAME} COMMAND ${TARGET_NAME})
    _dnds_maybe_set_timeout(solver_${TEST_NAME} ${DNDS_TEST_TIMEOUT_SOLVER})
    set_tests_properties(solver_${TEST_NAME} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
endfunction()

function(solver_add_mpi_test TEST_NAME SRC_FILE LIBS)
    set(TARGET_NAME "solver_test_${TEST_NAME}")
    add_executable(${TARGET_NAME} ${SRC_FILE})
    set_property(GLOBAL APPEND PROPERTY DNDS_CPP_TEST_TARGETS ${TARGET_NAME})
    target_include_directories(${TARGET_NAME} PRIVATE
        ${DNDS_EXTERNAL_INCLUDE_DOCTEST}
        ${DNDS_EXTERNAL_INCLUDES}
        ${DNDS_INCLUDES})
    target_link_libraries(${TARGET_NAME} PRIVATE ${LIBS} ${DNDS_EXTERNAL_LIBS})
    if(DNDS_USE_CCACHE)
        set_property(TARGET ${TARGET_NAME} PROPERTY CXX_COMPILER_LAUNCHER ${DNDS_CCACHE_EXEC})
    endif()
    set_target_properties(${TARGET_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        EXCLUDE_FROM_ALL ON)
    foreach(NP ${DNDS_TEST_NP_LIST})
        _dnds_np_timeout(${NP} _TIMEOUT)
        dnds_register_test(${TARGET_NAME} solver_${TEST_NAME}_np${NP}
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${NP}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${TARGET_NAME}> ${MPIEXEC_POSTFLAGS})
        _dnds_maybe_set_timeout(solver_${TEST_NAME}_np${NP} ${_TIMEOUT})
        set_tests_properties(solver_${TEST_NAME}_np${NP} PROPERTIES
            PROCESSORS ${NP}
            ENVIRONMENT "OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
    endforeach()
endfunction()

solver_add_unit_test(aggregation_amg "Solver/test_AggregationAMG.cpp" "solver;dnds")
set_property(TEST solver_aggregation_amg APPEND PROPERTY ENVIRONMENT
    "DNDS_DIST_OMP_NUM_THREADS=${DNDS_TEST_OMP_THREADS}")
solver_add_unit_test(ode "Solver/test_ODE.cpp" "dnds")
solver_add_unit_test(linear "Solver/test_Linear.cpp" "dnds")
solver_add_mpi_test(field_gmres "Solver/test_FieldGMRES.cpp" "dnds")
solver_add_unit_test(field_time_stepper "Solver/test_FieldTimeStepper.cpp" "dnds")
solver_add_unit_test(fas "Solver/test_FAS.cpp" "dnds")
solver_add_mpi_test(direct "Solver/test_Direct.cpp" "dnds")
solver_add_unit_test(scalar "Solver/test_Scalar.cpp" "dnds")

set(SOLVER_TEST_TARGETS
    solver_test_aggregation_amg
    solver_test_ode
    solver_test_linear
    solver_test_field_gmres
    solver_test_field_time_stepper
    solver_test_fas
    solver_test_direct
    solver_test_scalar
)
foreach(T ${SOLVER_TEST_TARGETS})
    add_dependencies(solver_unit_tests ${T})
endforeach()

# A fresh aggregate build must cover every registered helper-created executable.
include(${PROJECT_SOURCE_DIR}/cmake/DndsTestTargets.cmake)
dnds_check_registered_test_targets(all_unit_tests)

# Higher-rank repetitions of these application/operator suites remain runnable
# in the extended tier. Their routine np1/2 entries cover local and distributed
# semantics; distinct empty-rank/rank-subset/multidomain contracts keep np4/8.
# See docs/tests/catalog-cpp.md for the suite levels and rank selections.
set(_dnds_extended_rank_suites
    cauchy_boundary_inputs cauchy_wall_distance cauchy_rans_fv
    cauchy_equation_source cauchy_viscous_flux cauchy_auxiliary_preparation
    cauchy_nonlinear cauchy_physical_timestep cauchy_implicit_domain
    cauchy_foundation cauchy_polynomial_multigrid)

# Labels separate module ownership from execution cost. No registration/rank is
# dropped here: large legacy mesh/golden fixtures remain explicitly runnable.
get_property(_dnds_cpp_tests DIRECTORY PROPERTY TESTS)
foreach(_dnds_test IN LISTS _dnds_cpp_tests)
    set(_dnds_module dnds)
    if(_dnds_test MATCHES "^(dnds_cauchy_|cauchy_)")
        set(_dnds_module cauchy)
    elseif(_dnds_test MATCHES "^(geom|cfv|euler|solver)_")
        set(_dnds_module ${CMAKE_MATCH_1})
    endif()
    set(_dnds_tier routine)
    if(_dnds_test MATCHES "^(cfv_reconstruction(3d)?|geom_mesh_pipeline|geom_mesh_index_conversion)_np")
        set(_dnds_tier integration)
    endif()
    if(_dnds_test MATCHES "^dnds_(cauchy_[a-z_]+)_np(4|8)$" AND CMAKE_MATCH_1 IN_LIST _dnds_extended_rank_suites)
        set(_dnds_tier extended)
    endif()
    set_property(TEST ${_dnds_test} APPEND PROPERTY LABELS "cpp;${_dnds_module};${_dnds_tier}")
    # Cross-module contract suite. Reuse the existing MPI registrations so
    # selecting by feature never schedules an additional copy in full CI.
    if(_dnds_test STREQUAL "cauchy_frontend_np2" OR
       _dnds_test MATCHES "^dnds_cauchy_(static_overset|overset_physics|immersed_wall|multidomain|interface_iteration|rigid_motion|control_and_boundary_flux)(_np[0-9]+)?$" OR
       _dnds_test MATCHES "^geom_(tree_overset_assembly|tree_overset_partition|cartesian_solid|prepared_cartesian_wall|surface_point_map)_np[0-9]+$" OR
       _dnds_test MATCHES "^cfv_(immersed_extension|cell_average_transfer)_np[0-9]+$")
        set_property(TEST ${_dnds_test} APPEND PROPERTY LABELS moving-mesh)
    endif()
    if(_dnds_test MATCHES "_np(4|8)$")
        set_property(TEST ${_dnds_test} APPEND PROPERTY LABELS "mpi-high")
    endif()
endforeach()

if(DNDS_USE_SYCL)
    # Keep offload flags local to the probe. The Runtime provider uses host
    # SYCL APIs, while only this test compiles kernels for both selected devices.
    set(DNDS_SYCL_TEST_FLAGS "-fsycl-targets=spir64,nvptx64-nvidia-cuda" CACHE STRING "Compile and link flags for the local SYCL migration probes")
    add_executable(geom_test_sycl_migration EXCLUDE_FROM_ALL Geom/test_SYCLMigration.cpp)
    target_compile_options(geom_test_sycl_migration PRIVATE -fsycl ${DNDS_SYCL_TEST_FLAGS})
    target_link_options(geom_test_sycl_migration PRIVATE -fsycl ${DNDS_SYCL_TEST_FLAGS})
    target_include_directories(geom_test_sycl_migration PRIVATE ${DNDS_EXTERNAL_INCLUDE_DOCTEST} ${DNDS_EXTERNAL_INCLUDES} ${DNDS_INCLUDES})
    target_link_libraries(geom_test_sycl_migration PRIVATE geom dnds ${DNDS_EXTERNAL_LIBS})
    add_dependencies(geom_unit_tests geom_test_sycl_migration)
    foreach(backend cpu cuda)
        dnds_register_test(geom_test_sycl_migration geom_sycl_${backend}_migration_np2 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                 $<TARGET_FILE:geom_test_sycl_migration> ${MPIEXEC_POSTFLAGS} ${backend})
        set_tests_properties(geom_sycl_${backend}_migration_np2 PROPERTIES LABELS "cpp;geom;sycl" PROCESSORS 2 TIMEOUT 120)
    endforeach()
endif()

include(${PROJECT_SOURCE_DIR}/cmake/DndsCITestLevels.cmake)
