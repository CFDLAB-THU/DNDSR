# message("source dir is ${PROJECT_SOURCE_DIR}")

# project(GEOM LANGUAGES CXX)

set(LIBNAME geom)

# Certificate decisions and outward-rounded interval endpoints must retain
# IEEE finite/NaN behavior even in a caller-selected fast numerical build.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(Geometry/DistributedWallSearch.cpp Geometry/WallSearch.cpp Elements/Geometry/P1Queries.cpp Spatial/BoundingBoxTree.cpp Geometry/AnalyticRegion.cpp SizeField/SizeField.cpp Boundary/BoundaryGeometry.cpp Boundary/PreparedBoundaryQueries.cpp Cartesian/ImmersedSurface.cpp Cartesian/PreparedCartesianWall.cpp Cartesian/PreparedWallSizing.cpp Cartesian/CartesianMeshSettings.cpp Cartesian/StaticMesh.cpp IO/BoundaryCGNS.cpp TreeOverset/ForegroundSnapshot.cpp TreeOverset/PartitionPolicy.cpp Cartesian/MaterialSizing.cpp Cartesian/DistributedSizeField.cpp Interface/DistributedDonorPointRoute.cpp PROPERTIES
        COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
    set_source_files_properties(DyadicTree/ConstructionBatch.cpp Cartesian/StaticTreeSizing.cpp Cartesian/SizeContributionBatch.cpp Cartesian/WallContactBatch.cpp Cartesian/CartesianSolidBatch.cpp Cartesian/CartesianRecut.cpp Cartesian/CartesianSpaceBatch.cpp Cartesian/CartesianSolidSnapshot.cpp Cartesian/CartesianArchiveBatch.cpp IO/BoundaryIngress.cpp Cartesian/CartesianActiveComponents.cpp Cartesian/StationaryWallSupport.cpp Cartesian/StationaryWallRefinement.cpp TreeOverset/Handoff.cpp
        PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
    set_source_files_properties(Elements/Geometry/SimplexBoxContact.cpp PROPERTIES
        COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off;-frounding-math")
endif()
# Keep the filtered boolean predicates available in header-only CGAL builds
# even if the separate rational geometry backend uses system GMP.
set_source_files_properties(Elements/Geometry/SimplexBoxContact.cpp PROPERTIES
    COMPILE_DEFINITIONS "CGAL_DISABLE_GMP=1;CGAL_CORE_USE_BOOST_BACKEND=1")

set(LINKS dnds)

set(DNDS_GEOM_EXACT_BACKEND "AUTO" CACHE STRING "Exact geometry arithmetic: AUTO, GMP or CPP")
set_property(CACHE DNDS_GEOM_EXACT_BACKEND PROPERTY STRINGS AUTO GMP CPP)
if(NOT DNDS_GEOM_EXACT_BACKEND MATCHES "^(AUTO|GMP|CPP)$")
    message(FATAL_ERROR "DNDS_GEOM_EXACT_BACKEND must be AUTO, GMP or CPP")
endif()
set(DNDS_GEOM_USE_GMP OFF)
if(NOT DNDS_GEOM_EXACT_BACKEND STREQUAL "CPP")
    find_path(DNDS_GEOM_GMP_INCLUDE_DIR gmp.h)
    find_library(DNDS_GEOM_GMP_LIBRARY NAMES gmp)
    if(DNDS_GEOM_GMP_INCLUDE_DIR AND DNDS_GEOM_GMP_LIBRARY)
        set(DNDS_GEOM_USE_GMP ON)
        set_property(SOURCE Elements/Geometry/P1Queries.cpp APPEND PROPERTY
            COMPILE_DEFINITIONS DNDS_GEOM_EXACT_GMP=1)
        set_property(SOURCE Elements/Geometry/P1Queries.cpp APPEND PROPERTY
            INCLUDE_DIRECTORIES "${DNDS_GEOM_GMP_INCLUDE_DIR}")
        list(APPEND LINKS "${DNDS_GEOM_GMP_LIBRARY}")
    elseif(DNDS_GEOM_EXACT_BACKEND STREQUAL "GMP")
        message(FATAL_ERROR "GMP geometry arithmetic requested but gmp.h or libgmp is missing")
    endif()
endif()
message(STATUS "Geom exact arithmetic uses GMP: ${DNDS_GEOM_USE_GMP}")

set(LINKS_SHARED
dnds_shared
${DNDS_EXTERNAL_LIBS}
)
if(DNDS_GEOM_USE_GMP)
    list(APPEND LINKS_SHARED "${DNDS_GEOM_GMP_LIBRARY}")
endif()

message(STATUS "DNDS_PCH_TARGETS: ${DNDS_PCH_TARGETS}")

set(CPPS
Boundary/BoundaryGeometry.cpp
Boundary/PreparedBoundaryQueries.cpp
Geometry/DistributedWallSearch.cpp
Geometry/WallSearch.cpp
DyadicTree/LeafContacts.cpp
DyadicTree/LeafRepartition.cpp
DyadicTree/ConstructionBatch.cpp
Cartesian/ImmersedSurface.cpp
Cartesian/StationaryWallSupport.cpp Cartesian/StationaryWallRefinement.cpp
Cartesian/PreparedCartesianWall.cpp
Cartesian/PreparedWallSizing.cpp Cartesian/CartesianMeshSettings.cpp Cartesian/StaticMesh.cpp
Cartesian/CartesianSolidSnapshot.cpp Cartesian/CartesianArchiveBatch.cpp
Cartesian/CartesianActiveComponents.cpp
Cartesian/CartesianCellNumbering.cpp
Cartesian/CartesianRecut.cpp
Cartesian/CartesianSpaceBatch.cpp
Cartesian/StaticTreeSizing.cpp
Cartesian/SizeContributionBatch.cpp
Cartesian/WallContactBatch.cpp
Cartesian/CartesianSolidBatch.cpp
Cartesian/CartesianActiveSpace.cpp
IO/BoundaryCGNS.cpp
IO/BoundaryArchive.cpp
IO/BoundaryIngress.cpp
Elements/Elements.cpp
Elements/Geometry/P1Queries.cpp
Elements/Geometry/SimplexBoxContact.cpp
Geometry/AnalyticRegion.cpp
SizeField/SizeField.cpp
Setup/EntityHaloBatch.cpp
Setup/OwnedSpaces.cpp
TreeOverset/ForegroundSnapshot.cpp
TreeOverset/MaterialWallDistance.cpp
TreeOverset/Handoff.cpp
TreeOverset/PartitionPolicy.cpp
TreeOverset/NativeMigration.cpp
TreeOverset/ActiveCellFaces.cpp
Cartesian/MaterialSizing.cpp
Cartesian/DistributedSizeField.cpp
Cartesian/CartesianTreeIO.cpp
Cartesian/HyperTreeGridOutput.cpp
Periodic/PeriodicInfo.cpp
Interface/BoundaryInterface.cpp
Interface/DistributedDonorPointRoute.cpp
Spatial/ElementGeometry.cpp
Spatial/BoundingBoxTree.cpp
Spatial/SurfacePointMap.cpp
Connectivity/MeshConnectivity.cpp
Access/RelationAccess_Operations.cpp
Connectivity/AdjacencyRegistry_Operations.cpp
Connectivity/AdjacencyTraversal.cpp
Connectivity/AdjacencyPublication.cpp
Connectivity/AdjacencyRegistry.cpp
Connectivity/MeshConnectivity_Ghost.cpp
Unstructured/UnstructuredMesh.cpp
Access/MeshAccess.cpp
Access/CellFaceIncidence.cpp
Access/UnstructuredMesh_Access.cpp
Geometry/UnstructuredMesh_Geometry.cpp
Geometry/MeshEdit.cpp
Unstructured/UnstructuredMeshSnapshot.cpp
Unstructured/UnstructuredMeshState.cpp
Unstructured/MeshIdentity.cpp
Unstructured/NativeMeshBuilder.cpp
Transition/NativeMeshTransition.cpp
Unstructured/NativeMeshPreparation.cpp
Unstructured/SolverMeshPreparation.cpp
Unstructured/NativeMeshBuilder_Construct.cpp
Connectivity/NativeMeshTopology_Prepare.cpp
Unstructured/UnstructuredMesh_Topology.cpp
Transition/NativeMeshPartitionGraph_Owned.cpp
Transition/NativeMeshAssembler.cpp
IO/NativeMeshArchive.cpp
IO/NativeArchiveRows.cpp
Compat/NativeMeshLegacyArchive.cpp
IO/NativeMeshCGNS.cpp
IO/NativeMeshOpenFOAM.cpp
IO/NativeMeshPeriodicImport.cpp
Connectivity/NativeMeshTopology.cpp
Connectivity/NativeMeshClosure.cpp
Refinement/NativeMeshRefinement.cpp
Refinement/NativeMeshRefinement_Elevation.cpp
Refinement/NativeMeshExtraction.cpp
Geometry/NativeMeshSmoothing.cpp
IO/NativeMeshOutput.cpp
IO/PosedMeshOutput.cpp
IO/NativeMeshSerialOutput.cpp
Transition/MeshTransition.cpp
Access/EntitySpace.cpp
IO/UnstructuredMesh_Output.cpp
Compat/UnstructuredMesh_SerialPartition.cpp
Refinement/UnstructuredMesh_Elevation.cpp
Refinement/UnstructuredMesh_ElevationSmooth.cpp
Refinement/UnstructuredMesh_ElevationElasticity.cpp
Geometry/UnstructuredMesh_WallDistance.cpp
Transition/ReorderPlan.cpp
Transition/SerialAdjReordering.cpp
)

if (DNDS_USE_CUDA)
list(APPEND CPPS Periodic/PeriodicInfo.cu)
endif()

dnds_add_lib_pair(${LIBNAME} "${CPPS}" "${LINKS}" "${LINKS_SHARED}" "${DNDS_PCH_TARGETS}"
    ON ON)  # FAST, EXCLUDE
# Public headers and inline accessors expose the underlying native module.
target_link_libraries(${LIBNAME}_shared INTERFACE dnds_shared)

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
Interface/BoundaryInterface_bind.cpp
Bindings/geom_pybind11.cpp
Elements/Elements_bind.cpp
Unstructured/UnstructuredMesh_bind.cpp
)

list(APPEND CPPS_BIND
    Compat/AdjPairTracked_bind_inst/AdjPairTracked_bind_1_1_N.cpp
    Compat/AdjPairTracked_bind_inst/AdjPairTracked_bind_2_2_N.cpp
    Compat/AdjPairTracked_bind_inst/AdjPairTracked_bind_I_I_N.cpp)

dnds_add_py_module(${LIBNAME}_pybind11 "${CPPS_BIND}" "${LIBNAME}_shared;${LINKS_SHARED}" "${DNDS_PCH_TARGETS_FAST}"
    ON ON ON)  # SHARED,FAST, EXCLUDE

install(
  TARGETS ${LIBNAME}_pybind11
  DESTINATION "DNDSR/Geom/_ext"
  COMPONENT py OPTIONAL
)
install(
  TARGETS ${LIBNAME}_pybind11
  DESTINATION "${PROJECT_SOURCE_DIR}/python/DNDSR/Geom/_ext"
  COMPONENT py OPTIONAL
)
