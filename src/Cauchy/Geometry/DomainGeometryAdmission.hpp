#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "DNDS/MPI/MPI.hpp"
#include <memory>
#include <optional>
#include <vector>

namespace DNDS::Runtime
{
    class CommunicationContext;
}

namespace DNDS::Cauchy
{
    class FiniteVolume;
    class EquationSystem;

    class PreparedDomainGeometry;

    /// The controller supplies one slot per domain in previously agreed
    /// placement order. A nonmember supplies an empty source.
    /// A masked domain may have empty owners, but must have positive global
    /// active volume. A fitted RANS domain needs nodal samples on every member.
    struct DomainActivityInput
    {
        OptionalRef<const PreparedDomainGeometry> source;
        bool rans = false;
        bool collectiveChecks = true;
    };
    /// The common return value requests the independent unstructured wall
    /// preparation phase. Fitted fields were already checked in this vote.
    bool AdmitDomainActivity(const MPIInfo &control, const std::vector<DomainActivityInput> &inputs);

    struct IndependentGeometryInput
    {
        const FiniteVolume &volume;
        const EquationSystem &equation;
    };

    /// Borrow the complete prepared slot list before initial state allocation.
    /// All control ranks participate, with nullopt for nonmembers. Only
    /// independent Cartesian domains have solid-mask admission. The shared
    /// interface graph owns fitted pressure connectivity. Return only when
    /// all component counts and the physical pressure references agree.
    void ValidateIndependentGeometries(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                       const std::vector<std::optional<IndependentGeometryInput>> &inputs);

    /// One-slot adapter for standalone domain construction.
    void ValidateIndependentGeometry(const FiniteVolume &, const EquationSystem &);

    /// Domain-level admission, before numerical state allocation. Standalone
    /// CFV plans may represent an empty active set; an evolving domain may not.
    /// Cartesian ACM components must either all have pressure anchors or form
    /// one closed component served by the existing scalar pressure gauge.
    void ValidateDomainGeometry(const FiniteVolume &finiteVolume, const EquationSystem &equation);
}
