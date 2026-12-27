#include "Cauchy/IO/CheckpointMetadata.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Discretization/ImmersedWall.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "Geom/DyadicTree/Sfc.hpp"
#include "Geom/Cartesian/MaterialSizing.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include <climits>
#include "DNDS/IO/ContentHash.hpp"

namespace DNDS::Cauchy::CheckpointMetadata
{
    static void NormalizeCartesianInput(Json &cart)
    {
        if (!cart.is_object())
            return;
        // These setup choices do not change a restored physical tree.
        for (const auto *key : {"partitionTarget", "sizingRoute", "construction", "archive", "wallRefinement"})
            cart.erase(key);
        if (cart.contains("meshSizeSources") && cart["meshSizeSources"].empty())
            cart.erase("meshSizeSources");
        if (cart.contains("wall"))
        {
            cart["wall"].erase("distribution");
            cart["wall"].erase("repartition");
            cart["wall"].erase("requireInteriorFaceVisibility");
        }
    }

    static void NormalizeRANS(Json &model)
    {
        // This optional switch did not exist in early RANS checkpoints.
        // Only the inactive default normalizes away; true remains physical.
        if (model.is_object() && !model.value("useQCR", false))
            model.erase("useQCR");
        if (model.is_object() && model.value("saDensityCorrection", std::string{"None"}) == "None")
            model.erase("saDensityCorrection");
        if (model.contains("desMode"))
            model["desMode"] = model["desMode"].get<Physics::RANS::SAHybridMode>();
        if (model.is_object() && model.value("sstHybridMode", std::string{}) == "F2Shielded")
            model.erase("sstHybridMode");
    }
    nlohmann::json CompatibleEquationMetadata(Json value)
    {
        if (value.is_object() && value.contains("rans"))
            NormalizeRANS(value["rans"]);
        return value;
    }
    nlohmann::json EquationStateIdentity(Json value)
    {
        if (!value.is_object())
            return value;
        // RANS parameter changes do not change the transported component's
        // meaning; block names/units and energy/species references still do.
        for (const auto *key : {"rans", "gamma", "gas_constant", "acm"})
            value.erase(key);
        return value;
    }
    bool ConfigurationSelected(const Json &saved, const Json &current, bool exactInternal)
    {
        if (!saved.is_object() || !current.is_object())
            return false;
        if (!saved.contains("domains") || !current.contains("domains"))
            return CompatibleConfig(saved) == CompatibleConfig(current);
        const auto selected = SelectRestartConfiguration(current, saved);
        const auto previous = NormalizeCheckpointConfiguration(saved);
        for (size_t d = 0; d < selected.at("domains").size(); ++d)
            DNDS_check_throw_info(selected["domains"][d]["settings"]["equation"]["referenceScales"] ==
                                      previous["domains"][d]["settings"]["equation"]["referenceScales"],
                                  "checkpoint state reference units differ; an explicit field conversion is required");
        DNDS_check_throw_info(nlohmann::json(selected) == nlohmann::json(NormalizeRestartConfiguration(current)),
                              "checkpoint controls were not selected before setup; use Simulation::ResolveRestartConfiguration");
        // An active stage carries operator-dependent buffers. Choosing new
        // controls cannot make those buffers compatible; meansOnly discards them.
        return !exactInternal || CompatibleConfig(saved) == CompatibleConfig(current);
    }
    static index CanonicalPeriodicZone(index zone)
    {
        if (zone == Geom::BC_ID_PERIODIC_1_DONOR)
            return Geom::BC_ID_PERIODIC_1;
        if (zone == Geom::BC_ID_PERIODIC_2_DONOR)
            return Geom::BC_ID_PERIODIC_2;
        if (zone == Geom::BC_ID_PERIODIC_3_DONOR)
            return Geom::BC_ID_PERIODIC_3;
        return zone;
    }
    Json EquationMetadata(const EquationSystem &equation)
    {
        const auto &schema = equation.Schema();
        Json blocks = Json::array();
        for (const auto &block : schema.blocks)
        {
            Json components = Json::array();
            for (const auto &component : block.components)
                components.push_back({{"name", component.name}, {"units", component.units}, {"conservation_group", component.conservationGroup}});
            blocks.push_back({{"name", block.name}, {"components", components}, {"vector_starts", block.vectorStarts}});
        }
        Json result{{"family", schema.family}, {"energy_convention", schema.energyConvention}, {"physical_accumulation", schema.physicalAccumulation}, {"blocks", blocks}};
        if (equation.IsACM())
        {
            const auto &model = equation.ACMParameters();
            result["eos"] = "none";
            result["acm"] = {{"alpha", model.alpha}, {"beta2", model.beta2}, {"kinematic_viscosity", model.kinematicViscosity}};
        }
        else if (equation.HasMixture())
        {
            const auto &material = equation.Mixture();
            const auto &scales = material.Scales();
            result["eos"] = "idealGasMixture";
            result["species"] = material.SpeciesNames();
            result["reference_scales"] = {scales.rho0, scales.U0, scales.L0, scales.T0};
            result["base_temperature"] = material.BaseTemperature();
            result["base_internal_energies"] = material.BaseSpecificInternalEnergies();
            result["model_description"] = material.ModelDescription();
        }
        else
        {
            result["eos"] = "perfectGas";
            result["gamma"] = equation.Gas().gamma;
            result["gas_constant"] = equation.Gas().gasConstant;
        }
        if (equation.HasRANS())
            result["rans"] = equation.RANS().Settings();
        return result;
    }
    void AgreePath(const MPIInfo &mpi, const std::string &path)
    {
        std::string reference;
        int length = 0;
        MPI::LocalStage(mpi, [&]
                        {
            DNDS_check_throw_info(!path.empty() && path.find('\0') == std::string::npos && path.size() <= size_t(INT_MAX), "invalid Cauchy archive path");
            if (mpi.rank == 0) length = int(path.size()); });
        MPI_Bcast(&length, 1, MPI_INT, 0, mpi.comm);
        MPI::LocalStage(mpi, [&]
                        { reference = mpi.rank == 0 ? path : std::string(size_t(length), '\0'); });
        MPI_Bcast(reference.data(), length, MPI_CHAR, 0, mpi.comm);
        MPI::LocalStage(mpi, [&]
                        { DNDS_check_throw_info(path == reference, "Cauchy archive paths differ between control ranks"); });
    }
    void AgreeLoadMode(const MPIInfo &mpi, CheckpointLoadMode mode)
    {
        std::optional<int> candidate;
        if (mode == CheckpointLoadMode::Resume || mode == CheckpointLoadMode::MeansOnly)
            candidate = int(mode);
        DNDS_check_throw_info(MPI::AgreeOptionalInteger(mpi, candidate, 2),
                              "Cauchy checkpoint load mode is invalid or differs between ranks");
    }
    nlohmann::json CompatibleConfig(Json config, CheckpointLoadMode mode)
    {
        // Display/config JSON preserves insertion order. Semantic restart
        // equality must not: filling old defaults appends keys at another
        // position. Return ordinary object JSON for order-independent keys.
        // This legacy operator signature is still used for exact internal
        // state, in addition to the stage/reconstruction signatures. New
        // accepted-state imports select controls through restart policies.
        // Raw non-root caller metadata is still compared exactly.
        if (!config.is_object() || !config.contains("domains") || !config["domains"].is_array())
            return config;
        config = NormalizeCheckpointConfiguration(std::move(config));
        config.erase("restart");
        config.erase("time");
        config.erase("output");
        for (auto &domain : config["domains"])
        {
            domain.erase("ranks");
            if (!domain.contains("settings") || !domain["settings"].is_object())
                continue;
            auto &settings = domain["settings"];
            // Gauge agreement is checked against the resolved target stored
            // in the checkpoint. A mean-only import can choose a new target.
            if (settings.contains("equation"))
                settings["equation"].erase("acmPressureMean");
            if (settings.contains("equation") && settings["equation"].value("system", std::string("compressible")) != "incompressibleACM")
            {
                // These new defaults have no meaning in older compressible files.
                settings["equation"].erase("acmAlpha");
                settings["equation"].erase("acmBeta2");
                settings["equation"].erase("acmEntropyFixRatio");
            }
            if (settings.value("initialTemperature", real(0)) == 0)
                settings.erase("initialTemperature");
            if (settings.contains("initialMassFractions") && settings["initialMassFractions"].is_object() && settings["initialMassFractions"].empty())
                settings.erase("initialMassFractions");
            if (settings.contains("equation") && settings["equation"].value("eos", std::string("perfectGas")) == "perfectGas")
                settings["equation"].erase("mixture");
            if (settings.contains("equation") && settings["equation"].contains("rans"))
                NormalizeRANS(settings["equation"]["rans"]);
            settings.erase("execution");
            settings.erase("implicit");
            if (settings.contains("motion") && settings["motion"].contains("exprtk") &&
                settings["motion"]["exprtk"] == nlohmann::ordered_json(RigidExpressionSettings{}))
                settings["motion"].erase("exprtk");
            if (settings.contains("motion") && !settings["motion"].contains("exprtk") &&
                settings["motion"].value("angularVelocity", Vector3{}) == Vector3{} &&
                settings["motion"].value("translationVelocity", Vector3{}) == Vector3{})
                settings.erase("motion"); // Old fixed-frame archives had no motion section.
            if (settings.contains("boundaries") && settings["boundaries"].is_object())
                for (auto &condition : settings["boundaries"])
                {
                    condition.erase("integrateFlux"); // Diagnostics, not the physical boundary state.
                    if (condition.value("wallFunction", std::string("resolved")) == "resolved")
                        condition.erase("wallFunction");
                    if (condition.value("wallVelocityFrame", std::string("mesh")) == "mesh")
                        condition.erase("wallVelocityFrame");
                    // Old flow5 archives predate species boundary input.
                    // An inactive default is compatible; prescribed
                    // nonempty composition remains a physical difference.
                    if (condition.contains("massFractions") && condition["massFractions"].is_object() && condition["massFractions"].empty())
                        condition.erase("massFractions");
                }
            if (settings.contains("mesh") && settings["mesh"].is_object())
            {
                auto &mesh = settings["mesh"];
                mesh.erase("wallSearch");
                mesh.erase("wallDistExecution");
                if (!mesh.value("includeSlipWallDistance", false))
                    mesh.erase("includeSlipWallDistance");
                if (mesh.contains("cartesian"))
                    NormalizeCartesianInput(mesh["cartesian"]);
                // Archive paths, ownership and optional persisted wall vectors
                // describe mesh I/O. The mesh envelope checks physical identity.
                for (const char *key : {"file", "partition", "partitionOutput", "partitionWallDistance", "repartition",
                                        "hdfChunkSize", "hdfDeflateLevel", "hdfBitshuffleLZ4", "hdfCompression", "hdfCompressionLevel"})
                    settings["mesh"].erase(key);
            }
            if (mode == CheckpointLoadMode::MeansOnly)
                settings.erase("numerics"); // The new solve initializes every numerical workspace from the means.
            if (settings.contains("numerics") && settings["numerics"].is_object())
            {
                auto &numerics = settings["numerics"];
                // Both the old positive default and 0 use the same sample floor.
                if (numerics.contains("wallDistanceFloor") && numerics["wallDistanceFloor"] == 0)
                    numerics["wallDistanceFloor"] = NumericsSettings::wallDistanceSafetyFloor;
                // Earlier archives predate the coarse convection switch.
                // Its false default preserves their operator; true remains
                // a deliberate numerical compatibility difference.
                if (!numerics.value("firstOrderConvection", false))
                    numerics.erase("firstOrderConvection");
                if (!numerics.value("ransMeanFaceValues", false))
                    numerics.erase("ransMeanFaceValues");
                if (!numerics.value("ransCellCenterViscosity", false))
                    numerics.erase("ransCellCenterViscosity");
                if (!numerics.value("ransP1Overlay", false))
                    numerics.erase("ransP1Overlay");
                if (!numerics.value("cellCenterWallDistanceForQuadrature", false))
                    numerics.erase("cellCenterWallDistanceForQuadrature");
                if (!numerics.value("firstLayerCenterWallDistance", false))
                    numerics.erase("firstLayerCenterWallDistance");
                const bool resolvedOmega = numerics.value("resolvedCellOmega", false);
                if (!resolvedOmega)
                    numerics.erase("resolvedCellOmega");
                if ((!numerics.contains("firstLayerCenterWallDistance") && !resolvedOmega) ||
                    numerics.value("firstLayerWallDistanceMethod", std::string{"cellCenter"}) == "cellCenter")
                    numerics.erase("firstLayerWallDistanceMethod");
                // Adding inactive limiter controls must not invalidate
                // older non-LVR checkpoints. Active LVR controls remain a
                // numerical compatibility requirement.
                if (numerics.value("limiter", "none") != "LVR")
                    numerics.erase("limitedVR");
                numerics.erase("cfv");
                // Retuning a reconstruction solve changes neither stored
                // means nor the compatible polynomial coefficient schema.
                numerics.erase("reconstructionIterations");
                numerics.erase("reconstructionTolerance");
                // Older archives predate this opt-in Euler wall mode.
                // An inactive option has no numerical compatibility effect.
                if (!numerics.value("noRsOnWall", false))
                    numerics.erase("noRsOnWall");
                // Missing viscous controls in older archives denote the
                // original primitive-cell-gradient scheme. Selecting the
                // polynomial operator is a visible numerical method change.
                const auto transport = settings.contains("equation") ? settings["equation"].value("transport", "inviscid") : "inviscid";
                if (transport == "NewtonianFourier")
                {
                    if (!numerics.contains("viscousGradient"))
                        numerics["viscousGradient"] = "primitive";
                    if (numerics["viscousGradient"] == "polynomial")
                    {
                        if (!numerics.contains("viscousLimited"))
                            numerics["viscousLimited"] = true;
                        if (!numerics.contains("noGRPOnWall"))
                            numerics["noGRPOnWall"] = false;
                    }
                    else
                    {
                        numerics.erase("viscousLimited");
                        numerics.erase("noGRPOnWall");
                    }
                }
                else
                {
                    // Newtonian ACM always uses polynomial velocity gradients.
                    // Its unlimited viscous input is an active operator choice.
                    numerics.erase("viscousGradient");
                    numerics.erase("noGRPOnWall");
                    if (transport != "Newtonian" || numerics.value("viscousLimited", true))
                        numerics.erase("viscousLimited");
                }
                // Earlier Cauchy archives used pointwise segment limiting.
                // Missing controls must not silently select Euler's newer
                // common-beta policy. Inactive PP choices do not affect a
                // non-PP continuation and need not invalidate old archives.
                if (numerics.value("positivity", false))
                {
                    // The old explicit positivityVolumePoints option describes
                    // a retired face-only/maximum-volume-grid policy. Do not
                    // invent that option for new archives or normalize away
                    // an active old policy difference: PP now follows RHS/source.
                    if (numerics["positivityReconstruction"] == "Segment")
                    {
                        numerics.erase("positivityCompressToMean");
                        numerics.erase("positivityBetaPower");
                    }
                    else
                    {
                        if (!numerics.contains("positivityCompressToMean"))
                            numerics["positivityCompressToMean"] = true;
                        if (!numerics.contains("positivityBetaPower"))
                            numerics["positivityBetaPower"] = 1;
                    }
                }
                else
                    for (const auto *name : {"positivityReconstruction", "positivityVolumePoints", "positivityCompressToMean", "positivityBetaPower"})
                        numerics.erase(name);
                if (auto riemann = numerics.find("riemann"); riemann != numerics.end() && riemann->is_object())
                {
                    if (!riemann->contains("rotation"))
                        (*riemann)["rotation"] = "none";
                    if (!riemann->contains("secondaryFlux"))
                        (*riemann)["secondaryFlux"] = "";
                    const auto mode = riemann->value("dissipationMode", Riemann::DissipationMode::FullUpwind);
                    if (mode == Riemann::DissipationMode::FullUpwind)
                        for (const auto *name : {"dissipationMode", "dissipationCoefficient"})
                            riemann->erase(name);
                    else
                        (*riemann)["dissipationMode"] = mode;
                    RiemannSettings::NormalizePressureAliases(*riemann);
                    const bool blend = riemann->value("pressureBlendFlux", Riemann::PressureBlendFlux::None) != Riemann::PressureBlendFlux::None;
                    if (!blend)
                        riemann->erase("pressureBlendFlux");
                    const bool pressureRamp = blend || (mode != Riemann::DissipationMode::FullUpwind && riemann->value("dissipationCoefficient", 1.) < 1);
                    if (!pressureRamp)
                    {
                        riemann->erase("pressureRatioStart");
                        riemann->erase("pressureRatioFull");
                    }
                }
            }
        }
        return config;
    }
    Json FrameMetadata(const FiniteVolume &fv, real time)
    {
        const auto frame = fv.Motion().At(time);
        std::array<real, 9> rotation;
        std::array<real, 3> translation;
        std::copy_n(frame.pose.rotation.data(), 9, rotation.data());
        std::copy_n(frame.pose.translation.data(), 3, translation.data());
        Json result{{"convention", "absolute-velocity-and-energy-in-mesh-axes"}, {"law", fv.Motion().Settings()}, {"rotation_column_major", rotation}, {"translation", translation}};
        if (const auto &wall = fv.PreparedGeometry().Immersed())
        {
            Json catalog = Json::array();
            for (const auto &entry : wall->bodies)
            {
                const auto &law = entry.motion.Settings();
                const auto k = entry.motion.Sample(time);
                DNDS_check_throw_info(k.acceleration && k.angularAcceleration, "immersed checkpoint needs acceleration data");
                Json value = {{"body", entry.surface.Body()}, {"zone", entry.surface.Zone()}, {"material", entry.surface.Fingerprint()}, {"law", law}, {"revision", law.trajectory ? law.trajectory->revision : 0}, {"center", k.center}, {"orientation", k.orientation}, {"velocity", k.velocity}, {"omega", k.angularVelocity}, {"acceleration", *k.acceleration}, {"alpha", *k.angularAcceleration}};
                catalog.push_back(std::move(value));
            }
            // Preserve the original single-body checkpoint spelling.
            if (catalog.size() == 1)
                result["immersed"] = catalog.front();
            else
                result["immersed"] = std::move(catalog);
            const auto &settings = fv.Settings().immersedWall;
            result["immersedMethod"] = settings.Reconstructed() ? "reconstruction" : "projected";
            if (settings.Reconstructed())
                result["immersedConstraints"] = {{"wallPenalty", settings.wallPenalty}, {"absoluteCutoff", settings.absoluteCutoff}, {"reconstruction", fv.Settings().numerics.reconstruction}, {"degree", fv.Settings().numerics.reconstruction == "variational" ? fv.Settings().numerics.cfv.maxOrder : 1}};
            if (const auto &passive = fv.PreparedGeometry().PassiveSizing())
                result["passiveMaterial"] = passive->Revision();
            if (fv.Settings().immersedWall.followBand > 0)
                result["immersedSizing"] = {{"followBand", fv.Settings().immersedWall.followBand},
                                            {"cartesian", fv.Settings().mesh.cartesian}};
        }
        return result;
    }
    bool CompatibleFrame(const Json &metadata, const FiniteVolume &fv, real time, bool meansOnly)
    {
        if (!metadata.is_object() || !metadata.contains("frame"))
            return !fv.Motion().At(0).moving && !fv.PreparedGeometry().Immersed();
        try
        {
            auto expected = FrameMetadata(fv, time);
            auto stored = metadata["frame"];
            if (stored.value("passiveMaterial", std::string{}) != expected.value("passiveMaterial", std::string{}))
                return false;
            for (auto *frame : {&expected, &stored})
                if (frame->contains("immersedSizing"))
                    NormalizeCartesianInput(frame->at("immersedSizing").at("cartesian"));
            // Stationary means-only loads build new reconstruction operators.
            // The wall geometry, kinematics and immersed method still match.
            const bool rebuildConstraints = meansOnly && fv.Settings().immersedWall.Stationary();
            // Legacy immersed checkpoints always used the projected fit.
            if (expected.contains("immersed") &&
                (stored.value("immersedMethod", std::string("projected")) != expected["immersedMethod"] ||
                 stored.contains("immersedConstraints") != expected.contains("immersedConstraints") ||
                 (!rebuildConstraints && stored.contains("immersedConstraints") &&
                  nlohmann::json(stored.at("immersedConstraints")) != nlohmann::json(expected.at("immersedConstraints")))))
                return false;
            if (stored.contains("immersedSizing") != expected.contains("immersedSizing") ||
                (stored.contains("immersedSizing") && nlohmann::json(stored.at("immersedSizing")) != nlohmann::json(expected.at("immersedSizing"))) ||
                stored.contains("immersed") != expected.contains("immersed") ||
                (stored.contains("immersed") && nlohmann::json(stored.at("immersed")) != nlohmann::json(expected.at("immersed"))))
                return false;
            if (stored.at("convention") != expected["convention"] || stored.at("law") != expected["law"])
                return false;
            for (const auto *name : {"rotation_column_major", "translation"})
            {
                const auto &a = stored.at(name), &b = expected.at(name);
                if (!a.is_array() || a.size() != b.size())
                    return false;
                for (index j = 0; j < index(a.size()); ++j)
                {
                    const real x = a[j].get<real>(), y = b[j].get<real>();
                    if (!std::isfinite(x) || std::abs(x - y) > 32 * std::numeric_limits<real>::epsilon() * std::max(real(1), std::abs(y)))
                        return false;
                }
            }
            return true;
        }
        catch (const Json::exception &)
        {
            // The enclosing checkpoint validation rejects an invalid frame.
            return false;
        }
    }
    index StoredRows(const Serializer::SerializerBaseSSP &serializer, const std::string &name)
    {
        const auto previous = serializer->GetCurrentPath();
        serializer->GoToPath(name);
        int format = 0, ranks = 0;
        serializer->ReadInt("runtime_array_format", format);
        serializer->ReadInt("writer_ranks", ranks);
        index rows = 0;
        if (format >= 3)
            serializer->ReadIndex("rows_global", rows);
        else
        {
            serializer->GoToPath("rows");
            std::vector<index> counts;
            auto region = Serializer::ArrayGlobalOffset{ranks, 0};
            serializer->ReadIndexVector("size", counts, region);
            for (const auto count : counts)
            {
                DNDS_check_throw_info(count >= 0 && count <= INT64_MAX - rows, "invalid restart row count");
                rows += count;
            }
        }
        serializer->GoToPath(previous);
        DNDS_check_throw_info(rows >= 0, "negative restart row count");
        return rows;
    }
    std::optional<Runtime::Array<index>> OversetActivity(const FiniteVolume &fv, bool fullLeaves)
    {
        const auto &active = fv.PreparedGeometry().Activity();
        if (!active)
            return {};
        const auto read = active->AcquireRead();
        const auto view = read.HostView();
        std::optional<Runtime::Array<uint32_t>::ReadLease> ages;
        if (const auto &age = fv.PreparedGeometry().BackgroundAge())
            ages.emplace(age->Read());
        // Encode effective face roles and zones in material slot order. The
        // numerical rank and local offsets are deliberately absent.
        const bool compact = !fullLeaves && fv.PreparedGeometry().IsCartesian();
        const index rows = compact ? fv.PreparedGeometry().CartesianNumbering().Cells().NumOwned() : view.ownedCells;
        const auto leaf = [&](size_t i)
        { return compact ? fv.PreparedGeometry().CartesianNumbering().CellToLeaf(index(i)) : index(i); };
        return Runtime::BuildArrayRows<index>(rows, [&](size_t i)
                                              { return size_t(1 + 2 * view.CellFaces(leaf(i)).size() + bool(ages)); }, [&](size_t i, auto row)
                                              {
                const auto cell = leaf(i);
                row[0]=view.IsActive(cell);
                size_t column=1;
                for (const auto &face:view.CellFaces(cell))
                {
                    row[column++]=index(face.kind);
                    row[column++]=face.zone;
                }
                if (ages) row[column]=ages->View()(cell,0); });
    }
    Runtime::Array<index> CellIds(const Domain &domain, bool fullLeaves)
    {
        const auto &cells = domain.Discretization().Metrics().Cells();
        const auto &geometry = domain.Discretization().PreparedGeometry();
        const index rows = fullLeaves && geometry.IsCartesian() ? geometry.CartesianNumbering().Leaves().NumOwned() : cells.NumOwned();
        Runtime::Array<index> ids(Runtime::RowLayout::Dense(rows, 1));
        auto write = ids.Write();
        domain.Discretization().PreparedGeometry().VisitSource([&](const auto &source)
                                                               {
            using Source = std::decay_t<decltype(source)>;
            if constexpr (std::is_same_v<Source, ssp<Geom::UnstructuredMesh>>)
                for (index cell = 0; cell < rows; ++cell)
                    write.View()(cell, 0) = source->OriginalEntityId(Geom::EntityKind::Cell, cell);
            else
            {
                constexpr int dim = std::is_same_v<Source, CartesianDomainSource<2>> ? 2 : 3;
                const auto &tree = source.space.Mesh().Topology();
                const Geom::DyadicTree::SfcCodec<dim> identity(tree.Topology().Height(), Geom::DyadicTree::SfcOrdering::Morton);
                for (index cell = 0; cell < rows; ++cell)
                {
                    DNDS_check_throw_info(source.numbering, "Cartesian checkpoint requires numerical numbering");
                    const auto leaf = fullLeaves ? cell : source.numbering->CellToLeaf(cell);
                    DNDS_check_throw_info(leaf >= 0 && leaf < tree.OwnedCount(), "Cartesian checkpoint cell has no owned leaf");
                    const auto code = identity.Interval(tree.OwnedNode(leaf)).begin;
                    DNDS_check_throw_info(code <= uint64_t(INT64_MAX), "Cartesian checkpoint cell identity overflow");
                    write.View()(cell, 0) = index(code);
                }
            } });
        return ids;
    }

    namespace
    {
        template <int dim>
        MeshEnvelope DescribeCartesian(const CartesianDomainSource<dim> &source)
        {
            const auto &mesh = source.space.Mesh();
            const auto &tree = mesh.Topology();
            const auto height = tree.Topology().Height();
            const Geom::DyadicTree::SfcCodec<dim> identity(height, Geom::DyadicTree::SfcOrdering::Morton);
            const auto geometryRead = mesh.AcquireRead();
            const auto geometry = geometryRead.HostView();
            const auto solidRead = source.solid.AcquireRead();
            const auto solid = solidRead.HostView();
            MeshEnvelope envelope;
            envelope.algorithm = "cartesian-leaf-solid-fnv1a64-mix-v1";
            const auto &summary = source.solid.Summary();
            // Cartesian nodes/faces are derived topology, not persistent
            // archived entities. Full keys and resolved patches bind their
            // geometry; only owned leaf cardinality is a stored entity count.
            envelope.globalCounts = {0, index(summary.cells[0] + summary.cells[1] + summary.cells[2]), 0};
            for (index cell = 0; cell < tree.OwnedCount(); ++cell)
            {
                const auto key = tree.OwnedNode(cell);
                const auto &record = solid.Record(cell);
                std::vector<index> row{dim, index(height), index(key.level)};
                for (auto anchor : key.anchor)
                    row.push_back(index(anchor));
                row.insert(row.end(), {index(record.kind), record.body, record.zone});
                std::vector<std::array<index, 4>> patches;
                for (const auto &face : solid.faces.CellFaces(cell))
                    if (face.kind != Geom::TreeOverset::ActiveFaceKind::Neighbor)
                    {
                        const auto route = geometry.FaceInCell(cell, face.face, face.slot);
                        patches.push_back({route.boxSide, route.subface, index(face.kind), face.zone});
                    }
                std::sort(patches.begin(), patches.end());
                for (const auto &patch : patches)
                    row.insert(row.end(), patch.begin(), patch.end());
                envelope.localHashes[0] ^= DNDS::IO::ContentHash(identity.Interval(key).begin, row.data(), row.size() * sizeof(index));
            }
            if (tree.Rank() == 0)
            {
                std::array<index, 3 + 2 * dim> policy{};
                policy[0] = dim;
                policy[1] = height;
                policy[2] = mesh.Periodic().Mask();
                for (int side = 0; side < 2 * dim; ++side)
                    policy[3 + side] = mesh.BoundaryZones()[side];
                envelope.localHashes[0] ^= DNDS::IO::ContentHash(uint64_t(-1), policy.data(), sizeof(policy));
                std::array<real, 1 + dim + dim * dim> coordinates{};
                coordinates[0] = mesh.Root().side;
                for (int axis = 0; axis < dim; ++axis)
                {
                    coordinates[1 + axis] = mesh.Root().origin[axis];
                    for (int other = 0; other < dim; ++other)
                        coordinates[1 + dim + dim * axis + other] = mesh.Root().axes[axis][other];
                }
                for (auto &value : coordinates)
                    if (value == 0)
                        value = 0;
                envelope.localHashes[1] = DNDS::IO::ContentHash(uint64_t(-1), coordinates.data(), sizeof(coordinates));
            }
            return envelope;
        }
    }
    // The hash binds cell-local slots to persistent cell IDs. XOR of independently
    // hashed rows is invariant under both local permutation and redistribution.
    MeshEnvelope DescribeMesh(const Domain &domain, bool legacyRows)
    {
        if (domain.Discretization().PreparedGeometry().IsCartesian())
        {
            DNDS_check_throw_info(!legacyRows, "Cartesian restart requires a leaf/solid hash envelope");
            return domain.Discretization().PreparedGeometry().VisitSource([](const auto &source) -> MeshEnvelope
                                                                          {
                using Source = std::decay_t<decltype(source)>;
                if constexpr (!std::is_same_v<Source, ssp<Geom::UnstructuredMesh>>)
                    return DescribeCartesian(source);
                else
                {
                    DNDS_check_throw_info(false, "Cartesian checkpoint source changed");
                    return {};
                } });
        }
        const auto &mesh = domain.Discretization().Mesh();
        // The metric read pins the same facade publication and its CellFlux
        // groups. Borrow only while this scope prevents mesh replacement.
        auto read = domain.Discretization().Metrics().AcquireRead({domain.Discretization().Device(), nullptr});
        const auto state = mesh.CurrentNativeState();
        const auto view = state->BorrowHostView();
        std::vector<size_t> topologySizes, coordinateSizes;
        if (legacyRows)
            for (index iCell = 0; iCell < view.NumCell(); ++iCell)
            {
                topologySizes.push_back(4 + 2 * view.CellNodes(iCell).size() + 3 * view.CellFaces(iCell).size());
                coordinateSizes.push_back(3 * view.CellNodes(iCell).size());
            }
        MeshEnvelope envelope{Runtime::Array<index>(Runtime::RowLayout::Ragged(topologySizes)),
                              Runtime::Array<real>(Runtime::RowLayout::Ragged(coordinateSizes)),
                              Runtime::Array<real>(Runtime::RowLayout::Dense(1, view.IsPeriodic() ? 45 : 0))};
        if (view.IsPeriodic())
        {
            auto transforms = envelope.periodicTransforms.Write();
            const auto periodic = view.Periodic();
            for (int axis = 1; axis <= 3; ++axis)
                for (int d = 0; d < 3; ++d)
                {
                    const int base = (axis - 1) * 15;
                    transforms.View()(0, base + d) = periodic.translation[axis].map()[d];
                    transforms.View()(0, base + 3 + d) = periodic.rotationCenter[axis].map()[d];
                    for (int k = 0; k < 3; ++k)
                        transforms.View()(0, base + 6 + 3 * d + k) = periodic.rotation[axis].map()(d, k);
                }
        }
        std::array<uint64_t, 2> hashes{};
        std::vector<index> cellTopology;
        std::vector<real> cellCoordinates;
        auto topology = envelope.topology.Write();
        auto coordinates = envelope.coordinates.Write();
        std::vector<Geom::NodePeriodicBits> faceBits;
        for (index iCell = 0; iCell < view.NumCell(); ++iCell)
        {
            const auto nodes = view.CellNodes(iCell), faces = view.CellFaces(iCell);
            auto element = view.GetCellElement(iCell);
            cellTopology.resize(4 + 2 * nodes.size() + 3 * faces.size());
            cellCoordinates.resize(3 * nodes.size());
            auto &row = cellTopology;
            row[0] = index(view.GetCellInfo(iCell).getElemType());
            row[1] = view.GetCellZone(iCell);
            row[2] = nodes.size();
            row[3] = faces.size();
            for (rowsize slot = 0; slot < rowsize(nodes.size()); ++slot)
            {
                row[4 + 2 * slot] = mesh.OriginalEntityId(Geom::EntityKind::Node, nodes[slot]);
                row[5 + 2 * slot] = view.IsPeriodic() ? index(uint8_t(view.CellNodePeriodicBits(iCell)[slot])) : 0;
                const auto point = view.GetCoordNodeOnCell(iCell, slot);
                for (int d = 0; d < 3; ++d)
                    cellCoordinates[3 * slot + d] = point[d] == 0 ? 0 : point[d];
            }
            for (rowsize slot = 0; slot < rowsize(faces.size()); ++slot)
            {
                const auto iFace = faces[slot], other = view.CellFaceOther(iCell, iFace, slot);
                const index offset = 4 + 2 * nodes.size() + 3 * slot;
                // A periodic face's main/donor zone and cell2face bits
                // describe its selected stored image. Native topology
                // selects that image from ordered parents; a new partition
                // may select the complementary image. Archive physical
                // axis identity and the cell's own face-node frame instead.
                row[offset] = CanonicalPeriodicZone(view.GetFaceZone(iFace));
                row[offset + 1] = other == UnInitIndex ? UnInitIndex : mesh.OriginalEntityId(Geom::EntityKind::Cell, other);
                uint8_t frame = 0;
                if (view.IsPeriodic())
                {
                    faceBits.resize(element.ObtainFace(slot).GetNumNodes());
                    element.ExtractFaceNodes(slot, view.CellNodePeriodicBits(iCell), faceBits);
                    frame = 7;
                    for (const auto bit : faceBits)
                        frame &= uint8_t(bit);
                }
                row[offset + 2] = frame;
            }
            const auto id = mesh.OriginalEntityId(Geom::EntityKind::Cell, iCell);
            hashes[0] ^= DNDS::IO::ContentHash(id, row.data(), row.size() * sizeof(index));
            hashes[1] ^= DNDS::IO::ContentHash(id, cellCoordinates.data(), cellCoordinates.size() * sizeof(real));
            if (legacyRows)
            {
                std::copy(row.begin(), row.end(), topology.View()[iCell].data());
                std::copy(cellCoordinates.begin(), cellCoordinates.end(), coordinates.View()[iCell].data());
            }
        }
        if (view.IsPeriodic() && mesh.getMPI().rank == 0)
        {
            const auto t = envelope.periodicTransforms.Read();
            hashes[1] ^= DNDS::IO::ContentHash(uint64_t(-1), t.View().data, 45 * sizeof(real));
        }
        envelope.localHashes = hashes;
        envelope.globalCounts = {mesh.NumNodeGlobal(), mesh.NumCellGlobal(), mesh.NumBndGlobal()};
        return envelope;
    }

    Json GlobalMeshHashes(const MeshEnvelope &envelope, const MPIInfo &mpi)
    {
        auto hashes = envelope.localHashes;
        MPI::AllreduceInPlace<MPI::Reduction::BitXor>(MPI::ContiguousView<uint64_t>{hashes.data(), hashes.size()}, mpi.comm);
        return MeshHashes(envelope, hashes);
    }

    Json MeshHashes(const MeshEnvelope &envelope, const std::array<uint64_t, 2> &hashes)
    {
        return {{"algorithm", envelope.algorithm}, {"nodes", envelope.globalCounts[0]}, {"cells", envelope.globalCounts[1]}, {"boundaries", envelope.globalCounts[2]}, {"topology", hashes[0]}, {"coordinates", hashes[1]}};
    }
    bool SameRows(const Runtime::Array<real> &left, const Runtime::Array<real> &right)
    {
        if (left.RowCount() != right.RowCount())
            return false;
        auto a = left.Read(), b = right.Read();
        for (index iRow = 0; iRow < left.RowCount(); ++iRow)
        {
            if (left.RowSize(iRow) != right.RowSize(iRow))
                return false;
            for (index j = 0; j < left.RowSize(iRow); ++j)
                if (a.View()(iRow, j) != b.View()(iRow, j))
                    return false;
        }
        return true;
    }
    std::string RowDifference(const Runtime::Array<real> &left, const Runtime::Array<real> &right, const Runtime::Array<index> &ids)
    {
        if (left.RowCount() != right.RowCount())
            return fmt::format("row counts {} != {}", left.RowCount(), right.RowCount());
        const auto a = left.Read(), b = right.Read();
        const auto labels = ids.Read();
        for (index iRow = 0; iRow < left.RowCount(); ++iRow)
        {
            if (left.RowSize(iRow) != right.RowSize(iRow))
                return fmt::format("cell {} widths {} != {}", labels.View()(iRow, 0), left.RowSize(iRow), right.RowSize(iRow));
            for (index j = 0; j < left.RowSize(iRow); ++j)
                if (a.View()(iRow, j) != b.View()(iRow, j))
                    return fmt::format("cell {} slot {}: {} != {}", labels.View()(iRow, 0), j, a.View()(iRow, j), b.View()(iRow, j));
        }
        return {};
    }
    std::string TopologyDifference(const Runtime::Array<index> &left, const Runtime::Array<index> &right,
                                   const Runtime::Array<index> &ids, bool legacyFaceImage)
    {
        if (left.RowCount() != right.RowCount())
            return "topology row counts differ";
        const auto a = left.Read(), b = right.Read(), labels = ids.Read();
        for (index iRow = 0; iRow < left.RowCount(); ++iRow)
        {
            if (left.RowSize(iRow) != right.RowSize(iRow))
                return fmt::format("cell {} topology widths differ", labels.View()(iRow, 0));
            const index faceStart = 4 + 2 * b.View()(iRow, 2);
            for (index j = 0; j < left.RowSize(iRow); ++j)
            {
                index stored = a.View()(iRow, j), current = b.View()(iRow, j);
                if (j >= faceStart)
                {
                    const index field = (j - faceStart) % 3;
                    if (field == 0)
                    {
                        stored = CanonicalPeriodicZone(stored);
                        current = CanonicalPeriodicZone(current);
                    }
                    if (field == 2 && legacyFaceImage)
                    {
                        // Old archives stored a partition-dependent face
                        // image gauge, not a physical mesh invariant. Cell
                        // node IDs/bits/coordinates, neighbor IDs, periodic
                        // axis and global transformations remain exact.
                        if (stored < 0 || stored > 7)
                            return "invalid legacy periodic image bits";
                        continue;
                    }
                }
                if (stored != current)
                    return fmt::format("cell {} slot {}: {} != {}", labels.View()(iRow, 0), j, stored, current);
            }
        }
        return {};
    }
}
