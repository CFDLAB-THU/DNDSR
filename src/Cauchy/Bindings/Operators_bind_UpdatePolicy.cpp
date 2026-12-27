#include "Cauchy/Bindings/Operators_bind.hpp"
#include "Cauchy/Implicit/NonlinearSolve.hpp"
#include "Cauchy/Core/StageCoordinator.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "DNDS/MPI/Failure.hpp"

#include <thread>

namespace DNDS::Cauchy::Bindings
{
    namespace py = pybind11;

    namespace
    {
        // Simulation owns the sessions and interface publications. Only the
        // MPI controller thread may use this handle, during this policy call.
        class PythonGroup
        {
            using Handle = std::reference_wrapper<NonlinearSolveGroup>;
            std::weak_ptr<Handle> _group;
            std::thread::id _thread = std::this_thread::get_id();

        public:
            explicit PythonGroup(const std::shared_ptr<Handle> &group) : _group(group) {}
            NonlinearSolveGroup &Get() const
            {
                DNDS_check_throw_info(std::this_thread::get_id() == _thread,
                                      "nonlinear group belongs to the MPI controller thread");
                auto group = _group.lock();
                DNDS_check_throw_info(group, "Python nonlinear group has expired");
                return group->get();
            }
        };

        class PythonUpdatePolicy final : public UpdatePolicy
        {
            UpdatePolicyDescriptor _descriptor;

        public:
            explicit PythonUpdatePolicy(UpdatePolicyDescriptor descriptor) : _descriptor(std::move(descriptor)) {}
            const UpdatePolicyDescriptor &Descriptor() const override { return _descriptor; }
            void Solve(NonlinearSolveGroup &group) const override
            {
                py::gil_scoped_acquire acquire;
                try
                {
                    auto lifetime = std::make_shared<std::reference_wrapper<NonlinearSolveGroup>>(group);
                    auto policies = py::module_::import("DNDSR.Cauchy.implicit");
                    policies.attr(_descriptor.coupledStages == 1 ? "_solve_single_stage_group"
                                                                 : "_solve_ditr_domain_group")(PythonGroup(lifetime));
                }
                catch (...)
                {
                    MPI::AbortCaught(group.communication ? group.communication->Communicator() : MPI_COMM_NULL,
                                     "registered Python nonlinear policy failed");
                }
            }
        };
    }

    void BindUpdatePolicies(py::module_ &m)
    {
        using Released = py::call_guard<py::gil_scoped_release>;
        m.def("_prepare_python_step", [](Domain &domain, real dt)
        {
            // Reject an invalid borrowed domain before the fatal MPI boundary.
            StageCoordinator::RequireStandaloneStep(domain);
            const auto comm = domain.Communicator();
            MPI::SolverFailureScope failure(comm);
            try
            {
                return StageCoordinator(domain).PrepareStandalone(dt, [](const UpdatePolicyDescriptor &descriptor)
                {
                    DNDS_check_throw_info(descriptor.name == "singleStageImplicit" ||
                                              descriptor.name == "ditrSequential2Stage" ||
                                              descriptor.name == "pythonSingleStageImplicit" ||
                                              descriptor.name == "pythonDITRSequential2Stage",
                                          "unsupported Python stage policy");
                    return std::make_shared<PythonUpdatePolicy>(descriptor);
                });
            }
            catch (...)
            {
                MPI::AbortCaught(comm, "Python Cauchy stage policy failed");
            }
        }, Released{});
        py::class_<PythonGroup>(m, "_NonlinearDomainGroup")
            .def_property_readonly("local_domains",
                                   [](const PythonGroup &g)
        {
            return g.Get().domains.size();
        })
            .def("begin_iteration",
                 [](const PythonGroup &g)
        {
            return g.Get().BeginIteration();
        }, Released{})
            .def("refresh_interfaces",
                 [](const PythonGroup &g, int stage, index iteration)
        {
            g.Get().RefreshInterfaces(stage, iteration);
        }, Released{})
            .def("finish_interfaces",
                 [](const PythonGroup &g)
        {
            g.Get().FinishInterfaces();
        }, Released{})
            .def("observe_all",
                 [](const PythonGroup &g)
        {
            g.Get().ObserveAll();
        }, Released{})
            .def("correct",
                 [](const PythonGroup &g)
        {
            g.Get().Correct();
        }, Released{})
            .def("advance_coupled_stage",
                 [](const PythonGroup &g, int stage)
        {
            g.Get().AdvanceCoupledStage(stage);
        }, Released{})
            .def("agree_terminal",
                 [](const PythonGroup &g)
        {
            return g.Get().AgreeTerminal();
        }, Released{})
            .def("publish_iteration",
                 [](const PythonGroup &g, bool terminal)
        {
            return g.Get().PublishIteration(terminal);
        }, Released{})
            .def("finish_ditr_iteration", [](const PythonGroup &g)
        {
            return g.Get().FinishDITRIteration();
        }, Released{});

        using Observation = NonlinearDetail::ResidualObservation;
        for (auto descriptor :
             {UpdatePolicyDescriptor{"pythonSingleStageImplicit", 1, Observation::BeforeUpdate, false, 1, true},
              UpdatePolicyDescriptor{"pythonDITRSequential2Stage", 2, Observation::AfterUpdate, true, 1, true}})
            UpdatePolicyRegistry::Register(descriptor, [descriptor]
            {
                return std::make_unique<PythonUpdatePolicy>(descriptor);
            });
    }
}
