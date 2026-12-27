#pragma once

#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/Discretization/BoundaryFluxIntegral.hpp"
#include "Cauchy/IO/BoundaryName.hpp"
#include "Cauchy/Geometry/OversetSizingProgress.hpp"
#include "Cauchy/Implicit/NonlinearSolver.hpp"
#include "DNDS/IO/CsvLog.hpp"

#include <map>
#include <optional>
#include <tuple>

namespace spdlog
{
    class logger;
}

namespace DNDS::Cauchy
{
    /// Compact numeric CSV row. Column meaning lives in the file header and
    /// run manifest; absent values serialize as an empty cell, never false zero.
    class ProgressRow
    {
        friend class ProgressHistory;
        CsvRow _row;
        explicit ProgressRow(CsvRow row) : _row(std::move(row)) {}

    public:
        void Set(const std::string &name, const std::string &value);
        void Set(const std::string &name, real value);
        void Set(const std::string &name, index value);
        void Set(const std::string &name, uint64_t value);
    };

    /// One per-domain segmented detailed history, written only by that domain's
    /// root. The stable header is repeated once per segment for concatenation.
    class ProgressHistory
    {
        std::vector<std::string> _columns;
        CsvLog _log;
        int _precision = 10;
        std::function<void(const CsvRow &)> _retain;

    public:
        ProgressHistory(CsvSchema schema, std::string bare, index segmentRows, int precision,
                        std::optional<CsvLogPosition> resume = std::nullopt,
                        std::function<void(const CsvRow &)> retain = {});
        ProgressRow NewRow() const { return ProgressRow(_log.MakeRow()); }
        void Write(const ProgressRow &row);
        void Flush();
        CsvLogPosition Position() const { return _log.Position(); }
        const std::vector<std::string> &Columns() const { return _columns; }
    };

    /// Local operational logger. Scientific history/checkpoints never pass
    /// through spdlog. The default implementation is synchronous so teardown
    /// has no hidden worker lifetime. CLI and plain-text event files share
    /// messages; only the terminal sink adds color/emphasis.
    class OperationalLogger
    {
        std::shared_ptr<spdlog::logger> _logger, _console;
        int _globalRank = 0;

    public:
        struct TerminalStyle
        {
            std::string bold, red, green, yellow, orange, cyan, reset;
        };

    private:
        TerminalStyle _style;

    public:
        /// Domain progress writers may be nonzero world ranks. Grant their
        /// console sink explicitly; this does not change per-rank file naming
        /// or perform a collective. Progress cadence remains controller-owned.
        OperationalLogger(const OutputSettings &settings, int globalRank,
                          bool domainProgressWriter = false);
        ~OperationalLogger();
        void Info(const std::string &message);
        void Warn(const std::string &message);
        void Error(const std::string &message);
        /// Styled terminal row plus byte-clean event/diagnostic row.
        void Progress(const std::string &styled, const std::string &plain);
        const TerminalStyle &Style() const { return _style; }
        void Flush();
    };

    std::vector<std::string> EquationComponentNames(const EquationSchema &schema);
    CsvSchema DetailedHistorySchema(const EquationSchema &schema, bool stateBounds = true);
    CsvSchema BoundaryFluxHistorySchema(const EquationSchema &schema);
    std::vector<std::string> DetailedHistoryColumns(const EquationSchema &schema);

    enum class ProgressRecordStatus : index
    {
        NonlinearIteration = 0,
        ImplicitStageEnd = 1,
        AcceptedStepEnd = 2
    };
    struct ProgressLocation
    {
        uint64_t step = 0;
        index stage = -1, coupledStage = -1, iteration = -1, attempt = 0;
        real time = 0, dt = 0, wall = 0;
        bool steady = false;
    };
    /// Assembly totals are global and repeated per domain. Linear work is
    /// the domain writer's rank-local count on its current graph.
    struct MovingStepProgress
    {
        index owned = 0, active = 0, fresh = 0, retired = 0, refined = 0, coarsened = 0;
        std::optional<uint64_t> oversetEpoch;
        real initialRMS = 0, endpointRMS = 0;
        index repairIterations = 0;
        bool repartitioned = false;
        uint64_t migratedForegroundCells = 0;
        OversetSizingProgress sizing;
    };

    struct AcceptedStepProgress
    {
        std::array<real, 14> diagnostics{};
        std::vector<real> residual;
        std::vector<real> stateBounds;
        real pseudoCFL = 0;
        index faceFallbacks = 0, retries = 0, implicitStages = 0, nonlinearIterations = 0, linearIterations = 0;
        index cappedStages = 0;
        std::optional<MovingStepProgress> motion;
        std::optional<uint64_t> rankSolves;
        index coupledIterations = 0, timePPLimitedCells = 0;
        std::array<real, 5> positivity{};
        real coupledResidualTargetRatio = 0, timePPMinimumAlpha = 1;
        /// Domain-root elapsed time from the first attempt through acceptance,
        /// including retries/iteration output, excluding accepted-step I/O and
        /// diagnostics. This is not a collective maximum or a device timer.
        real stepWallSeconds = 0;
        bool timeGrowthLimited = false;
        std::vector<BoundaryFluxIntegral> boundaryFluxes;
    };

    struct BoundaryFluxSinkConfig
    {
        BoundaryIntegrationSpec spec;
        std::string barePath;
        std::optional<CsvLogPosition> resume;
        std::function<void(int zone, const CsvRow &)> retain;
    };

    /// The one construction point for detailed CSV and ordinary CLI progress.
    /// Numerical callbacks only CaptureIteration into memory. FlushIterations,
    /// StageEnd and StepEnd run at a safe frontend boundary after collective
    /// operators return, so sink failure cannot strand peers inside a solve.
    class ProgressOutputController
    {
        struct Captured
        {
            ProgressLocation location;
            NonlinearProgress progress;
        };
        EquationSchema _schema;
        OutputSettings _settings;
        std::string _domain;
        bool _writer = false;
        std::shared_ptr<OperationalLogger> _logger;
        std::unique_ptr<ProgressHistory> _history;
        struct BoundarySink
        {
            BoundaryIntegrationSpec spec;
            std::unique_ptr<ProgressHistory> history;
        };
        std::vector<BoundarySink> _boundarySinks;
        ProgressLocation _attempt;
        std::vector<Captured> _captured;
        std::map<std::tuple<uint64_t, index, index>, std::pair<real, index>> _stageTiming;
        ProgressRow Base(const ProgressLocation &location, ProgressRecordStatus status) const;
        void FillResiduals(ProgressRow &row, const std::vector<real> &residual) const;
        void FillStateBounds(ProgressRow &row, const std::vector<real> &bounds) const;
        void FillNonlinear(ProgressRow &row, const NonlinearProgress &progress) const;
        void WriteBoundaryFluxes(const ProgressLocation &location, ProgressRecordStatus status,
                                 const std::vector<BoundaryFluxIntegral> &fluxes);
        void ConsoleNonlinear(const ProgressLocation &location, const NonlinearProgress &progress,
                              real stageAverage) const;

    public:
        ProgressOutputController(EquationSchema schema, OutputSettings settings, std::string domain,
                                 std::string bareHistory, bool writer,
                                 std::shared_ptr<OperationalLogger> logger,
                                 std::optional<CsvLogPosition> resume = std::nullopt,
                                 std::function<void(const CsvRow &)> retain = {},
                                 std::vector<BoundaryFluxSinkConfig> boundarySinks = {});
        void UpdateSettings(const OutputSettings &settings) { _settings = settings; }
        void BeginAttempt(ProgressLocation location);
        /// Capture the frontend's elapsed wall time at observation, not the
        /// attempt-start time or the later sink-flush time.
        void CaptureIteration(const NonlinearProgress &progress, real wall);
        /// A due snapshot prints its row when implicit console reporting is
        /// enabled, even if its ordinary cadence skips this update.
        void FlushIterations(bool snapshotDue = false);
        void StageEnd(ProgressLocation location, const NonlinearIterationReport &report);
        void StepEnd(ProgressLocation location, const AcceptedStepProgress &progress, bool forceHistory = false,
                     bool printConsole = true);
        void Flush();
        /// Valid only on the designated history writer after Flush.
        CsvLogPosition HistoryPosition() const;
        std::map<std::string, CsvLogPosition> BoundaryHistoryPositions() const;
    };
}
