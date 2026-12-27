"""Run reviewed host entries through the strict communication checker from the DNDSR root."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def checked_source(commands, source):
    source = Path(source).resolve()
    # A nearby command inferred by ClangTool cannot establish coverage.
    matches = [row for row in commands if (Path(row['directory']) / row['file']).resolve() == source]
    if not source.is_file() or len(matches) != 1:
        raise ValueError(f'expected one host compilation command for {source}, found {len(matches)}')
    return source


def check_unit(args, commands, source, selector, roots, options):
    source = checked_source(commands, source)
    result = subprocess.run([str(args.checker.resolve()), '--annotated-only', '--fail-on-findings',
                             '--root-filter=' + selector, *options, '-p', str(args.database.resolve()),
                             str(source)], text=True, stdout=subprocess.PIPE)
    lines = result.stdout.splitlines()
    for line in lines:
        if not line.startswith('EFFECT-OWNER '):
            print(line)
    if result.returncode:
        return result.returncode
    # Filters select substrings. Check each exact symbol *and* its defining
    # file so an absent annotation, moved helper or overload cannot slip by.
    found = [line for line in lines if line.startswith('ROOT ')]
    if (len(found) != len(roots)
            or not all(any(line.startswith(f'ROOT {Path(path).resolve()}:') and line.endswith(' ' + symbol)
                           for line in found) for symbol, path in roots.items())
            or not any(line.startswith('SUMMARY ') and ' findings=0 ' in line for line in lines)):
        raise ValueError(f'incomplete checker coverage for {selector} in {source}')
    return 0


def check_group_callbacks(args, commands):
    """Follow typed per-domain callbacks through the FV providers to Runtime in a single graph."""
    ns = 'DNDS::Cauchy::'
    directory = Path('src/Cauchy/Discretization')
    providers = {
        directory / 'FiniteVolume.cpp': ns + 'FiniteVolumePreparation::BuildImpl',
        directory / 'FiniteVolume_Placement.cpp': ns + 'FiniteVolume::Placed',
        directory / 'FiniteVolume_WorkspaceFactory.cpp': ns + 'SpatialPreparation::Prepare',
        directory / 'FiniteVolume_Evaluation.cpp': ns + 'SpatialBatch::Run',
        directory / 'FiniteVolume_Flux.cpp': ns + 'FiniteVolume::EvaluateFlux',
        directory / 'FiniteVolume_PreparedResidual.cpp': ns + 'FiniteVolume::SubmitPreparedResidual',
        Path('src/Cauchy/Core/HistoryBatch.cpp'): ns + 'HistoryBatch::Measure',
        Path('src/Cauchy/Core/StageCoordinator.cpp'): ns + 'StageCoordinator::PrepareGroup',
        Path('src/Cauchy/Core/Domain_ImplicitStep.cpp'): ns + 'DomainInitialization::BindMovingStage',
        Path('src/Cauchy/Core/Simulation_Immersed.cpp'): ns + 'HistoryBatch::ObserveImmersed',
        Path('src/Cauchy/IO/OutputCoordinator.cpp'): ns + 'OutputCoordinator::Data::InternalSnapshot',
        Path('src/Cauchy/IO/AsyncOutput.cpp'): ns + 'AsyncOutput::SubmitInternalPrepared',
        directory / 'ImmersedWall.cpp': ns + 'ImmersedTrace::Prepare',
        directory / 'ImmersedColumnSearch.cpp': ns + 'ImmersedColumnPlan::Prepare',
        directory / 'ImmersedFluxProjection.cpp': ns + 'PrepareFluxProjection',
        directory / 'ImmersedReceivers.cpp': ns + 'ImmersedObservations::ImmersedObservations',
        directory / 'ImmersedColumns.cpp': ns + 'ImmersedColumnFields::MatchReady',
        directory / 'ImmersedObservations.cpp': ns + 'ImmersedObservations::MeasureLocal',
        directory / 'FiniteVolume_HostWallColumns.cpp': ns + 'FiniteVolume::Workspace::PrepareHostWallColumns',
        directory / 'FiniteVolume_RHSQueued.cpp': ns + 'FiniteVolume::Workspace::PrepareWallBuffers',
        Path('src/Cauchy/Boundary/WallRaySearch.cpp'): ns + 'WallModel::BuildWallRayBatch',
        Path('src/DNDS/Runtime/Communication/RowTransfer.cpp'): 'DNDS::Runtime::FixedBindingBatch::Prepare',
        Path('src/DNDS/Runtime/Communication/RowTransfer_Route.cpp'): 'DNDS::Runtime::RowTransferPlan::KnownGroups',
    }
    wall_files = {
        directory / 'FiniteVolume_HostWallColumns.cpp': ('::HostWallColumns::HostWallColumns',),
        Path('src/Cauchy/Boundary/WallRaySearch.cpp'): ('::Rays::March',),
        directory / 'ImmersedColumns.cpp': tuple('::ImmersedColumnFields::' + method for method in
                                                 ('PackPolynomial', 'MatchReady', 'ProjectReady')),
        directory / 'ImmersedObservations.cpp': ('::ImmersedObservations::MeasureLocal',),
        directory / 'PreparedFluxInput.hpp': ('::FiniteVolumeDetail::PreparedFluxInput',),
    }
    sources = [str(checked_source(commands, path)) for path in providers]
    # A coordinator may wait after posting the entire batch. Restrict the
    # prohibition to the loop. Phase records check definition coverage only.
    compile_halos = ns + 'SpatialPreparation::CompileHalos'
    result = subprocess.run([str(args.checker.resolve()), '--annotated-only', '--jobs=3',
                             '--forbid-loop-waits=DNDS::Geom::Setup::PrepareGroups',
                             '--forbid-loop-waits=' + ns + 'FiniteVolumePreparation::BuildImpl',
                             '--forbid-loop-waits=' + ns + 'HistoryBatch::Measure',
                             '--forbid-loop-waits=' + ns + 'StageCoordinator::Visit',
                             '--forbid-loop-waits=' + ns + 'OutputCoordinator::Data::InternalSnapshot',
                             '--forbid-loop-waits=' + compile_halos,
                             '--phase-owner=' + compile_halos,
                             *('--root-file=' + str(path.resolve()) for path in wall_files),
                             *('--phase-owner=' + name for name in providers.values()),
                             '-p', str(args.database.resolve()), *sources], text=True, stdout=subprocess.PIPE)
    lines = result.stdout.splitlines()
    for line in lines:
        if line.startswith('PHASE-OWNER '):
            break
        print(line)
    if result.returncode:
        return result.returncode
    for path, name in providers.items():
        if not any(line.startswith(f'PHASE-OWNER {path.resolve()}:') and line.endswith(' ' + name)
                   for line in lines):
            raise ValueError(f'missing provider definition for {name} in {path}')
    if 'LOOP-GATE rejected=0 unmatched=0' not in lines:
        raise ValueError('missing per-slot wall setup checks')

    # A helper can accidentally take a provider even without using it.
    # Also inspect the annotated local wall operators, including constructors
    # reached through standard-library factories outside the parsed graph.
    local = set()
    for path, required in wall_files.items():
        roots = {line.split(' ', 2)[2] for line in lines if line.startswith(f'ROOT {path.resolve()}:')}
        for suffix in required:
            if not any(name.endswith(suffix) for name in roots):
                raise ValueError(f'missing local operator {suffix} in {path}')
        local.update(roots)
    # The graph is seeded solely by the wall operators. A shared helper can
    # have just one shortest witness, irrespective of how many roots use it.
    effects = [line for line in lines if line.startswith('EFFECT ')]
    for effect in effects:
        print(effect)
    print(f'WALL-OPERATORS roots={len(local)} effects={len(effects)}')
    return int(bool(effects))


def check_phase_order(lines, providers, joins, *, in_flight=None):
    """Check ordered calls and reject extra waits while independent work is pending.

    Each guarded start maps to (end, permitted blocking providers). An end
    of None protects the rest of a submitter that returns outstanding work.
    PHASE-WAIT follows helpers across the parsed translation units. An
    individual start can itself contain admission checks before posting.
    """
    in_flight = in_flight or {}
    for name, windows in in_flight.items():
        if name not in providers or not windows.keys() <= set(providers[name][1]):
            raise ValueError(f'unknown guarded phase or start in {name}')
    seen = set()
    owner = None
    calls = []
    pending = None
    for i, line in enumerate(lines):
        if line.startswith('PHASE-UNMATCHED '):
            raise ValueError(line)
        if line.startswith(('PHASE-OWNER ', 'PHASE-SUMMARY ')):
            if owner is not None:
                expected = providers[owner][1]
                if calls != expected:
                    raise ValueError(f'missing or reordered calls for {owner}: {calls}, expected {expected}')
                if pending and pending[0] is not None:
                    raise ValueError(f'missing completion in {owner}: {pending[0]}')
                seen.add(owner)
                owner = None
                pending = None
            if line.startswith('PHASE-SUMMARY '):
                break
            _, site, owner = line.split(' ', 2)
            if owner not in providers:
                raise ValueError(f'unexpected phase {owner}')
            if not site.startswith(str(providers[owner][0].resolve()) + ':'):
                raise ValueError(f'wrong definition for {owner} at {site}')
            calls = []
        elif owner is not None and line.startswith('PHASE-CALL '):
            _, site, target = line.split(' ', 2)
            if target in providers[owner][1] or target in joins:
                calls.append(target)
            if pending and target == pending[0]:
                pending = None
            # reportPhases emits any wait witness immediately after the
            # call. Calls sharing a macro expansion can have the same site.
            if pending and target not in pending[1] and i + 1 < len(lines) and lines[i + 1].startswith('PHASE-WAIT '):
                raise ValueError(f'unexpected wait through {target} in {owner} at {site}')
            guard = in_flight.get(owner, {}).get(target)
            if guard:
                if pending:
                    raise ValueError(f'invalid submission interval in {owner}: {target}')
                pending = guard
    else:
        raise ValueError('missing phase summary')
    if seen != providers.keys():
        raise ValueError(f'missing phase definitions: {providers.keys() - seen}')


def check_migrations(args, commands):
    """Check the two independent recut controllers and their local row builders."""
    geom = Path('src/Geom')
    recut = geom / 'Cartesian/CartesianRecut.cpp'
    leaves = geom / 'DyadicTree/LeafRepartition.cpp'
    transition = geom / 'Transition/MeshTransition.cpp'
    output = geom / 'IO/NativeMeshOutput.cpp'
    native = geom / 'Transition/NativeMeshTransition.cpp'
    moving = geom / 'TreeOverset/NativeMigration.cpp'
    cauchy = Path('src/Cauchy')
    queued = cauchy / 'Geometry/GeometryRedistribution.cpp'
    simulation = cauchy / 'Core/Simulation_Migration.cpp'
    overset = cauchy / 'Core/Simulation_Overset.cpp'
    fitted = cauchy / 'Geometry/StaticTreeOverset.cpp'
    manager = geom / 'TreeOverset/TreeOversetManager.hpp'
    runtime = Path('src/DNDS/Runtime/Communication')
    sources = [checked_source(commands, file) for file in (
        simulation, overset, fitted, queued, recut, leaves, moving, transition, native, output,
        runtime / 'RowTransfer.cpp', runtime / 'RowTransfer_Route.cpp')]
    local = {
        leaves: ('Contribute', 'Pack', 'MakeRoute', 'Publish'),
        output: ('Select', 'Count', 'Publish', 'Finish'),
        recut: ('CompactRows', 'PackSupport', 'UnpackSupport'),
        native: ('Describe', 'Compute', 'Request', 'Finish', 'NeedsSupport', 'InstallSupport',
                 'PrepareFollows', 'DiscoverLeaders', 'AssignFollowers', 'PrepareCounts', 'BindDestination',
                 'FinishNumbering', 'DiscoverReferences', 'CompactLookups', 'ConsumeLookups',
                 'DescribePayloads', 'AcceptPayloads', 'PrepareRelations', 'FinishRelations',
                 'PreparePayloads', 'PublishPayloads'),
        geom / 'Transition/CompanionRows.hpp': ('Describe', 'Prepare', 'Finish'),
        geom / 'Setup/MeshPulls.hpp': ('Pull', 'ResolveRequests', 'RetirePulls'),
    }
    # Match distinct statements. Never infer the execution order of nested
    # expressions from the order of their source locations. Both alternative
    # foreground checkpoint branches must lie between the same post and join.
    g = 'DNDS::Geom::'
    migration = g + 'TreeOverset::(anonymous namespace)::'
    tree = g + 'Cartesian::(anonymous namespace)::'
    step = g + 'PreparedMeshTransition::PrepareBatch'
    keys = g + 'DyadicTree::LeafRepartition::Round::'
    payload = g + 'Setup::PayloadRound<unsigned int>::'
    placement = migration + 'PlacementRound::'
    begin = 'DNDS::Runtime::TransferGroup::Begin'
    run = g + 'Setup::RunMeshPhases'
    rows = geom / 'Setup/PartitionRows.hpp'
    c = 'DNDS::Cauchy::'
    providers = {
        c + 'Simulation::ApplyPendingRedistribution':
            (simulation, [c + 'PreparedGeometryRedistribution::PrepareBatch',
                          c + 'FiniteVolumePreparation::Redistribute', c + 'DomainInitialization::Migrate',
                          c + 'PreparedGeometryRedistribution::Publish']),
        c + 'Simulation::UpdateTreeOverset': (overset, [c + 'TreeOversetRuntime::Update']),
        'DNDS::Cauchy::PreparedGeometryRedistribution::PrepareBatch':
            (queued, [g + 'MixedMeshTransition::PrepareBatch']),
        g + 'MixedMeshTransition::PrepareBatch':
            (recut, [g + 'Cartesian::PrepareRecuts', step, g + 'PreparedMeshTransition::Batch::PrepareParentRows']),
        g + 'Cartesian::PrepareRecuts':
            (recut, [tree + 'SubmitLeaves', step, tree + 'AssembleSpaces',
                     g + 'PreparedMeshTransition::Batch::PrepareParentRows']),
        g + 'TreeOverset::UnifiedMigration::Prepare':
            (moving, [placement + 'PostCounts', migration + 'ForegroundPlan::Prepare',
                      placement + 'WaitCounts', placement + 'Submit', step, step, placement + 'WaitPayload']),
        step: (transition, [step + 'Impl']),
        step + 'Impl': (transition, [g + 'NativeMeshTransition::MoveCaptured',
                                     g + 'NativeMeshTopology::BuildBatch', g + 'NativeMeshAssembler::BuildBatch',
                                     g + 'NativeMeshOutput::BuildBatch']),
        g + 'NativeMeshOutput::BuildBatch': (output, [run, run]),
        g + 'NativeMeshTransition::MoveCaptured': (native, [g + 'NativeMeshTransition::RunOwned']),
        g + 'NativeMeshTransition::RunOwned':
            (native, [g + 'MeshTransitionDetail::CompleteNodeSupports', run, run]),
        tree + 'SubmitLeaves': (recut, [keys + 'Submit']),
        tree + 'AssembleSpaces': (recut, [keys + 'Wait']),
        keys + 'Submit': (leaves, [payload + 'Submit']),
        keys + 'Wait': (leaves, [payload + 'Wait', 'DNDS::Runtime::RowTransferPlan::KnownGroups']),
        payload + 'Submit': (rows, [payload + 'Begin']),
        payload + 'Begin': (rows, [begin]),
        payload + 'Wait': (rows, ['DNDS::Runtime::TransferOperation::Wait']),
        placement + 'PostCounts': (moving, ['MPI_Ialltoall']),
        placement + 'WaitCounts': (moving, ['MPI_Wait']),
        placement + 'Submit': (moving, ['DNDS::Runtime::FixedBindingBatch::Prepare', begin]),
        placement + 'WaitPayload': (moving, ['DNDS::Runtime::TransferOperation::Wait']),
    }
    # Virtual dispatch ends at the interface. Require each concrete override
    # and the dimension-specific manager call sites as independent roots.
    recut_drivers = []
    for dim in (2, 3):
        owner = c + f'(anonymous namespace)::RuntimeOwner<{dim}>::'
        tree_manager = g + f'TreeOverset::TreeOversetManager<{dim}>::'
        move = g + f'TreeOverset::UnifiedMigration<{dim}>::Prepare'
        partition = g + f'TreeOverset::UnifiedPartition<{dim}>::'
        admit = g + f'TreeOverset::MotionInterval<{dim}>::Admit'
        providers[owner + 'Update'] = (fitted, [
            tree_manager + 'PrepareNext', g + f'TreeOverset::ActiveAssembly<{dim}>::Build',
            owner + 'Project', f'DNDS::CFV::CellAverageTransferPlan<{dim}>::Prepare', owner + 'Publish'])
        providers[tree_manager + 'PrepareNext'] = (manager, [tree_manager + 'Prepare'])
        providers[tree_manager + 'Prepare'] = (manager, [
            admit, partition + 'Prepare', partition + 'Decide', move,
            admit, partition + 'Prepare'])
        providers[move] = providers[g + 'TreeOverset::UnifiedMigration::Prepare']
        recut_drivers.extend([tree_manager + 'Prepare', move])
    result = subprocess.run([str(args.checker.resolve()), '--annotated-only', '--jobs=4', '--phase-calls',
                             *('--root-file=' + str(path.resolve()) for path in local),
                             *('--phase-owner=' + name for name in providers),
                             *('--forbid-loop-waits=' + name for name in recut_drivers),
                             '--forbid-loop-waits=' + c + 'Simulation::ApplyPendingRedistribution',
                             '--forbid-loop-waits=' + c + 'Simulation::UpdateTreeOverset',
                             '--forbid-loop-waits=DNDS::Cauchy::PreparedGeometryRedistribution::PrepareBatch',
                             '--forbid-loop-waits=' + g + 'Cartesian::PrepareRecuts',
                             '--forbid-loop-waits=' + g + 'MixedMeshTransition::PrepareBatch',
                             '--forbid-loop-waits=' + migration + 'ForegroundPlan::Prepare',
                             '--forbid-loop-waits=' + migration + 'ForegroundPlan::Publish',
                             '--forbid-loop-waits=' + keys + 'Submit',
                             '--forbid-loop-waits=' + keys + 'Wait',
                             '--forbid-loop-waits=' + g + 'NativeMeshTransition::MoveCaptured',
                             '--forbid-loop-waits=' + g + 'NativeMeshOutput::BuildBatch',
                             '-p', str(args.database.resolve()), *map(str, sources)],
                            text=True, stdout=subprocess.PIPE)
    lines = result.stdout.splitlines()
    if result.returncode:
        print(result.stdout.partition('EFFECT-OWNER ')[0])
        return result.returncode
    if 'LOOP-GATE rejected=0 unmatched=0' not in lines:
        raise ValueError('missing migration loop check')
    # A premature completion must fail even in a provider where the
    # expected sequence has no completion at all.
    joins = {keys + 'Wait', payload + 'Wait', placement + 'WaitCounts', placement + 'WaitPayload',
             g + 'NativeMeshOutput::Build', 'DNDS::Runtime::TransferOperation::Wait', 'MPI_Wait', 'MPI_Waitall'}
    # The foreground batch may communicate while the independent BG
    # payload is outstanding. Its two Publish sites wrap the alternative
    # PrepareBatch calls. Check each submission helper up to its return.
    in_flight = {
        g + 'Cartesian::PrepareRecuts': {
            tree + 'SubmitLeaves': (tree + 'AssembleSpaces', {step, tree + 'Number'})},
        tree + 'SubmitLeaves': {keys + 'Submit': (None, set())},
        keys + 'Submit': {payload + 'Submit': (None, set())},
        payload + 'Submit': {payload + 'Begin': (None, set())},
        payload + 'Begin': {begin: (None, set())},
        placement + 'PostCounts': {'MPI_Ialltoall': (None, set())},
        placement + 'Submit': {begin: (None, set())},
    }
    for owner in providers:
        if owner.startswith(g + 'TreeOverset::UnifiedMigration'):
            in_flight[owner] = {
                placement + 'PostCounts': (placement + 'WaitCounts', {migration + 'ForegroundPlan::Prepare'}),
                placement + 'Submit': (placement + 'WaitPayload', {step, migration + 'ForegroundPlan::Publish'}),
            }
    check_phase_order(lines, providers, joins, in_flight=in_flight)
    roots = [line for line in lines if line.startswith('ROOT ')]
    for path, names in local.items():
        for name in names:
            if not any(row.startswith(f'ROOT {path.resolve()}:') and row.endswith('::' + name) for row in roots):
                raise ValueError(f'missing migration operator {name} in {path}')
    effects = [line for line in lines if line.startswith('EFFECT ')]
    for line in lines:
        if line.startswith(('LOOP-SUMMARY ', 'LOOP-GATE ', 'PHASE-SUMMARY ', 'EFFECT ')):
            print(line)
    print(f'MIGRATION-OPERATORS roots={len(roots)} effects={len(effects)} sequences={len(providers)}')
    return int(bool(effects))


def check_tree_construction(args, commands):
    """Keep independent tree creation phase-major from Cauchy into Geom."""
    geom = Path('src/Geom')
    cart = geom / 'Cartesian'
    dyadic = geom / 'DyadicTree'
    reader = Path('src/Cauchy/Core/DomainMesh.cpp')
    background = Path('src/Cauchy/Geometry/BackgroundConstruction.cpp')
    publication = geom / 'Connectivity/AdjacencyPublication.cpp'
    assembly = geom / 'Transition/NativeMeshAssembler.cpp'
    mesh = cart / 'StaticMesh.cpp'
    sizing = cart / 'StaticTreeSizing.cpp'
    spaces = cart / 'CartesianSpaceBatch.cpp'
    solids = cart / 'CartesianSolidBatch.cpp'
    split = dyadic / 'ConstructionBatch.cpp'
    contacts = dyadic / 'LeafContacts.cpp'
    volume = cart / 'SizeContributionBatch.cpp'
    material = cart / 'MaterialSizing.cpp'
    wall = cart / 'PreparedCartesianWall.cpp'
    facets = cart / 'WallContactBatch.cpp'
    points = geom / 'Boundary/PreparedBoundaryQueries.cpp'
    archive = cart / 'CartesianArchiveBatch.cpp'
    snapshots = cart / 'CartesianSolidSnapshot.cpp'
    support = cart / 'StationaryWallSupport.cpp'
    samples = cart / 'ImmersedSurface.cpp'
    refinement = cart / 'StationaryWallRefinement.cpp'
    restart = Path('src/Cauchy/IO/RestartGeometry.cpp')
    checkpoint = Path('src/Cauchy/IO/Domain_CheckpointRead.cpp')
    credits = geom / 'Setup/MeshCredits.hpp'
    boundary_input = geom / 'IO/BoundaryIngress.cpp'
    archive_input = geom / 'IO/NativeArchiveRows.cpp'
    wall_output = geom / 'IO/BoundaryArchive.cpp'
    numbering = geom / 'Setup/OwnedSpaces.cpp'
    fitted = geom / 'TreeOverset/MaterialWallDistance.cpp'
    local = {
        reader: ('ReaderFrames', 'SolverOptions', 'SolverFrame', 'TreeInput::Prepare', 'TreeInput::Validate'),
        publication: tuple('Publication::' + method for method in (
            'Candidates', 'Select', 'Request', 'PrepareColumns', 'Finish')),
        assembly: tuple('Assembly::' + method for method in (
            'NeedsSupport', 'InstallSupport', 'Compile', 'Extend', 'PrepareColumns', 'FinishColumns')),
        checkpoint: tuple('Reader::' + method for method in (
            'Describe', 'Validate', 'ValidateHashes', 'PrepareRows', 'ValidateRows', 'CompatibleWarm',
            'PrepareFields', 'PrepareGauge', 'FinishFields', 'PressureOffset', 'ValidateStates')),
        samples: ('MaterialBounds::AppendPoint', 'Imported::Prepare', 'Imported::Consume', 'CheckEnvelope', 'AssignAnalytic'),
        boundary_input: ('WallLane::Describe', 'WallLane::Labels', 'WallLane::FinishLabels',
                         'WallLane::PrepareValidation', 'WallLane::FinishValidation'),
        archive_input: ('FileMember::Describe', 'FullIdentity', 'Cones'),
        numbering: ('FamilySizes::Describe', 'OwnedSpaces::RankRows::WriterRows'),
        fitted: ('Material::PackArchive', 'Material::AcceptArchive', 'Material::CheckSaved'),
        archive: tuple(f'Replay<{dim}>::{op}' for dim in (2, 3) for op in ('Validate', 'Scan', 'Accept')),
        support: ('Lane::PrepareFacets', 'Lane::Initialize', 'Lane::AcceptBounds', 'Lane::Next', 'Lane::Pack',
                  'Lane::Retain', 'Lane::Consume', 'Lane::Finish', 'StationaryWallSupport::CheckFaces',
                  'StationaryWallSupport::MarkFacesForRefinementLocal'),
        refinement: ('RefineCertificates',),
        mesh: ('ImportCache::CacheWall', 'ImportCache::CachePassive', 'ImportCache::AcceptWall',
               'WallPlane', 'WallOptions'),
        volume: ('Lane::Next', 'Lane::Answer', 'Lane::Consume', 'Lane::StartMinima', 'Lane::Apply'),
        material: ('Member::Measure', 'PreparedMeshSizing::PosedContributions', 'Metric::Initialize', 'Metric::Smooth'),
        facets: ('Lane::Next', 'Lane::Pack', 'Lane::Consume'),
        points: ('BoundaryDirectory::Describe', 'BoundaryDirectory::Build', 'BoundaryDirectory::Accept',
                 'BoundarySearchIndex::Evaluate', 'Lane::Next', 'Lane::Pack', 'Lane::Answer', 'Lane::Consume'),
        wall: tuple(f'Work<{dim}>::{op}' for dim in (2, 3)
                    for op in ('PrepareContacts', 'PrepareQueries', 'Classify', 'Publish')),
        split: ('Predict', 'Contribute', 'RequestCut', 'Adopt', 'ReadMarks', 'Expand', 'Validate',
                'Import::Prepare', 'Import::Publish'),
        contacts: ('Describe', 'Next', 'Request', 'Answer', 'Consume', 'Publish'),
        spaces: ('FreshMember::RequestGhosts', 'FreshMember::Publish'),
        solids: ('Prepare', 'Publish'),
        sizing: tuple(f'Scan<{dim}>::{name}' for dim in (2, 3) for name in ('Select', 'Evaluate', 'Accept')),
    }
    sources = [checked_source(commands, file) for file in (
        background, restart, snapshots, wall_output, geom / 'Boundary/BoundaryGeometry.cpp',
        *local, dyadic / 'LeafRepartition.cpp', geom / 'Setup/EntityHaloBatch.cpp',
        geom / 'TreeOverset/ActiveCellFaces.cpp')]
    g = 'DNDS::Geom::'
    c = g + 'Cartesian::'
    d = g + 'DyadicTree::'
    # Include instantiated headers only after checking their host translation units.
    local[credits] = ('Share', 'Pack')
    ingress = 'DNDS::Cauchy::ReadDomainGeometries'
    sized = 'DNDS::Cauchy::(anonymous namespace)::Sized'
    fields = 'DNDS::Cauchy::CheckpointBatch::Read'
    build = c + 'StaticMeshBatch::Build'
    setup = c + 'StaticMeshBatch::Round::'
    replay_round = c + 'CartesianArchiveBatch::Round::'
    ghost = c + 'CartesianSpaceBatch::FreshRound::'
    records = g + 'Setup::MeshRecords<' + c + 'CartesianSpaceBatch::FreshMember>::'
    construction = c + '(anonymous namespace)::Construction::'
    rounds = c + '(anonymous namespace)::SizingRounds::'
    branch = d + 'ConstructionBatch::'
    run = c + 'StaticTreeSizing::Run'
    fresh = c + 'CartesianSpaceBatch::BuildFresh'
    mask = c + 'CartesianSolidBatch::Build'
    grouped_walls = c + 'CartesianWallBatch::Build'
    passive = c + 'PreparedMeshSizing::PrepareBatch'
    surface = c + 'WallContactBatch::Run'
    boxes = c + 'SizeContributionBatch::Run'
    directories = g + 'PreparedBoundaryQueries::PrepareBatch'
    gather = g + 'Setup::GatherRound::'
    repair = c + 'StationaryRefinementBatch::Run'
    envelopes = c + 'StationarySupportBatch::Build'
    replay = c + 'CartesianArchiveBatch::Restore'
    images = c + 'CartesianSolidSnapshotBatch::'
    restore = 'DNDS::Cauchy::Simulation::CheckpointGeometry::Restore'
    partition = 'DNDS::Cauchy::WritePartitionedMeshes'
    read_native = 'DNDS::Cauchy::PrepareNativeDomains'
    walls = g + 'ReadBoundaryFiles'
    capture_walls = g + 'BoundaryArchiveImage::Capture'
    read_files = g + 'ReadMeshArchivesOwned'
    reconstruct = g + 'RestoreNativeArchiveRows'
    fitted_fields = g + 'TreeOverset::(anonymous namespace)::RestoreFields'
    fitted_setup = g + 'TreeOverset::MaterialWallDistance::PrepareBatch'
    policies = 'DNDS::Runtime::CommunicationPolicies::Prepare'
    collect = d + 'LeafContacts::Build'
    fixed = [gather + 'PostFixed', gather + 'Wait']
    queries = g + 'BoundaryQueryBatch::Run'
    classify = c + 'ImmersedClassification::Run'
    groups = g + 'Setup::PrepareGroups'
    phases = g + 'Setup::RunMeshPhases'
    # Count even the conditional provider boundaries. A new single-tree
    # callback anywhere in this chain requires explicit review.
    providers = {
        classify: (samples, [queries]),
        sized: (background, [ingress, passive, c + 'PrepareMaterialSizes']),
        ingress: (reader, [policies, setup + 'Submit', read_native, setup + 'Wait']),
        read_native: (reader, [read_files, g + 'ReadSerialMeshesOwned',
                              g + 'DeriveAndPartitionNativeMeshesOwned', g + 'PrepareNativeMeshesForSolverOwned']),
        capture_walls: (wall_output, ['DNDS::MPI::AgreeGroupDescriptions']),
        read_files: (archive_input, [groups, reconstruct, g + 'PartitionNativeMeshesOwned']),
        reconstruct: (archive_input, [g + 'OwnedSpaces::BuildFamilies', g + 'BuildPrimaryMeshes',
                                      g + 'PrepareMeshIdentities']),
        walls: (boundary_input, [policies, groups, 'DNDS::MPI::PublishGroupDescriptions', reconstruct,
                                 g + 'OwnedSpaces::Build', g + 'BuildPrimaryMeshes', g + 'PartitionNativeMeshesOwned',
                                 g + 'NativeMeshTransition::MoveCaptured', phases, g + 'NativeMeshAssembler::BuildBatch', phases]),
        fitted_fields: (fitted, [policies, groups, g + 'Setup::BuildIdRows', phases]),
        fitted_setup: (fitted, [fitted_fields, g + 'WallSearchDetail::DistributedBatch',
                                g + 'WallSearchDetail::PointQueryBatch', g + 'Setup::EntityHaloBatch::Compile',
                                g + 'Setup::Transfer', groups]),
        build: (mesh, [setup + 'Submit', setup + 'Wait']),
        setup + 'Submit': (mesh, [construction + 'Import', construction + 'Refine', construction + 'SpaceInputs',
                                  replay_round + 'Submit', construction + 'ReleaseContacts']),
        setup + 'Wait': (mesh, [replay_round + 'Wait', construction + 'Finish', construction + 'Report']),
        construction + 'Import': (mesh, [groups, walls, directories]),
        directories: (points, ['DNDS::Runtime::CommunicationPolicies::Prepare', *fixed]),
        restore: (restart, [policies, groups, groups, ingress]),
        fields: (checkpoint, [groups, g + 'Setup::BuildIdRows', phases, 'DNDS::Runtime::FixedBindingBatch::Prepare',
                              'DNDS::Cauchy::ExchangeFieldRound', 'DNDS::Cauchy::PackedSums::CombineBatch',
                              'DNDS::Cauchy::DomainInitialization::BindImplicit']),
        partition: (reader, ['DNDS::Cauchy::BuildSizedBackground', ingress,
                             'DNDS::Cauchy::EnsureDomainWallDistances', 'DNDS::MPI::AgreeGroupDescriptions',
                             walls, capture_walls, images + 'Capture', groups]),
        images + 'Capture': (snapshots, ['DNDS::MPI::AgreeGroupDescriptions', collect]),
        replay: (archive, [replay_round + 'Submit', replay_round + 'Wait']),
        replay_round + 'Submit': (archive, [branch + 'Restore', collect, ghost + 'Submit']),
        replay_round + 'Wait': (archive, [ghost + 'Wait', images + 'ReplayTargets']),
        images + 'ReplayTargets': (snapshots, [images + 'Batch::Project']),
        branch + 'Restore': (split, fixed),
        envelopes: (support, fixed),
        repair: (refinement, [envelopes, mask, collect, collect, fresh, mask]),
        construction + 'Refine': (mesh, [construction + 'Size', construction + 'SpaceInputs', fresh,
                                          construction + 'ReleaseContacts', construction + 'Classify',
                                          construction + 'Size', passive, construction + 'Size']),
        construction + 'Classify': (mesh, [grouped_walls]),
        construction + 'Finish': (mesh, [construction + 'Classify', mask, repair]),
        grouped_walls: (wall, [surface, queries]),
        passive: (material, [g + 'ReadSerialMeshesOwned', g + 'DeriveAndPartitionNativeMeshesOwned', read_files,
                             g + 'NativeMeshTopology::BuildBatch', g + 'NativeMeshAssembler::BuildBatch',
                             c + 'PrepareMaterialSizes']),
        boxes: (volume, [c + '(anonymous namespace)::Round'] * 2),
        queries: (points, [phases]),
        construction + 'Size': (mesh, [run]),
        construction + 'SpaceInputs': (mesh, []),
        run: (sizing, [rounds + op for op in ('Initialize', 'EvaluateFields', 'Split', 'BeginBalance',
                                              'FindContacts', 'Split', 'EvaluateFields')]),
        rounds + 'EvaluateFields': (sizing, [boxes, surface, phases]),
        rounds + 'FindContacts': (sizing, [d + 'LeafContacts::Build']),
        rounds + 'Split': (sizing, [branch + 'Split']),
        branch + 'Split': (split, [branch + 'Member::' + op for op in ('PredictAll', 'Recut', 'Recut')]),
        d + 'LeafContacts::Build': (contacts, [phases, d + 'LeafContacts::Member::Publish']),
        fresh: (spaces, [ghost + 'Submit', ghost + 'Wait']),
        ghost + 'Submit': (spaces, [records + 'Submit']),
        ghost + 'Wait': (spaces, [records + 'Wait']),
        mask: (solids, [g + 'Setup::EntityHaloBatch::Compile', g + 'Setup::Transfer']),
    }
    # The outer refinement, balance and credit loops have real round
    # dependencies. Only gate loops that traverse independent slots.
    loops = [classify, sized, ingress, read_native, read_files, reconstruct, walls, capture_walls, fitted_fields, fitted_setup,
             fields, setup + 'Submit', replay_round + 'Submit', replay_round + 'Wait', ghost + 'Submit', ghost + 'Wait',
             directories, restore, partition, images + 'Capture', images + 'ReplayTargets',
             branch + 'Restore', construction + 'Import', construction + 'Refine', construction + 'Classify', grouped_walls, passive, boxes,
             construction + 'Size', construction + 'SpaceInputs', construction + 'Finish',
             rounds + 'EvaluateFields', rounds + 'FindContacts', rounds + 'Split', branch + 'Split',
             branch + 'Member::Recut', mask]
    result = subprocess.run([str(args.checker.resolve()), '--annotated-only', '--jobs=4', '--phase-calls',
                             *('--root-file=' + str(path.resolve()) for path in local),
                             *('--phase-owner=' + name for name in providers),
                             *('--forbid-loop-waits=' + name for name in loops),
                             '-p', str(args.database.resolve()), *map(str, sources)],
                            text=True, stdout=subprocess.PIPE)
    lines = result.stdout.splitlines()
    if result.returncode:
        print(result.stdout.partition('EFFECT-OWNER ')[0])
        return result.returncode
    if 'LOOP-GATE rejected=0 unmatched=0' not in lines:
        raise ValueError('missing Cartesian construction loop check')
    guard = {name: {fixed[0]: (fixed[1], set())} for name in (directories, envelopes, branch + 'Restore')}
    # The native provider may communicate. A join in any of the three
    # nested Cartesian submitters would serialize the two mesh kinds again.
    guard[ingress] = {setup + 'Submit': (setup + 'Wait', {read_native})}
    for outer, inner in ((setup, replay_round), (replay_round, ghost), (ghost, records)):
        guard[outer + 'Submit'] = {inner + 'Submit': (None, set())}
    check_phase_order(lines, providers, {groups, g + 'Cartesian::BuildStaticMesh', *fixed,
                                         'DNDS::Cauchy::ReadDomainMeshes', 'DNDS::Cauchy::ReadCartesianDomains',
                                         setup + 'Wait', replay_round + 'Wait', ghost + 'Wait', records + 'Wait',
                                         g + 'ReadBoundaryCGNS', g + 'ReadBoundaryArchive',
                                         g + 'ReadNativeMeshFromArchiveOwned', c + 'ReadCartesianWallSource',
                                         'DNDS::Cauchy::ReadDomainGeometry', c + 'RefineStationaryWall',
                                         c + 'EvaluateDistributedSize', g + 'PreparedBoundaryQueries::ClassifyPoints',
                                         g + 'PreparedBoundaryQueries::NearestWithin',
                                         'DNDS::Cauchy::PrepareCartesianDomainGeometry'}, in_flight=guard)
    roots = [line for line in lines if line.startswith('ROOT ')]
    for path, names in local.items():
        for name in names:
            if not any(row.startswith(f'ROOT {path.resolve()}:') and row.endswith('::' + name) for row in roots):
                raise ValueError(f'missing Cartesian construction operator {name} in {path}')
    effects = [line for line in lines if line.startswith('EFFECT ')]
    for line in lines:
        if line.startswith(('LOOP-SUMMARY ', 'LOOP-GATE ', 'PHASE-SUMMARY ', 'EFFECT ')):
            print(line)
    print(f'TREE-OPERATORS roots={len(roots)} effects={len(effects)} sequences={len(providers)}')
    return int(bool(effects))


def check_local_failures(args, commands):
    """Follow status, schema and lease errors across the Cauchy translation units."""
    cauchy = Path('src/Cauchy')
    io = cauchy / 'IO'
    core = cauchy / 'Core'
    fv = cauchy / 'Discretization'
    required = {
        io / 'Domain_CheckpointRead.cpp': ('CheckpointBatch::Reader::Validate',
                                          'CheckpointBatch::Reader::CompatibleWarm',
                                          'CheckpointBatch::Reader::FinishFields'),
        core / 'Domain_ExplicitStage.cpp': ('Domain::MeasureExplicit', 'Domain::ApplyExplicit'),
        core / 'TimeStageOperators.cpp': ('TimeStageOperators::MinimumStableStep',),
        fv / 'FiniteVolume_Positivity.cpp': ('FiniteVolume::PositivityWorkspace::LocalStatistics',),
    }
    sources = [checked_source(commands, path) for path in (
        *required, io / 'StateArchive.cpp', io / 'CheckpointMetadata.cpp', cauchy / 'State/EquationDofs.cpp',
        fv / 'FiniteVolume_ReconstructionState.cpp')]
    result = subprocess.run([str(args.checker.resolve()), '--annotated-only', '--jobs=4',
                             '--additional-root=DNDS::Cauchy::TimeStageOperators::MinimumStableStep',
                             '--additional-root=DNDS::Cauchy::FiniteVolume::PositivityWorkspace::LocalStatistics',
                             *('--root-file=' + str(path.resolve()) for path in required),
                             '-p', str(args.database.resolve()), *map(str, sources)],
                            text=True, stdout=subprocess.PIPE)
    if result.returncode:
        return result.returncode
    lines = result.stdout.splitlines()
    roots = [row for row in lines if row.startswith('ROOT ')]
    for path, names in required.items():
        for name in names:
            if not any(row.startswith(f'ROOT {path.resolve()}:') and row.endswith('::' + name) for row in roots):
                raise ValueError(f'missing local error path {name} in {path}')
    # A local root can carry inert callbacks or an execution context.
    # Reject actual MPI calls and their failure wrappers independently
    # of advisory signature and callback findings.
    failures = [row for row in lines if row.startswith('EFFECT ') and any(
        marker in row for marker in (' distributed failure:', ' MPI/NCCL:', ' MPI wrapper:',
                                     ' distributed submission/progress/wait:', ' annotated communication effect:'))]
    for row in failures:
        print(row)
    print(f'LOCAL-FAILURES roots={len(roots)} rejected={len(failures)}')
    return int(bool(failures))


def check_derived_geometry(args, commands):
    """Keep independent mesh slots outside the waits of the grouped Geom and CFV drivers."""
    geom = Path('src/Geom')
    geometry = geom / 'Geometry'
    extract = geom / 'Refinement/NativeMeshExtraction.cpp'
    edits = geometry / 'UnstructuredMesh_Geometry.cpp'
    smooth = geometry / 'NativeMeshSmoothing.cpp'
    walls = geometry / 'WallSearch.cpp'
    bvh = geometry / 'DistributedWallSearch.cpp'
    samples = Path('src/CFV/Prepare/WallDistanceSamples.cpp')
    local = {
        extract: ('Member::Discover', 'Member::Select', 'Member::Label', 'Member::Remap',
                  'Member::Finish', 'Publication::RequestParents', 'Publication::Prepare'),
        edits: ('CoordinateLane::Prepare', 'CoordinateLane::MarkChanges'),
        smooth: ('SmoothingClosure::Compile', 'SmoothingClosure::PrepareFields', 'BoundaryLane::PrepareNormals',
                 'BoundaryLane::PrepareDisplacement', 'EvaluateLocalRBF', 'SolveLane::AssembleRadial',
                 'SolveLane::AssembleElastic', 'SolveLane::PrepareProduct', 'SolveLane::ApplyProduct',
                 'SolveLane::Precondition', 'SmoothingField::DotLocal', 'SolveLane::PrepareCoordinates'),
        walls: ('WallCatalog::Describe', 'WallCatalog::Select', 'WallCatalog::Reuse', 'PointLane::Consume'),
        bvh: ('PatchWindows', 'Selection::BeginPull', 'Selection::Execute', 'Selection::Consume', 'Selection::EndPull'),
        samples: ('PreparePhysical', 'ResolvePhysical', 'CartesianWall::PublishPhysical', 'CartesianWall::ConsumeHalo'),
    }
    sources = [checked_source(commands, file) for file in (
        *local, geometry / 'UnstructuredMesh_WallDistance.cpp', geom / 'Setup/EntityHaloBatch.cpp',
        Path('src/DNDS/Runtime/Communication/RowTransfer_Route.cpp'))]
    g = 'DNDS::Geom::'
    private = g + '(anonymous namespace)::'
    fv = 'DNDS::CFV::(anonymous namespace)::'
    phases = g + 'Setup::RunMeshPhases'
    boundary = g + 'NativeMeshExtraction::ExtractBoundaryBatch'
    columns = g + 'Setup::MeshRecords<' + private + 'SolveLane>::'
    control = 'DNDS::CFV::WallDistanceSamples::ConstructCartesianBatch'
    halo = g + 'Setup::PayloadRound<double>::'
    providers = {
        boundary: (extract, [phases, g + 'OwnedSpaces::Build', phases, g + 'BuildPrimaryMeshes',
                             g + 'NativeMeshAssembler::BuildBatch']),
        g + 'BoundaryExtractionBatch::Apply': (extract, [boundary, g + 'Setup::RunMeshPulls',
                                                          g + 'BoundaryExtractionBatch::Publication::Commit']),
        g + 'CoordinateEditBatch::Apply': (edits, ['DNDS::Runtime::TransferGroup::Begin', private + 'Retire',
                                                   g + 'Setup::Transfer', g + 'MeshEdit::CommitGeometry']),
        g + 'NativeMeshSmoothing::PrepareBoundaryBatch': (smooth, [private + 'PrepareBoundaries']),
        private + 'PrepareBoundaries': (smooth, [private + 'BuildSmoothingClosure', phases, private + 'PrepareSourceRoutes']),
        g + 'NativeMeshSmoothing::SolveBatch': (smooth, [private + 'AssembleSystems', g + 'NativeSmoothingDetail::Solve',
                                                         phases, private + 'PrepareSourceRoutes', phases]),
        private + 'AssembleSystems': (smooth, [phases, columns + 'Submit', private + 'BuildSmoothingClosure', columns + 'Wait']),
        g + 'SearchWallDistance': (walls, [g + 'WallSearchDetail::DistributedBatch', g + 'WallSearchDetail::ReplicatedBatch',
                                            private + 'SearchPoints', private + 'SearchPoints']),
        control: (samples, [fv + 'SearchPhysical', halo + 'Submit', halo + 'Wait', fv + 'SearchCorners',
                            fv + 'SearchCorners', fv + 'ReportCoverage']),
        fv + 'SearchPhysical': (samples, [g + 'WallSearchDetail::DistributedBatch']),
    }
    result = subprocess.run([str(args.checker.resolve()), '--annotated-only', '--jobs=3', '--phase-calls',
                             *('--root-file=' + str(path.resolve()) for path in local),
                             *('--phase-owner=' + name for name in providers),
                             # SearchWallDistance dispatches once per backend. Inspect any
                             # future loops there and require the actual slot loop in Bind.
                             '--loop-owner=' + g + 'SearchWallDistance',
                             '--forbid-loop-waits=' + private + 'WallCatalog::Bind',
                             *('--forbid-loop-waits=' + name for name in providers if name != g + 'SearchWallDistance'),
                             '-p', str(args.database.resolve()), *map(str, sources)],
                            text=True, stdout=subprocess.PIPE)
    lines = result.stdout.splitlines()
    for line in lines:
        if line.startswith(('LOOP-SUMMARY ', 'LOOP-GATE ', 'LOOP-WAIT ', 'PHASE-SUMMARY ', 'EFFECT ')):
            print(line)
    if result.returncode:
        return result.returncode
    if 'LOOP-GATE rejected=0 unmatched=0' not in lines or any(line.startswith('LOOP-WAIT ') for line in lines):
        raise ValueError('missing or failed derived mesh loop check')
    check_phase_order(lines, providers, {g + 'NativeMeshExtraction::ExtractBoundary', g + 'WallSearchDetail::Distributed',
                                         g + 'WallSearchDetail::PointQuery', g + 'WallSearchDetail::Replicated'},
                      in_flight={control: {halo + 'Submit': (halo + 'Wait', set())}})
    roots = [line for line in lines if line.startswith('ROOT ')]
    for path, names in local.items():
        for name in names:
            if not any(row.startswith(f'ROOT {path.resolve()}:') and row.endswith('::' + name) for row in roots):
                raise ValueError(f'missing derived mesh operator {name} in {path}')
    effects = [line for line in lines if line.startswith('EFFECT ')]
    print(f'DERIVED-OPERATORS roots={len(roots)} effects={len(effects)} sequences={len(providers)}')
    return int(bool(effects))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checker', type=Path, default=Path('workspace/runtime-check/dnds-communication-check'))
    parser.add_argument('--database', type=Path, default=Path('build'))
    args = parser.parse_args()
    try:
        commands = json.loads((args.database / 'compile_commands.json').read_text())
        source = 'src/Geom/Transition/NativeMeshAssembler.cpp'
        root = 'DNDS::Geom::NativeMeshAssembler::Assembly::NeedsSupport'
        result = check_unit(args, commands, source, root, {root: source},
                            ['--inspect-system-header=array', '--inspect-system-header=optional'])
        if result:
            return result

        directory = Path('src/Cauchy/Discretization')
        namespace = 'DNDS::Cauchy::FiniteVolumeDetail::'
        helpers = {
            'PressureRatioWeight': 'PressureFluxBlend.hpp',
            'BlendFluxValue': 'PressureFluxBlend.hpp',
            'FluxKernelPolicy::NeedsPressureBounds': 'FiniteVolumeKernelPolicy.hpp',
            'FluxKernelPolicy::UsesDESDissipation': 'FiniteVolumeKernelPolicy.hpp',
        }
        result = check_unit(args, commands, directory / 'CPU/FiniteVolumeRHSKernels_Flow5.cpp', namespace,
                            {namespace + key: directory / path for key, path in helpers.items()},
                            ['--additional-root=' + key for key in helpers])
        if result:
            return result
        namespace = 'DNDS::Cauchy::FiniteVolume::LimitedVRWorkspace::Pass::'
        decisions = ('NeedsBranches', 'Temporal')
        result = check_unit(args, commands, directory / 'FiniteVolume_LimitedVRExecution.cpp', namespace,
                            {namespace + key: directory / 'LimitedVRInternal.hpp' for key in decisions},
                            ['--additional-root=::Pass::' + key for key in decisions])
        return (result or check_local_failures(args, commands)
                or check_group_callbacks(args, commands) or check_migrations(args, commands)
                or check_tree_construction(args, commands) or check_derived_geometry(args, commands))
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    sys.exit(main())
