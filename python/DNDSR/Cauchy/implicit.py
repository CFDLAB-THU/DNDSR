"""Python control of prepared Cauchy nonlinear stages."""


def solve_single_stage(solver, source, inverse_dt, rhs_scale, **stage_options):
    """Advance one single-domain implicit stage using its configured stopping rule.

    All domain ranks enter together. The frozen normalized source contains the
    terms independent of the stage unknown. Observation uses the native domain
    reduction and precedes each correction. The session retains the reconstruction,
    CFL schedule and convergence reference through the last observation.
    """
    session = solver.prepare(source, inverse_dt, rhs_scale, **stage_options)
    _single_stage_iterations(session)
    return session.report


def _single_stage_iterations(session):
    while not session.complete:
        session.begin_iteration()
        session.observe()
        terminal = session.local_terminal
        if not terminal:
            session.advance_stage(0)
        session.finish_iteration(terminal)


def _solve_single_stage_group(group):
    """Drive controller-wide phases, including ranks without local sessions."""
    while True:
        iteration = group.begin_iteration()
        group.refresh_interfaces(0, iteration)
        group.observe_all()
        group.finish_interfaces()
        terminal = group.agree_terminal()
        if not terminal:
            group.correct()
        if group.publish_iteration(terminal):
            return


def _solve_ditr_domain_group(group):
    """Each stage consumes every correction and publishes all new rates."""
    while True:
        group.begin_iteration()
        for stage in (0, 1):
            group.advance_coupled_stage(stage)
        group.observe_all()
        if group.finish_ditr_iteration():
            return


def advance_domain(domain, dt):
    """Advance one standalone domain with Python nonlinear iteration control.

    Enter on every rank. The domain owns trial and accepted storage, the ODE
    history, and normalized residuals. A numerical rejection discards the trial;
    the caller selects any retry timestep. Do not reenter or mutate the domain
    concurrently. Unexpected failures in collective work must terminate the run.
    """
    from ._ext.cauchy_pybind11 import _prepare_python_step

    result = _prepare_python_step(domain, dt)
    if result:
        domain.commit_step()
    else:
        domain.discard_step()
    return result


def apply_v_cycle(hierarchy, source, inverse_dt, rhs_scale, **stage_options):
    """Apply one spatial p-FAS correction with a Python-ordered traversal.

    Restriction forms each child's reference and forcing. Prolongation adds the
    child's correction relative to that reference. The hierarchy owns those
    fields, including scratch and the configured smoother on each level.
    Domain ranks must submit identical traversals. This call completes the cycle.
    """
    from ._ext.cauchy_pybind11 import FASOperation as Op

    def visit(coarse_levels):
        if coarse_levels == 0:
            yield Op.CoarseSmooth
            return
        yield Op.PreSmooth
        yield Op.Restrict
        yield from visit(coarse_levels - 1)
        yield Op.Prolong
        yield Op.PostSmooth

    return hierarchy.apply_schedule(list(visit(hierarchy.coarse_level_count)),
                                    source, inverse_dt, rhs_scale, **stage_options)
