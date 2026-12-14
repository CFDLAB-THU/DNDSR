---
name: cluster-run
description: Cross-compile DNDSR for a named cluster, check the target runtime, or prepare, submit and monitor scheduled jobs. Use numerical-experiment for local or direct-SSH numerical runs.
---

# Cluster Run

Run reproducible jobs through a scheduler without treating a login node like a
compute node or losing source provenance on a slow shared filesystem.

## Routing Boundary

For DNDSR execution, use the helper repository at `running/clusters` when
available, or an operator-supplied helper location. Read its `AGENTS.md` and
selected `cluster-<ssh-alias>/` profile, including environment, build and
launcher notes. The helper is optional: if it or a matching profile is absent,
establish the same cluster contract from operator instructions, existing
verified environment/launcher scripts, and live read-only inspection. Ask only
for unresolved facts needed for the next action; absence of the helper alone
does not block execution or authorize provisioning. Treat available helper
profiles as read-only references. Ordinary
execution does not authorize editing helper profiles or provisioning shell,
SSH, tools, or environments. Provisioning is a separately authorized task;
when using the helper, follow its `.agents/skills/cluster-setup/SKILL.md` and
`setup/` protocol.
Resolve the user-supplied canonical root independently for each login; two SSH
aliases on the same hardware can have separate homes and Slurm associations.

Use this skill for workstation cross-builds targeting a cluster, including
build-only requests, and for `sbatch`, `srun`, `salloc`, or an equivalent
scheduler. Use `numerical-experiment` for local or direct-SSH
execution. For scheduled numerical experiments, use both skills: this skill
owns cluster preparation and job lifecycle; `numerical-experiment` owns the
scientific plan, runtime bounds, data placement, and result validation.

## Required Cluster Contract

Establish these facts as they become relevant. A build-only request needs
the target, source, toolchain and build location. Resolve allocation and
launch details before submission.

- cluster SSH alias and scheduler;
- the user-provided canonical DNDSR root, normally `~/<name>/DNDSR`, and its
  matching build directory; ask for `<name>` or the full path rather than
  inventing a personal or task-specific checkout root;
- desired source commit or branch;
- whether compilation is allowed on login nodes or must be scheduled;
- partition, account/QoS if needed, nodes, tasks, CPUs per task, GPUs, memory,
  wall time, and threading model;
- launcher or submission template, executable command, working directory, log
  directory, and output location.

If fields are missing, inspect and prepare without launching. Ask at the first
operation whose correctness depends on the missing value.

## Node Selection and Performance Comparisons

Let the scheduler choose the first available node meeting the requested
resources. **Never pin a particular node unless the user explicitly requests
node pinning for the current work.** This applies to submission and later job
updates, including `--nodelist`, `-w`, `ReqNodeList`, and equivalent constraints.
A pilot's node, a tighter runtime estimate, or a desire to match hardware does
not authorize pinning. Node counts, resource requests and MPI CPU/core binding
remain ordinary allocation settings.

Assume uniform performance across eligible cluster nodes for ordinary runs.
For more delicate performance comparisons, run the compared workloads serially
within one allocation, so they share its hardware without competing with one
another. Do not turn that comparison procedure into a named-node requirement
for later production runs. Record the actual allocated nodes and qualify timing
estimates; keep the declared wall-time bounds.

## Subagent Policy

When subagents are available, dispatch regular or mechanical cluster work to
Luna, or to the user's specified available low-cost model. This includes file
transfer, remote checkout or repository updates, compilation, job launch, and
polling. Give each dispatch the cluster profile, exact paths, desired source
state, scheduler request, bounds, stopping conditions, and evidence to return.

For one continuous cluster task, reuse the same subagent thread for successive
mechanical actions such as remote preparation, submission, polling, fetch, and
recording. Start a new thread only when the prior one is unavailable or a
separate independent task needs parallel work; state why continuity was not
possible.

Use a maximum wait of 20 minutes for one ordinary subagent polling round. For
an explicitly authorized long-running task expected to finish within one hour,
one polling round may wait up to one hour. If the job is expected to run for
more than one hour, the main agent defaults to stopping active checks after
verifying that it is safely detached. Report the detached state, scheduler job
ID or process handle, log and record paths, last verified progress, stop
conditions, and ETA; resume polling only in a later turn or when the user
explicitly requests it. A polling timeout is only an observation timeout and
never authorizes restarting the job. Subagent completion is not a persistent
hook that can wake a main agent after its turn has ended, so do not rely on it
for detached-job reporting. These polling limits do not extend the job's
declared wall time.

For source-state, scheduler, numerical, or provenance audits, use the default
subagent model rather than deliberately selecting a cheaper model, unless the
user specifies otherwise. The main agent retains source-state and authorization
decisions, technical reasoning, result interpretation, and final verification;
delegation does not authorize checkout mutation, job submission, cancellation,
or other external side effects by itself.

## Validation and Submission Gates

- Keep dry runs allocation-free. A dry run may inspect files, validate schemas
  and paths, construct commands, and check scheduler scripts on the login node,
  but it must not invoke the solver, MPI launcher, `srun`, `salloc`, `sbatch`,
  or any other compute workload.
- Reuse relevant pilot evidence from a local machine or a direct-SSH runner.
  Do not schedule another cluster pilot when that evidence already validates
  the source, executable behavior, case setup, and resource estimate needed for
  the production launch. Use a cluster pilot only for a material
  platform-specific uncertainty that existing evidence cannot resolve.
- For numerous production submissions, submit one intended production member
  first. Confirm from its scheduler state, manifest, and application log that
  it has entered the solver and is making healthy progress. Only then submit
  the remaining array or batch. This first member belongs to the production
  matrix; do not create an extra pilot run. If it fails, diagnose and retry
  only that member before releasing the rest.

## Workstation Cross-builds

Use a workstation cross-build when the user authorizes it for the target
and provides a storage root. Reuse an applicable location already supplied
in the session. Keep source, private SDKs, sysroots, builds and receipts
there. Build permission alone does not authorize submission.

1. **Identify the target.** Read `cross-build/README.md` and the selected
   `cluster-<ssh-alias>/README.md` in the helper. Match the login's CPU ABI,
   compiler runtime, MPI, scientific libraries and, for GPU targets, CUDA
   toolkit, SMs, NCCL and AmgX. Use existing receipts to find the compatible
   source and build pair. Prefer reuse and ccache where supported.
2. **Choose the artifact.** For new solver code, compile the requested
   revision and link it. A single cubin tests device compilation. Relinking
   captured archives retains the old kernels. If the target lacks a full
   cross toolchain, use its permitted native build route or report the gap.
3. **Refresh safely.** Preserve unique patches and the last usable binary.
   Check the actual source, submodule pins, target library manifests and
   build flags. Regenerate the graph after source-list changes. Rebuild
   affected objects and repeat the CUDA device link. For exported commands
   without dependency tracking, invalidate stale objects explicitly.
4. **Verify deployment.** Inspect compile and link search paths for host
   leakage, especially optional libraries and response files. Check the ELF
   interpreter, GLIBC requirements and SM images. Verify the transferred
   SHA-256 and run the helper's `cross-build/check-loader.sh` on the target
   under the launch profile. Check the resolved MPI, HDF5, AmgX and NCCL
   paths. Export relocated HDF5 plugins on every rank. Driver stubs belong
   only in a driverless login's relocation check.
5. **Record what passed.** Save revision, patches, target profile, dependency
   versions, commands, hashes and validation results in the private root.
   Distinguish compilation, login relocation and actual solver progress.
   For authorized runs verify resource mapping and transport from the first
   allocation. Report pending jobs as pending.

## Workflow

1. Read [the cluster protocol](references/cluster_protocol.md). If the chosen
   cluster has a profile, read it and revalidate its time-sensitive facts.
2. Bundle read-only discovery into one SSH call. Scheduler state and remote
   filesystems can be slow; avoid repeated Git status, recursive searches, and
   many short logins.
3. Validate the source and config locally or on an authorized direct-SSH
   runner before spending cluster allocation time. For a foreign architecture
   use a matching native build for config checks and verify the cross-built
   executable on its target. Reuse applicable pilot evidence.
4. For cross-builds, stage the verified executable and inputs under a unique
   run path. Leave the remote checkout unchanged unless an update is needed
   and authorized. For native builds, inspect the established remote checkout
   once and follow the source-state decision tree in the protocol.
5. For a native build, treat the canonical checkout as the owner of the cluster's one shared
   `venv/` and populated `external/` dependencies. Use the build directory
   paired with each source checkout, but do not create another venv or rebuild
   another private copy of externals for a standalone build/worktree. Link or
   reference the verified canonical resources as described in the protocol.
   Reuse existing build configuration and build only required targets unless
   reconfiguration is demonstrably necessary.
6. For native builds, compile where the cluster contract allows it. If compute allocation is
   required, compile inside `srun` or `salloc`, never on the login node.
   Use the same profile environment for compilation and execution. Check the
   underlying compiler selected by both MPI wrappers: `CC=mpicc CXX=mpicxx`
   alone does not select it. For AOCC-default Open MPI with GCC, preserve the
   profile's `OMPI_CC=gcc OMPI_CXX=g++` overrides and GCC runtime library paths.
   Follow the profile's build parallelism and generator choices. For a new
   build directory, prefer `-G Ninja` when Ninja is available unless the user
   or profile requires another generator. Preserve an existing build's
   generator and cached objects. In an existing Unix Makefiles build, use one
   suitable aggregate target for a group of independent targets; listing
   separate targets can serialize them despite `-j`. Record wrapper versions and library resolution,
   and print runtime modules and threading in the job log.
7. Materialize a run-specific submission script and config record. Print the
   absolute log directory, exact command, source commit, and scheduler request
   before submission. For a multi-job campaign, submit and confirm one
   production member before submitting the remainder. Capture every scheduler
   job ID and never infer success from submission alone.
8. Monitor by job ID with bounded, low-frequency polls. Distinguish queued,
   running, completed, timed out, cancelled, and failed states; a zero exit
   status does not establish numerical correctness.
9. Fetch compact logs, manifests, profiles, tables, and plots. Leave ordinary
   raw solver output in the configured remote data tree.

## Forwarding a Running Job's Endpoint

Use [scripts/slurm_ssh_forward.py](../../../scripts/slurm_ssh_forward.py)
from the workstation when the service listens on a compute node's loopback
address. Give it the login SSH alias, running Slurm job ID, service node and
port, and a free port on the login and workstation. The two SSH listeners
bind to loopback. The login relay verifies the allocation and closes both
forwards when the job stops or moves, or when the workstation disconnects.
For a detached tunnel, run it under a transient user service with
`systemd-run --user --collect` where available.
Use the site's configured SSH identities and trusted host keys. Keep HTTP
credentials separate from the tunnel command and logs.

## Source-State Rule

Resolve the desired commit before changing the remote checkout. If it is clean,
fetch once and move it to that commit. If it is dirty:

- when every dirty or colliding file is byte-identical to the desired commit,
  record that comparison and align the checkout to the commit;
- otherwise, stop and ask whether to stash the changes or create an isolated
  checkout/worktree.

Do not infer that similarly named edits are already committed. For an isolated
checkout, keep source and build paired and link the venv and populated
dependencies from the canonical checkout only after verifying each target.

## Canonical Python Environment

The user supplies the canonical DNDSR root, normally `~/<name>/DNDSR`. Its
`venv/` is the cluster-wide DNDSR Python environment, and its populated
`external/` tree is the dependency source for canonical and standalone builds.
Do not create another DNDSR venv or independently download/build the same
externals in an isolated checkout.

Do not install the DNDSR package into that venv with `pip install .` or
`pip install -e .`. For a Python-interface job:

1. Configure the checkout-specific build with the canonical venv's Python.
2. Build `dnds_pybind11`, `geom_pybind11`, `cfv_pybind11`, and
   `eulerP_pybind11` as required.
3. Run `cmake --install <build> --component py`; this places the extension
   modules in that checkout's `python/DNDSR/`, outside the venv.
4. Launch with the canonical interpreter and the active checkout on the module
   path, for example:

   ```bash
   PYTHONPATH="${SOURCE_DIR:?}/python" "${CANONICAL_ROOT:?}/venv/bin/python" "${SCRIPT:?}"
   ```

After changing commits or C++ binding sources, rebuild and reinstall the
bindings before the Python run. Keep `PYTHONPATH` tied to the active checkout
so a standalone build cannot silently import the canonical checkout's modules.

## Cluster Profiles

- Use an available `running/clusters/cluster-<ssh-alias>/` profile for current
  build policy and compute allocation. Without one, establish those policies
  from operator instructions and verified site documentation or scripts.
  Avoid computation on login nodes; compilation there is allowed when the
  established cluster policy permits it.
- For `ssh thtj1`, [references/thtj1.md](references/thtj1.md) retains historical
  operational evidence. Reconcile it with the current cluster contract rather
  than treating its older build policy as a universal requirement.
- Report profile corrections to the operator. Editing helper profiles or
  provisioning environments requires a separately authorized maintenance task;
  ordinary execution does not authorize those changes.

## Safety

- Do not submit, cancel, requeue, or mutate a remote checkout without the
  authorization required for that action.
- Do not put credentials, tokens, or private environment values in job scripts
  or logs.
- Do not reuse a build directory configured for a different source tree.
- Do not copy a cluster example script blindly: reconcile its partition,
  task/thread layout, time limit, environment, output path, and launcher.
- If repeated scheduler or remote-filesystem failures prevent progress, report
  the exact job/command and pause instead of retrying indefinitely.
