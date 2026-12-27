"""Multi-run discovery, persistent bookkeeping and HTTP-only history/solver proxy."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def default_registry_dir() -> Path:
    env = os.environ.get("DNDS_RUN_REGISTRY_DIR")
    if env:
        return Path(env)
    return Path.home() / ".dndsr" / "runs"


def default_state_file() -> Path:
    env = os.environ.get("DNDS_HUB_STATE_FILE")
    if env:
        return Path(env)
    return Path.home() / ".dndsr" / "hub_catalog.json"


def _stable_id(seed: str) -> str:
    return "run-" + hashlib.sha256(seed.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _default_run_label(prefix: str, fallback: str) -> str:
    path = Path(prefix)
    if path.name == "run" and path.parent.name:
        return path.parent.name
    return path.name or fallback


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _downsample_indices(total: int, max_points: int) -> list[int]:
    if max_points <= 0 or total <= max_points:
        return list(range(total))
    if max_points == 1:
        return [total - 1]
    step = (total - 1) / float(max_points - 1)
    indices = sorted({min(total - 1, int(round(i * step)))
                     for i in range(max_points)})
    if indices[-1] != total - 1:
        indices.append(total - 1)
    return indices


def _rows_to_columns(
    header: list[str], rows: list[dict[str, Any]], max_points: int, sampling: str,
) -> dict[str, Any]:
    total = len(rows)
    if sampling == "tail" and max_points > 0:
        idxs = list(range(max(0, total - max_points), total))
    else:
        idxs = _downsample_indices(total, max_points)
    sampled = [rows[i] for i in idxs]
    columns: dict[str, list[Any]] = {col: [] for col in header}
    for row in sampled:
        for col in header:
            columns[col].append(row.get(col))
    return {
        "totalRows": total,
        "returnedRows": len(sampled),
        "downsampled": len(sampled) < total,
        "sampling": sampling,
        "indices": idxs,
        "columns": columns,
    }


class RunCatalog:
    """Thread-safe multi-run registry, bookkeeper, and authenticated solver proxy."""

    def __init__(
        self,
        watch_dirs: list[str | Path] | None = None,
        registry_dir: str | Path | None = None,
        state_file: str | Path | None = None,
        http_timeout: float = 2.5,
    ) -> None:
        self._lock = threading.RLock()
        self._watch_dirs: list[Path] = [
            Path(d).expanduser() for d in (watch_dirs or [])]
        self._registry_dir: Path = Path(registry_dir).expanduser(
        ) if registry_dir else default_registry_dir()
        self._state_file: Path | None = Path(
            state_file).expanduser() if state_file else default_state_file()
        self._http_timeout = float(http_timeout)
        self._runs: dict[str, dict[str, Any]] = {}
        self._http_history: dict[tuple, dict[str, Any]] = {}
        self._history_lock = threading.RLock()
        self._load_state()
        self.scan()

    @property
    def watch_dirs(self) -> list[str]:
        return [str(p) for p in self._watch_dirs]

    @property
    def registry_dir(self) -> str:
        return str(self._registry_dir)

    def _load_state(self) -> None:
        if not self._state_file:
            return
        data = _read_json_safe(self._state_file)
        if not isinstance(data, dict):
            return
        for entry in data.get("runs", []):
            if isinstance(entry, dict) and entry.get("runId"):
                self._runs[entry["runId"]] = entry

    def _save_state(self) -> None:
        if not self._state_file:
            return
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_file.with_suffix(".tmp")
            payload = {"schema": "dndsr.cauchy.hub-catalog.v1",
                       "runs": list(self._runs.values())}
            tmp.write_text(json.dumps(payload, indent=2) +
                           "\n", encoding="utf-8")
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            tmp.replace(self._state_file)
        except OSError:
            pass

    def _upsert_from_control(self, data: dict[str, Any], source: str, control_file: Path | None = None) -> str:
        run_id = str(data.get("runId") or "")
        prefix = str(data.get("prefix") or "")
        url = str(data.get("url") or "")
        if not url and data.get("host") and data.get("port"):
            url = f"http://{data['host']}:{data['port']}"
        if not run_id:
            run_id = _stable_id(prefix or url or str(
                control_file or time.time()))
        existing = self._runs.get(run_id, {})
        record = {
            "runId": run_id,
            "label": existing.get("label") or _default_run_label(prefix, run_id),
            "source": source,
            "prefix": prefix or existing.get("prefix", ""),
            "runManifest": str(data.get("runManifest") or existing.get("runManifest", "")),
            "controlFile": str(control_file) if control_file else existing.get("controlFile", ""),
            "workingDirectory": str(data.get("workingDirectory") or existing.get("workingDirectory", "")),
            "url": url or existing.get("url", ""),
            "token": str(data.get("token") or existing.get("token", "")),
            "pid": data.get("pid", existing.get("pid")),
            "startedAt": str(data.get("startedAt") or existing.get("startedAt", "")),
            "activeHint": bool(data.get("active", True)),
            "lastSeen": time.time(),
        }
        if not record["runManifest"] and record["prefix"]:
            record["runManifest"] = record["prefix"] + "-run-manifest.json"
        self._runs[run_id] = record
        return run_id

    def _upsert_from_manifest(self, manifest_path: Path, source: str) -> str | None:
        data = _read_json_safe(manifest_path)
        if not isinstance(data, dict) or data.get("schema") != "dndsr.cauchy.run-output.v1":
            return None
        name = manifest_path.name
        suffix = "-run-manifest.json"
        prefix = str(manifest_path)[
            :-len(suffix)] if name.endswith(suffix) else str(manifest_path.with_suffix(""))
        control_path = Path(prefix + "-control.json")
        if control_path.is_file():
            ctrl = _read_json_safe(control_path)
            if isinstance(ctrl, dict) and ctrl.get("schema") == "dndsr.cauchy.control.v1":
                return self._upsert_from_control(ctrl, source, control_path)
        # Check if already registered under this prefix
        abs_prefix = str(Path(prefix).resolve())
        for existing_id, rec in self._runs.items():
            if rec.get("prefix") and str(Path(rec["prefix"]).resolve()) == abs_prefix:
                rec["runManifest"] = str(manifest_path.resolve())
                rec["lastSeen"] = time.time()
                return existing_id
        run_id = _stable_id(abs_prefix)
        existing = self._runs.get(run_id, {})
        self._runs[run_id] = {
            "runId": run_id,
            "label": existing.get("label") or _default_run_label(prefix, run_id),
            "source": source,
            "prefix": abs_prefix,
            "runManifest": str(manifest_path.resolve()),
            "controlFile": existing.get("controlFile", ""),
            "workingDirectory": str(manifest_path.parent.resolve()),
            "url": existing.get("url", ""),
            "token": existing.get("token", ""),
            "pid": existing.get("pid"),
            "startedAt": existing.get("startedAt", ""),
            "activeHint": False,
            "lastSeen": time.time(),
        }
        return run_id

    def scan(self) -> None:
        """Refresh run list from registry directory, watch dirs, and known control files."""
        with self._lock:
            changed = False
            if self._registry_dir.is_dir():
                for item in sorted(self._registry_dir.glob("*.json")):
                    ctrl = _read_json_safe(item)
                    if isinstance(ctrl, dict) and ctrl.get("schema") == "dndsr.cauchy.control.v1":
                        self._upsert_from_control(ctrl, "registry", Path(
                            ctrl.get("prefix", "") + "-control.json") if ctrl.get("prefix") else item)
                        changed = True
            for watch_dir in self._watch_dirs:
                if not watch_dir.is_dir():
                    continue
                for ctrl_path in sorted(watch_dir.rglob("*-control.json")):
                    ctrl = _read_json_safe(ctrl_path)
                    if isinstance(ctrl, dict) and ctrl.get("schema") == "dndsr.cauchy.control.v1":
                        self._upsert_from_control(ctrl, "watch", ctrl_path)
                        changed = True
                for man_path in sorted(watch_dir.rglob("*-run-manifest.json")):
                    if self._upsert_from_manifest(man_path, "watch"):
                        changed = True
            # Refresh any known control files on disk (e.g. token rotation or active->false)
            for rec in list(self._runs.values()):
                cf = rec.get("controlFile")
                if cf and Path(cf).is_file():
                    ctrl = _read_json_safe(Path(cf))
                    if isinstance(ctrl, dict) and ctrl.get("schema") == "dndsr.cauchy.control.v1":
                        rec["activeHint"] = bool(ctrl.get("active", False))
                        if ctrl.get("active") and ctrl.get("token"):
                            rec["token"] = str(ctrl["token"])
                        if ctrl.get("url"):
                            rec["url"] = str(ctrl["url"])
            if changed:
                self._save_state()

    def attach(
        self,
        *,
        path: str | None = None,
        url: str | None = None,
        token: str | None = None,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Manually attach a local run (control file, manifest, or prefix) or remote endpoint."""
        with self._lock:
            if path:
                p = Path(path).expanduser()
                # Support direct control.json, run-manifest.json, directory, or bare prefix
                if p.is_file() and p.name.endswith("-control.json"):
                    ctrl = _read_json_safe(p)
                    if not ctrl:
                        raise ValueError(f"cannot read control file: {p}")
                    run_id = self._upsert_from_control(ctrl, "manual", p)
                elif p.is_file() and p.name.endswith("-run-manifest.json"):
                    run_id = self._upsert_from_manifest(p, "manual")
                    if not run_id:
                        raise ValueError(f"invalid Cauchy run manifest: {p}")
                elif Path(str(p) + "-control.json").is_file():
                    cp = Path(str(p) + "-control.json")
                    ctrl = _read_json_safe(cp)
                    if not ctrl:
                        raise ValueError(f"cannot read control file: {cp}")
                    run_id = self._upsert_from_control(ctrl, "manual", cp)
                elif Path(str(p) + "-run-manifest.json").is_file():
                    mp = Path(str(p) + "-run-manifest.json")
                    run_id = self._upsert_from_manifest(mp, "manual")
                    if not run_id:
                        raise ValueError(f"invalid Cauchy run manifest: {mp}")
                else:
                    raise ValueError(
                        f"path is not a Cauchy control file, manifest, or output prefix: {p}")
                if label:
                    self._runs[run_id]["label"] = label
                self._save_state()
                return self.summarize_run(run_id)

            if url:
                clean_url = url.strip().rstrip("/")
                if not clean_url.startswith(("http://", "https://")):
                    clean_url = "http://" + clean_url
                if not token:
                    raise ValueError(
                        "bearer token is required when attaching by URL")
                status_code, payload = self._http_request(
                    clean_url, token, "GET", "/api/v1/status")
                if status_code != 200 or not isinstance(payload, dict):
                    raise ValueError(
                        f"failed to query solver at {clean_url} (HTTP {status_code})")
                run_id = str(payload.get("runId") or _stable_id(clean_url))
                prefix = str(payload.get("prefix", ""))
                self._runs[run_id] = {
                    "runId": run_id,
                    "label": label or self._runs.get(run_id, {}).get("label") or _default_run_label(prefix, clean_url),
                    "source": "remote",
                    "prefix": prefix,
                    "runManifest": str(payload.get("runManifest", "")),
                    "controlFile": "",
                    "workingDirectory": "",
                    "url": clean_url,
                    "token": token,
                    "pid": payload.get("pid"),
                    "startedAt": str(payload.get("startedAt", "")),
                    "activeHint": True,
                    "lastSeen": time.time(),
                }
                self._save_state()
                return self.summarize_run(run_id)

            raise ValueError("provide either 'path' or 'url' + 'token'")

    def rename(self, run_id: str, label: str) -> dict[str, str]:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Enter a display label.")
        label = label.strip()
        with self._lock:
            self._runs[run_id]["label"] = label
            self._save_state()
        return {"runId": run_id, "label": label}

    def detach(self, run_id: str) -> bool:
        with self._lock:
            removed = self._runs.pop(run_id, None) is not None
            if removed:
                self._save_state()
            return removed

    def _http_request(
        self,
        base_url: str,
        token: str,
        method: str,
        endpoint: str,
        body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, Any]:
        url = base_url.rstrip("/") + endpoint
        if params:
            filtered = {k: v for k, v in params.items() if v is not None}
            if filtered:
                url += "?" + urlencode(filtered)
        headers = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        raw_body = None
        if body is not None:
            raw_body = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = Request(url, data=raw_body, headers=headers, method=method)
        try:
            with urlopen(req, timeout=self._http_timeout if timeout is None else timeout) as resp:
                text = resp.read().decode("utf-8")
                return resp.status, json.loads(text) if text else {}
        except HTTPError as err:
            try:
                text = err.read().decode("utf-8")
                return err.code, json.loads(text) if text else {"error": str(err)}
            except Exception:
                return err.code, {"error": str(err)}
        except (URLError, TimeoutError, OSError) as err:
            return 0, {"error": "unreachable", "message": str(err)}

    def _query_live(self, rec: dict[str, Any], method: str, endpoint: str,
                    body: dict[str, Any] | None = None,
                    params: dict[str, Any] | None = None,
                    timeout: float | None = None) -> tuple[int, Any]:
        if not rec.get("url") or not rec.get("token"):
            return 0, {"error": "no_endpoint"}
        return self._http_request(rec["url"], rec["token"], method, endpoint,
                                  body=body, params=params, timeout=timeout)

    def _resolve_disk_path(self, rec: dict[str, Any], raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute():
            return p
        wd = rec.get("workingDirectory")
        if wd:
            candidate = Path(wd) / p
            if candidate.exists():
                return candidate
        man = rec.get("runManifest")
        if man:
            candidate = Path(man).parent / p.name
            if candidate.exists():
                return candidate
        return p

    def _load_manifest(self, rec: dict[str, Any]) -> dict[str, Any] | None:
        if rec.get('url') and rec.get('token'):
            code, data = self._query_live(rec, 'GET', '/api/v1/manifest')
            if code == 200 and isinstance(data, dict):
                return data
            if rec.get('source') == 'remote':
                return None
        man_path = rec.get("runManifest")
        if man_path:
            data = _read_json_safe(self._resolve_disk_path(rec, man_path))
            if data:
                return data
        prefix = rec.get("prefix")
        if prefix:
            return _read_json_safe(self._resolve_disk_path(rec, prefix + "-run-manifest.json"))
        return None

    def _load_summary(self, rec: dict[str, Any]) -> dict[str, Any] | None:
        if rec.get('source') == 'remote':
            return None
        prefix = rec.get("prefix")
        if not prefix:
            return None
        return _read_json_safe(self._resolve_disk_path(rec, prefix + "-summary.json"))

    def _load_resolved_config(self, rec: dict[str, Any], manifest: dict[str, Any] | None) -> dict[str, Any] | None:
        if rec.get('source') == 'remote':
            return None
        if manifest and manifest.get("resolvedConfig"):
            data = _read_json_safe(self._resolve_disk_path(
                rec, str(manifest["resolvedConfig"])))
            if data:
                return data
        prefix = rec.get("prefix")
        if prefix:
            return _read_json_safe(self._resolve_disk_path(rec, prefix + "-resolved.json"))
        return None

    def summarize_run(self, run_id: str, *, status_only: bool = False) -> dict[str, Any]:
        with self._lock:
            rec = dict(self._runs[run_id])
        manifest = None if status_only else self._load_manifest(rec)
        summary = self._load_summary(rec)
        return self._summarize(rec, manifest, summary, self._live_status(rec))

    def _live_status(self, rec: dict[str, Any]) -> dict[str, Any] | None:
        if not rec.get("activeHint", True):
            return None
        code, data = self._query_live(rec, "GET", "/api/v1/status")
        return data if code == 200 and isinstance(data, dict) else None

    @staticmethod
    def _summarize(rec, manifest, summary, live_status):
        online = live_status is not None
        state = "offline"
        if online and live_status:
            state = str(live_status.get("state", "running"))
        elif summary:
            state = str(summary.get("status", "finished"))

        domains_meta = (manifest or {}).get("domains", [])
        bc_count = sum(len(d.get("boundaryIntegrations", []))
                       for d in domains_meta)

        step = (live_status or {}).get("step", (summary or {}).get("steps", 0))
        stage = (live_status or {}).get("stage", -1)
        iteration = (live_status or {}).get("iteration", -1)
        phys_time = (live_status or {}).get(
            "time", (summary or {}).get("time", 0.0))
        wall = (live_status or {}).get("wallSeconds",
                                       (summary or {}).get("wallSeconds", 0.0))

        return {
            "runId": rec["runId"],
            "label": rec.get("label") or rec["runId"],
            "source": rec.get("source", "unknown"),
            "online": online,
            "canSteer": online and not bool((live_status or {}).get('readOnly', False)),
            "state": state,
            "prefix": rec.get("prefix", ""),
            "url": rec.get("url", ""),
            "pid": rec.get("pid"),
            "startedAt": rec.get("startedAt", ""),
            "step": step,
            "launchStep": (live_status or {}).get("launchStep"),
            "stage": stage,
            "iteration": iteration,
            "time": phys_time,
            "wallSeconds": wall,
            "steady": (live_status or {}).get("steady", (summary or {}).get("steadyMode", False)),
            "targetSteps": (live_status or {}).get("targetSteps"),
            "physicalTimeTarget": (live_status or {}).get("physicalTimeTarget", (summary or {}).get("physicalTimeTarget")),
            "domainCount": len(domains_meta) if domains_meta else (live_status or {}).get("domains", 1),
            "boundaryCount": bc_count,
            "stopRequested": bool((live_status or {}).get("stopRequested", False)),
            "appliedConfigRevision": (live_status or {}).get("appliedConfigRevision", 0),
        }

    def list_runs(self, rescan: bool = True, *, status_only: bool = False) -> list[dict[str, Any]]:
        if rescan:
            self.scan()
        with self._lock:
            records = [dict(record) for record in self._runs.values()]
        summaries = [
            self._summarize(rec, None if status_only else self._load_manifest(rec),
                            self._load_summary(rec), self._live_status(rec))
            for rec in records
        ]
        summaries.sort(key=lambda r: (
            not r["online"], -(r.get("wallSeconds") or 0), r["label"]))
        return summaries

    def get_run_detail(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            if run_id not in self._runs:
                raise KeyError(run_id)
            rec = dict(self._runs[run_id])
        manifest = self._load_manifest(rec)
        summary_file = self._load_summary(rec)
        live_status = self._live_status(rec)
        live_config = None
        live_boundaries = None
        if live_status is not None:
            c2, d2 = self._query_live(rec, "GET", "/api/v1/config")
            if c2 == 200 and isinstance(d2, dict):
                live_config = d2
            c3, d3 = self._query_live(rec, "GET", "/api/v1/boundaries")
            if c3 == 200 and isinstance(d3, dict):
                live_boundaries = d3

        resolved_config = (live_config or {}).get(
            "configuration") or self._load_resolved_config(rec, manifest)
        return {
            "summary": self._summarize(rec, manifest, summary_file, live_status),
            "liveStatus": live_status,
            "finalSummary": summary_file,
            "manifest": manifest,
            "configuration": resolved_config,
            "mutableSchema": (live_config or {}).get("mutableSchema"),
            "updates": (live_status or live_config or {}).get("updates", []),
            "boundaries": live_boundaries or {"domains": {}, "latest": {}},
        }

    def _append_history(self, cache, rec, domain, boundary):
        if not rec.get('url') or not rec.get('token'):
            return 'unavailable', 'Attach a running endpoint or Python history companion.'
        # Yield after a slow page so the first load cannot hold the panel for
        # the entire archive. The next poll continues at the same cursor.
        deadline = time.monotonic() + 5
        for _ in range(100):
            args = {'domain': domain, 'limit': 10000}
            if boundary is not None:
                args['boundary'] = boundary
            if cache['cursor']:
                args['cursor'] = cache['cursor']
            code, data = self._query_live(
                rec, 'GET', '/api/v1/history/query', params=args,
                timeout=max(self._http_timeout, 15.0))
            if code != 200 or not isinstance(data, dict):
                source = 'http_cache' if cache['rows']['all'] else 'unavailable'
                return source, 'History endpoint unavailable; use a current solver or companion server.'
            if data.get('reset'):
                for rows in cache['rows'].values():
                    rows.clear()
                cache.pop('launchStep', None)
                cache['reset_count'] += 1
            cache['header'] = data['header']
            cache['rows']['all'].extend(data['rows'])
            if boundary is None:
                cadence = {0: 'nonlinear', 1: 'stage', 2: 'step'}
                for row in data['rows']:
                    kind = cadence.get(row.get('status'))
                    if kind:
                        cache['rows'][kind].append(row)
            previous = cache['cursor']
            cache['cursor'] = data['nextCursor']
            cache['generation'] = data['generation']
            if not data['hasMore']:
                return 'http', ''
            if previous == cache['cursor']:
                raise ValueError(
                    'history server returned a non-advancing cursor')
            if time.monotonic() >= deadline:
                break
        return 'http', 'Catching up with archived history.'

    def _infer_launch_step(self, cache, rec):
        """Verify the start of a legacy single-domain run before sampling its history."""
        rows = cache['rows']['all']
        if 'launchStep' in cache or not rows:
            return
        first = rows[0]
        if first.get('status') != 2 or first.get('dt') != 0 or first.get('step_wall') != 0:
            cache['launchStep'] = None
            return
        status = self._live_status(rec)
        if not status:
            return
        if 'launchStep' in status or status.get('steady') or status.get('domains') != 1 or status.get('readOnly'):
            cache['launchStep'] = status.get('launchStep')
            return
        # The CSV may include a previous launch with the same prefix. The
        # in-memory sequence restarts at one, and can lead the buffered CSV.
        code, ring = self._query_live(
            rec, 'GET', '/api/v1/history', params={'limit': 64})
        if code in (404, 405):
            cache['launchStep'] = None
        if code != 200 or not isinstance(ring, dict) or not isinstance(ring.get('records'), list):
            return
        for entry in reversed(ring['records']):
            if not isinstance(entry, dict) or not isinstance(entry.get('values'), dict):
                continue
            seq = entry.get('seq')
            if not isinstance(seq, int) or not 1 <= seq <= len(rows):
                continue
            row, live = rows[seq - 1], entry['values']
            same = (all(row.get(k) == live.get(k) for k in ('step', 'stage', 'iteration', 'status'))
                    and all(isinstance(r.get('wall'), (int, float)) for r in (row, live))
                    and math.isclose(row['wall'], live['wall'], rel_tol=1e-5))
            cache['launchStep'] = first.get('step') if same else None
            return

    def _history_series(self, rec, domain, max_points, sampling, revision, *, kind='all', boundary=None):
        key = (rec['runId'], rec.get('url'), domain, boundary)
        with self._history_lock:
            cache = self._http_history.get(key)
            if cache is None:
                cache = self._http_history[key] = {
                    'lock': threading.Lock(), 'header': [], 'cursor': '', 'generation': '',
                    'reset_count': 0, 'rows': {k: [] for k in ('all', 'nonlinear', 'stage', 'step')},
                }
        with cache['lock']:
            source, warning = self._append_history(
                cache, rec, domain, boundary)
            if domain == 0 and boundary is None and source == 'http' and not warning:
                self._infer_launch_step(cache, rec)
            header = cache['header']
            rows = cache['rows'].get(kind, cache['rows']['all'])
            signature = (key, kind, max_points, sampling, cache['generation'], cache['reset_count'],
                         header, len(rows), source, warning, cache.get('launchStep'))
            current = hashlib.sha256(repr(signature).encode()).hexdigest()[:24]
            if revision == current:
                return {'unchanged': True, 'revision': current}
            result = _rows_to_columns(header, rows, max_points, sampling)
            if cache.get('launchStep') is not None:
                result['launchStep'] = cache['launchStep']
            result.update(header=header, source=source,
                          warning=warning, revision=current)
            return result

    def get_history(
        self,
        run_id: str,
        domain: int = 0,
        kind: str = "all",
        max_points: int = 2000,
        sampling: str = "uniform",
        revision: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            if run_id not in self._runs:
                raise KeyError(run_id)
            rec = dict(self._runs[run_id])

        result = self._history_series(
            rec, domain, max_points, sampling, revision, kind=kind)
        result.update(runId=run_id, domain=domain, kind=kind)
        return result

    def get_boundary_history(
        self,
        run_id: str,
        domain: int = 0,
        bc_name: str | None = None,
        max_points: int = 2000,
        sampling: str = "uniform",
        revision: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            if run_id not in self._runs:
                raise KeyError(run_id)
            rec = dict(self._runs[run_id])

        manifest = self._load_manifest(rec)
        available: list[dict[str, Any]] = []
        if manifest and isinstance(manifest.get("domains"), list):
            for dom in manifest["domains"]:
                if int(dom.get("index", -1)) == domain:
                    available = list(dom.get("boundaryIntegrations", []))
                    break

        live_boundaries = None
        if rec.get("url") and rec.get("token"):
            code, data = self._query_live(rec, "GET", "/api/v1/boundaries")
            if code == 200 and isinstance(data, dict):
                live_boundaries = data
                if not available:
                    available = list(
                        data.get("domains", {}).get(str(domain), []))

        selected = None
        if available:
            if bc_name:
                for spec in available:
                    if spec.get("canonicalName") == bc_name or str(spec.get("zone")) == bc_name:
                        selected = spec
                        break
            if selected is None:
                selected = available[0]

        series: dict[str, Any] = {
            "totalRows": 0,
            "returnedRows": 0,
            "downsampled": False,
            "sampling": sampling,
            "indices": [],
            "columns": {},
            "header": [],
        }
        if selected:
            series = self._history_series(
                rec, domain, max_points, sampling, revision, boundary=selected['canonicalName'])

        return {
            "runId": run_id,
            "domain": domain,
            "available": available,
            "selected": selected,
            "latest": (live_boundaries or {}).get("latest", {}).get(str(domain), {}),
            "series": series,
        }

    def send_stop(self, run_id: str, apply_at: str = "auto") -> tuple[int, Any]:
        with self._lock:
            if run_id not in self._runs:
                return 404, {"error": "not_found"}
            rec = dict(self._runs[run_id])
        code, data = self._query_live(
            rec, "POST", "/api/v1/stop", body={"applyAt": apply_at})
        return (502 if code == 0 else code), data

    def send_snapshot(
        self, run_id: str, checkpoint: bool = True, visualization: bool = True, apply_at: str = "step",
        memory: bool = False,
    ) -> tuple[int, Any]:
        with self._lock:
            if run_id not in self._runs:
                return 404, {"error": "not_found"}
            rec = dict(self._runs[run_id])
        code, data = self._query_live(
            rec,
            "POST",
            "/api/v1/snapshot",
            body={"checkpoint": checkpoint,
                  "visualization": visualization, "memory": memory, "applyAt": apply_at},
        )
        return (502 if code == 0 else code), data

    def send_config_patch(
        self, run_id: str, patch: dict[str, Any], apply_at: str = "step"
    ) -> tuple[int, Any]:
        with self._lock:
            if run_id not in self._runs:
                return 404, {"error": "not_found"}
            rec = dict(self._runs[run_id])
        code, data = self._query_live(
            rec,
            "PATCH",
            "/api/v1/config",
            body={"applyAt": apply_at, "patch": patch},
        )
        return (502 if code == 0 else code), data
