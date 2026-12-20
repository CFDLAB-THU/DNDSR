#!/usr/bin/env python3
"""Export a bounded Nsight Systems SQLite window to Perfetto-compatible Trace Event JSON.

Timestamps on all tracks are relative to the first selected marker. By
default a window is one GPU process on one device. Consecutive marker starts
bound complete marker-to-marker intervals, even if their durations differ.
CSV durations are clipped to the window. Summed GPU work may overlap across
streams; the sidecar also records their union and the observed idle time.
"""
import argparse
import csv
import gzip
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path


def table_names(db):
    return {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def kernel_name(row, strings, column):
    return strings.get(row[column], str(row[column]))


def merged_duration(spans):
    total = 0
    right = 0
    for start, end in sorted(spans):
        total += max(0, end - max(start, right))
        right = max(right, end)
    return total


def window_rows(db, table, first, last):
    # Table names come only from the list of supported activities below.
    return db.execute(f'SELECT * FROM "{table}" WHERE start < ? AND end > ? ORDER BY start',
                      (last, first))


def launch_ranges(db, tables, process, correlations, strings):
    """Assign device work to the innermost named host range at its CUDA API launch."""
    if 'NVTX_EVENTS' not in tables or not correlations:
        return {}
    lo, hi = min(correlations), max(correlations)
    launches = {}
    for table in ('CUPTI_ACTIVITY_KIND_DRIVER', 'CUPTI_ACTIVITY_KIND_RUNTIME'):
        if table in tables:
            for r in db.execute(f'SELECT globalTid, start, correlationId FROM {table} '
                                'WHERE correlationId BETWEEN ? AND ?', (lo, hi)):
                if r['correlationId'] in correlations and (r['globalTid'] & ~0xffffff) == process:
                    launches[r['correlationId']] = (r['globalTid'], r['start'])
    if not launches:
        return {}
    start = min(t for _, t in launches.values())
    end = max(t for _, t in launches.values())
    ranges = defaultdict(list)
    for r in window_rows(db, 'NVTX_EVENTS', start, end+1):
        if (r['globalTid'] & ~0xffffff) == process:
            name = r['text'] or strings.get(r['textId'], '')
            if name:
                ranges[r['globalTid']].append((r['start'], r['end'], name))
    by_thread = defaultdict(list)
    for corr, (tid, when) in launches.items():
        by_thread[tid].append((when, corr))
    owners = {}
    for tid, calls in by_thread.items():
        intervals = sorted(ranges[tid], key=lambda item: (item[0], -item[1]))
        active = []
        pos = 0
        for when, corr in sorted(calls):
            while pos < len(intervals) and intervals[pos][0] <= when:
                active.append(intervals[pos])
                pos += 1
            active = [a for a in active if a[1] > when]
            if active:
                nested = sorted(active, key=lambda a: a[1]-a[0])
                operator = next((a[2] for a in nested if a[2].startswith(('Cauchy/', 'CFV/'))), '')
                owners[corr] = nested[0][2], operator
    return owners


def export(db, args):
    tables = table_names(db)
    kernels = 'CUPTI_ACTIVITY_KIND_KERNEL'
    if kernels not in tables or 'StringIds' not in tables:
        raise ValueError("Nsight SQLite export needs CUDA kernel activity and StringIds")
    strings = dict(db.execute("SELECT id,value FROM StringIds"))
    candidates = list(db.execute(f"SELECT DISTINCT globalPid,deviceId FROM {kernels}"))
    candidates = [(p,d) for p,d in candidates if (args.process is None or args.process==p)
                  and (args.device is None or args.device==d)]
    if len(candidates) != 1:
        raise ValueError(f"select one GPU process/device with --process and --device: {candidates}")
    process, device = candidates[0]
    marker = args.nvtx_marker or args.marker
    if args.nvtx_marker:
        if 'NVTX_EVENTS' not in tables:
            raise ValueError('NVTX events are missing from the capture')
        rows = list(db.execute('''SELECT n.start,n.globalTid FROM NVTX_EVENTS n
            LEFT JOIN StringIds s ON s.id=n.textId
            WHERE coalesce(nullif(n.text,''),s.value)=? AND n.end>n.start
            AND (n.globalTid & ~16777215)=? ORDER BY n.start''', (marker, process)))
        if len({thread for _, thread in rows}) > 1:
            raise ValueError('NVTX marker occurs on multiple host threads in this process')
        starts = [start for start, _ in rows]
    else:
        marker_ids = [i for i,name in strings.items() if name == marker]
        if len(marker_ids) != 1:
            raise ValueError(f"expected one shortName string for {marker!r}, found {marker_ids}")
        starts = [r[0] for r in db.execute(
            f'SELECT start FROM {kernels} WHERE shortName=? AND globalPid=? AND deviceId=? ORDER BY start',
            (marker_ids[0],process,device))]
    if args.skip < 0 or args.count < 1 or args.skip+args.count >= len(starts):
        raise ValueError(f"need {args.count+1} markers after skipping {args.skip}, found {len(starts)} total")
    boundaries = starts[args.skip:args.skip+args.count+1]
    if any(b <= a for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError("selected markers must have distinct start times")
    first,last = boundaries[0],boundaries[-1]
    events,tracks,spans = [],{},[]
    totals=defaultdict(lambda:[0,0])
    def track(pid, key, name):
        if (pid,key) not in tracks:
            tid=len(tracks)+1
            tracks[pid,key]=tid
            events.append(dict(ph="M",name="thread_name",pid=pid,tid=tid,args=dict(name=name)))
        return tracks[pid,key]
    def event(pid,tid,name,category,start,end,details):
        begin=max(first,start)
        finish=min(last,end)
        if begin>=finish:
            return
        events.append(dict(ph='X',pid=pid,tid=tid,cat=category,name=name,
                           ts=(begin-first)/1000,dur=(finish-begin)/1000,args=details))
        if pid==1:
            spans.append((begin,finish))
            stat=totals[category,name,details.get('signature','')]
            stat[0]+=1
            stat[1]+=finish-begin
    for pid,label in [(1,f"CUDA device {device}"),(2,"CPU CUDA API"),(3,"CPU NVTX"),(4,"Nonlinear updates")]:
        events.append(dict(ph='M',name='process_name',pid=pid,tid=0,args=dict(name=label)))
    tid=track(4,0,'Marker-to-marker intervals')
    for i,(a,b) in enumerate(zip(boundaries,boundaries[1:])):
        event(4,tid,f"{marker} interval {args.skip+i+1}",'interval',a,b,{})
    for table,category in [(kernels,'kernel'),('CUPTI_ACTIVITY_KIND_MEMCPY','memcpy'),
                           ('CUPTI_ACTIVITY_KIND_MEMSET','memset')]:
        if table not in tables:
            continue
        for r in window_rows(db,table,first,last):
            if r['globalPid']!=process or r['deviceId']!=device:
                continue
            details=dict(correlationId=r['correlationId'])
            if category=='kernel':
                name=kernel_name(r,strings,'shortName')
                details['signature']=kernel_name(r,strings,'demangledName')
            elif category=='memcpy':
                kinds={1:'HtoD',2:'DtoH',3:'HtoA',4:'AtoH',5:'AtoA',6:'AtoD',7:'DtoA',8:'DtoD',9:'HtoH',10:'PtoP'}
                name='Memcpy '+kinds.get(r['copyKind'],str(r['copyKind']))
                details['bytes']=r['bytes']
            else:
                name='Memset'
                details['bytes']=r['bytes']
            tid=track(1,(r['contextId'],r['streamId']),f"Context {r['contextId']} · stream {r['streamId']}")
            event(1,tid,name,category,r['start'],r['end'],details)
    for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER','NVTX_EVENTS'):
        if table not in tables:
            continue
        nvtx=table=='NVTX_EVENTS'
        for r in window_rows(db,table,first,last):
            # Nsight encodes the OS thread ID in the low 24 bits of globalTid.
            if (r['globalTid'] & ~0xffffff)!=process:
                continue
            os_tid=r['globalTid'] & 0xffffff
            if nvtx:
                name=r['text'] or strings.get(r['textId'],'NVTX')
                tid=track(3,os_tid,f"Thread {os_tid}")
                event(3,tid,name,'nvtx',r['start'],r['end'],{})
            else:
                label=table.rsplit('_',1)[-1].lower()
                tid=track(2,(os_tid,label),f"Thread {os_tid} · {label}")
                event(2,tid,kernel_name(r,strings,'nameId'),label,r['start'],r['end'],
                      dict(correlationId=r['correlationId']))
    slices = [e for e in events if e['ph']=='X' and e['pid']==1]
    owner = launch_ranges(db, tables, process, {e['args']['correlationId'] for e in slices}, strings)
    phases = defaultdict(float)
    for e in slices:
        label,operator=owner.get(e['args']['correlationId'], ('',''))
        e['args']['launch_range']=label
        e['args']['operator_range']=operator
        phases[operator or 'Other or uncorrelated'] += e['dur']/1000
    opener=gzip.open if args.output.suffix=='.gz' else open
    with opener(args.output,'wt',encoding='utf8') as f:
        json.dump(dict(traceEvents=events,displayTimeUnit='ms'),f,separators=(',',':'))
    prefix=str(args.output).removesuffix('.gz').removesuffix('.json')
    with open(prefix+'.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['category','name','signature','calls','calls_per_update','total_ms','ms_per_update','percent_of_wall'])
        for (category,name,sig),(n,ns) in sorted(totals.items(),key=lambda item:-item[1][1]):
            writer.writerow([category,name,sig,n,n/args.count,ns/1e6,ns/1e6/args.count,ns*100/(last-first)])
    with open(prefix+'.phases.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['operator_range','gpu_ms_per_update'])
        for label,ms in sorted(phases.items(),key=lambda pair:-pair[1]):
            writer.writerow([label, ms/args.count])
    span=last-first
    busy=merged_duration(spans)
    summary=dict(marker=marker,marker_count=len(starts),skip=args.skip,updates=args.count,
                 global_pid=process,device=device,window_start_ns=first,window_end_ns=last,
                 intervals_ms=[(b-a)/1e6 for a,b in zip(boundaries,boundaries[1:])],
                 wall_ms_per_update=span/1e6/args.count,gpu_busy_ms_per_update=busy/1e6/args.count,
                 gpu_idle_ms_per_update=(span-busy)/1e6/args.count,tracks=len(tracks))
    Path(prefix+'.summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sqlite',type=Path)
    parser.add_argument('output',type=Path,help='Perfetto .json or .json.gz; sidecars written beside it')
    markers=parser.add_mutually_exclusive_group(required=True)
    markers.add_argument('--marker',help='exact Nsight short kernel name')
    markers.add_argument('--nvtx-marker',help='exact host NVTX range name, once per update')
    parser.add_argument('--skip',type=int,default=1,help='skip this many marker starts before the window')
    parser.add_argument('--count',type=int,default=1,help='number of complete marker-to-marker intervals')
    parser.add_argument('--process',type=int,help='Nsight encoded globalPid')
    parser.add_argument('--device',type=int)
    args=parser.parse_args()
    if not args.output.name.endswith(('.json', '.json.gz')):
        parser.error("output must end in .json or .json.gz")
    prefix = str(args.output).removesuffix('.gz').removesuffix('.json')
    for target in [args.output, *(Path(prefix + ext) for ext in ('.csv', '.phases.csv', '.summary.json'))]:
        if target.exists() and args.sqlite.exists() and target.samefile(args.sqlite):
            parser.error("output would overwrite the input capture")
    with closing(sqlite3.connect(args.sqlite.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        print(json.dumps(export(db,args),indent=2))


if __name__=='__main__':
    main()
