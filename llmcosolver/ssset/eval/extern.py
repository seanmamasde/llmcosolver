"""Single-node coverage launch from a Slurm-adopted extern step."""

import os
import re
import subprocess
import time
from pathlib import Path
from xml.etree import ElementTree


def extern_memory_path(cgroups, jobid):
    paths = {name: Path(path) for line in cgroups.splitlines()
             for _, controllers, path in [line.split(':', 2)] for name in controllers.split(',')}
    for name in ('devices', 'freezer', 'cpuset', 'memory', 'cpuacct'):
        parts = paths.get(name, Path('/')).parts
        if (f'job_{jobid}', 'step_extern') not in zip(parts, parts[1:]):
            raise RuntimeError(f'{name} has not been adopted by job {jobid}')
    return Path('/sys/fs/cgroup/memory') / paths['memory'].relative_to('/')


def index_list(spec):
    result = []
    for part in spec.split(','):
        first, _, last = part.partition('-')
        result.extend(range(int(first), int(last or first) + 1))
    return result


def verify_memory(jobid, memory_mib):
    limit = int(memory_limit_file(jobid).read_text())
    if limit > memory_mib * 2**20:
        raise RuntimeError('Slurm extern memory limit exceeds the allocation')
    return limit


def memory_limit_file(jobid):
    path = extern_memory_path(Path('/proc/self/cgroup').read_text(), jobid)
    step = next(p for p in (path, *path.parents) if p.name == 'step_extern')
    return step / 'memory.limit_in_bytes'


def allocate(cfg):
    """Pin descendants to the CPU and GPU IDs Slurm assigned to this owner."""
    from .refine import require_owner

    require_owner(cfg)
    jobid, host = cfg['jobid'], cfg['compute_host']
    job = subprocess.check_output(['scontrol', 'show', 'job', '-dd', '-o', jobid], text=True)
    match = re.search(rf'\bNodes={re.escape(host)} CPU_IDs=([\d,-]+) Mem=(\d+) GRES=gpu:[^ ]*\(IDX:([\d,-]+)\)', job)
    owner = re.search(rf'\bUserId=\S+\({os.getuid()}\)\s', job)
    if not match or not owner or 'JobState=RUNNING ' not in job or 'NumNodes=1 ' not in job:
        raise RuntimeError('expected a running, owned, single-node GPU allocation')
    cpus, memory_mib, minors = index_list(match[1]), int(match[2]), index_list(match[3])
    if len(cpus) != cfg['cpus'] or len(minors) != cfg['shards'] or not set(cpus) <= os.sched_getaffinity(0):
        raise RuntimeError('CPU or GPU assignment differs from the coverage config')
    gpu_xml = ElementTree.fromstring(subprocess.check_output(['nvidia-smi', '-q', '-x']))
    devices = {int(g.findtext('minor_number')):g.findtext('uuid') for g in gpu_xml.findall('gpu')}
    if set(devices) != set(minors) or len(set(devices.values())) != cfg['shards']:
        raise RuntimeError('visible GPU UUIDs differ from the job GRES assignment')
    # PAM finishes moving memory/cpuacct after the SSH bootstrap disconnects.
    until = time.monotonic() + 180
    while True:
        try:
            limit = verify_memory(jobid, memory_mib)
            break
        except RuntimeError:
            if time.monotonic() >= until:
                raise
            time.sleep(1)
    os.sched_setaffinity(0, cpus)
    return dict(jobid=jobid, host=host, cpus=cpus, gpu_uuids=[devices[i] for i in minors],
                memory_mib=memory_mib, memory_limit_bytes=limit)
