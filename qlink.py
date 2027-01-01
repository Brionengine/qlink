"""Quantum link: quantum processors, NVIDIA GPUs and AMD processors as one pool.
    check        speed and distance of every machine                        free
    bench FILE   the same work on each machine alone, then on all together  free
    run          one batch on each IBM chip at the same time, decoded by the whole pool as soon as it arrives.  SPENDS IBM TIME
    collect DIR  picks up the jobs of an earlier `run`, for example after a long queue       free
    rehearse     the same as `run`, with simulated chips                    free
The machines are in machines.json (see machines.example.json). Each is reached through SSH and runs qlink-node, which serves requests with NVIDIA's CUDA-Q Realtime (NVQLink) dispatcher."""
import collections, json, os, queue, struct, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; D, R, REACH = 15, 10, 4; HEAD = struct.Struct('<IIIIQ'); ASK, ANSWER = 0x43555152, 0x43555153


def fid(name):
    h = 2166136261
    for c in name.encode(): h = ((h ^ c) * 16777619) & 0xffffffff
    return h


class Lost(ConnectionError): pass


SOLO = threading.Lock()                                                     # stim and pymatching can freeze for good if two threads make their first call at once


class Node:
    """One machine. Requests may overlap; a broken line fails every open request, so the pool can hand the work to another machine."""
    def __init__(s, name, command):
        s.name = name; s.p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0); s.open = {}; s.n = 0; s.lock = threading.Lock(); s.dead = None; threading.Thread(target=s._read, daemon=True).start()
    def _get(s, n):
        b = bytearray()
        while len(b) < n:
            x = s.p.stdout.read(n - len(b))
            if not x: raise Lost(f'{s.name}: the line closed')
            b += x
        return bytes(b)
    def _read(s):
        try:
            while True:
                magic, status, n, i, _ = HEAD.unpack(s._get(HEAD.size))
                if magic != ANSWER or n > 1 << 22: raise Lost(f'{s.name}: not an answer of this link')
                body = s._get(n); s.open.pop(i).put((status, body))
        except Exception as e:
            s.dead = e; s.p.kill()
            for q in list(s.open.values()): q.put((None, b''))
    def ask(s, what, body=b''):
        with s.lock:
            if s.dead: raise Lost(str(s.dead))
            s.n += 1; i = s.n; q = s.open[i] = queue.Queue(1); data = memoryview(HEAD.pack(ASK, fid(what), len(body), i, 0) + body)
            try:
                while data: data = data[s.p.stdin.write(data):]
            except OSError as e: s.dead = e; raise Lost(f'{s.name}: {e}')
        if s.dead: raise Lost(str(s.dead))                                  # the line closed while we were writing
        def wait(seconds=60):
            try: st, b = q.get(timeout=seconds)
            except queue.Empty: s.dead = Lost(f'{s.name}: no answer in {seconds} s'); s.p.kill(); raise s.dead
            if st is None: raise Lost(f'{s.name}: the line closed')
            if st: raise ValueError(f'{s.name} refused the request ({st})')
            return b
        return wait
    def close(s):
        try: s.p.stdin.close(); s.p.wait(5)
        except Exception: s.p.kill()


def machines(only=None):
    """Connects to all machines at once. One that does not answer is reported and left out. A distant machine gets several lines, because one line is slow over a long way."""
    if not (HERE / 'machines.json').exists(): raise SystemExit('Copy machines.example.json to machines.json and put in your own machines.')
    conf = json.loads((HERE / 'machines.json').read_text()); got = {}
    def go(m):
        t = time.time()
        try: n = Node(m['name'], m['command']); n.what = n.ask('qlink_name')(25).decode(); n.chunk = m['chunk']; got.setdefault(m['name'], []).append(n)
        except Exception as e: print(f"{m['name']}: a line is not available ({e})")
    T = [threading.Thread(target=go, args=(m,)) for m in conf if not only or m['name'] in only for _ in range(m.get('lines', 1))]; [t.start() for t in T]; [t.join() for t in T]; return [n for m in conf for n in got.get(m['name'], [])]


# -- learning the noise from the alarms alone --------------------------------------------------------------------------------------------------------

def odds(e):
    """e: runs x (R+1) x (d-1) alarms. Every error's chance, from how often its two alarms fire together. Never looks at the stored value."""
    n, R1, H = e.shape; x = e.reshape(n, -1).astype(np.float32); m = x.mean(0); C = (x.T @ x) / n; k = lambda t, j: t * H + j                     # noqa: E731
    helper, mid, idle = np.zeros((D - 1, R, REACH)), np.zeros((D, R)), np.zeros((D, R + 1)); used = np.zeros((R1, H)); r = R1 - 1
    def link(a, b): den = 1 - 2 * m[a] - 2 * m[b] + 4 * C[a, b]; return float(np.clip(.5 - np.sqrt(max(.25 - (C[a, b] - m[a] * m[b]) / den, 0)) if den > 0 else 0, 2e-4, .3))
    def add(t, j, p): used[t, j] = used[t, j] * (1 - p) + p * (1 - used[t, j])
    for j in range(H):
        for dt in range(1, REACH + 1):
            for t in range(R1 - dt): p = helper[j, t, dt - 1] = link(k(t, j), k(t + dt, j)); add(t, j, p); add(t + dt, j, p)
        if j + 1 < H:
            for t in range(R1):
                p = idle[j + 1, t] = link(k(t, j), k(t, j + 1)); add(t, j, p); add(t, j + 1, p)
                if t < r: p = mid[j + 1, t] = link(k(t, j), k(t + 1, j + 1)); add(t, j, p); add(t + 1, j + 1, p)
    for t in range(R1):                                                     # what is left at the two ends is an error of the end qubit
        for q, j in ((0, 0), (H, H - 1)): idle[q, t] = np.clip((m[t * H + j] - used[t, j]) / (1 - 2 * used[t, j]), .002, .3)
    o = lambda p: (p / (1 - p)).astype('<f4').tobytes(); return o(helper) + o(mid) + o(idle)                                                    # noqa: E731


def pack(e): return (e.astype('<u2') << np.arange(e.shape[1], dtype='<u2')[None, :, None]).sum(1).astype('<u2')             # one 16-bit word per helper, time t in bit t


class Pool:
    """Shares work between machines: each takes the next piece when it is ready. At the end, idle machines repeat pieces that are still out, and the first answer counts."""
    def __init__(s, nodes, ahead=3): s.nodes = nodes; s.ahead = ahead; s.todo = collections.deque(); s.left = {}; s.cv = threading.Condition(); s.stats = {n.name: {'runs': 0, 'pieces': 0, 'compute_s': 0.} for n in nodes}; s.stop = False; s.T = [threading.Thread(target=s._work, args=(n,), daemon=True) for n in nodes for _ in range(ahead)]; [t.start() for t in s.T]
    def submit(s, name, head, words, out):
        """out: float32 array that receives the log odds; returns a function that waits for the last piece."""
        job = {'name': name, 'head': head, 'words': words, 'out': out, 'next': 0, 'missing': len(words), 'parts': {}}
        with s.cv: s.todo.append(job); s.left[name] = job; s.cv.notify_all()
        def wait(seconds=110):
            end = time.time() + seconds
            with s.cv:
                while job['missing'] > 0:
                    if not any(t.is_alive() for t in s.T): raise Lost('no machine is left')
                    if not s.cv.wait(min(1, max(.01, end - time.time()))) and time.time() > end: raise TimeoutError('the pool is too slow')
                s.left.pop(name, None)
            return out
        return wait
    def _take(s, n):
        while True:
            for job in list(s.todo):
                a = job['next']; b = min(a + n.chunk, len(job['words']))
                if a < b: job['next'] = b; job['parts'][a, b] = {n.name}; return job, a, b
                s.todo.remove(job)
            for job in s.left.values():
                for (a, b), who in job['parts'].items():
                    if n.name not in who and b - a <= 4 * n.chunk: who.add(n.name); return job, a, b
            if s.stop: return None
            s.cv.wait(1)
    def _work(s, n):
        while True:
            with s.cv: x = s._take(n)
            if x is None: return
            job, a, b = x
            try: body = n.ask('qlink_decode', struct.pack('<IIII', job['words'].shape[1] + 1, R, b - a, 0) + job['head'] + job['words'][a:b].T.tobytes())(60); v = np.frombuffer(body[8:], '<f2'); assert len(v) == b - a and not np.isnan(v).any()
            except Exception as e:
                with s.cv:
                    if (a, b) in job['parts']: job['parts'][a, b].discard(n.name)   # the next idle machine takes it
                    s.stats[n.name]['error'] = str(e)[:120]; s.cv.notify_all()
                return
            with s.cv:
                if (a, b) in job['parts']: del job['parts'][a, b]; job['out'][a:b] = v; job['missing'] -= b - a; st = s.stats[n.name]; st['runs'] += b - a; st['pieces'] += 1; st['compute_s'] += struct.unpack('<d', body[:8])[0]
                s.cv.notify_all()
    def close(s):
        with s.cv: s.stop = True; s.cv.notify_all()


# -- commands -----------------------------------------------------------------------------------------------------------------------------------------

def check():
    """How far away each machine is, how fast data reaches it and how fast it decodes."""
    rng = np.random.default_rng(1); e = rng.random((40000, R + 1, D - 1)) < .05; head, w = odds(e), pack(e); out = []
    def go(n):
        t = []
        for _ in range(15): a = time.perf_counter(); n.ask('qlink_echo', b'x' * 32)(20); t.append(time.perf_counter() - a)
        blob = rng.bytes(2_000_000); a = time.perf_counter(); assert n.ask('qlink_echo', blob)(60) == blob; line = time.perf_counter() - a; k = 32768 if 'GPU' in n.what else 8192
        for _ in range(2): b = n.ask('qlink_decode', struct.pack('<IIII', D, R, k, 0) + head + w[:k].T.tobytes())(60)
        out.append({'machine': n.name, 'hardware': n.what, 'round_trip_ms': round(np.median(t) * 1e3, 1), 'there_and_back_MB_per_s': round(4 / line, 1), 'decodes_per_s': round(k / struct.unpack('<d', b[:8])[0])})
    N = machines(); T = [threading.Thread(target=go, args=(n,)) for n in {n.name: n for n in N}.values()]; [t.start() for t in T]; [t.join() for t in T]; [n.close() for n in N]; return out


def bench(path):
    """Real alarms saved by `run`: every machine alone, then all together. All must give the same answers."""
    z = np.load(path); w, head = z['words'], z['odds'].tobytes(); N = machines(); res = {}; ref = None
    for label, team in [(k, [n for n in N if n.name == k]) for k in dict.fromkeys(n.name for n in N)] + [('all together', N)]:
        part = w if label == 'all together' or 'GPU' in team[0].what else w[:len(w) // 4]; P = Pool(team); t = time.perf_counter(); L = P.submit('b', head, part, np.zeros(len(part), '<f4'))(); s = time.perf_counter() - t; P.close(); ref = L.copy() if ref is None else ref
        res[label] = {'runs': len(part), 'seconds': round(s, 2), 'runs_per_s': round(len(part) / s), 'other_answers': int(((L < 0) != (ref[:len(L)] < 0)).sum()), 'biggest_difference': float(np.abs(L - ref[:len(L)]).max()), 'shares': {k: v['runs'] for k, v in P.stats.items()}}
    [n.close() for n in N]; return res


class SimulatedChip:
    """For rehearsals only: stim's model of our circuit with about the noise of the real chips."""
    real = False
    def __init__(s, name, lines): s.name, s.lines = name, lines
    def batch(s, say):
        import core
        out = {}; say(f'{s.name}: simulated batch')
        for seed, (kind, v) in enumerate(core.MAIN):
            with SOLO: c = core.QEC(D, R, kind).model(wait=.012, gate=.004, readout=.012); x = np.concatenate([c.compile_sampler(seed=seed * 10 + k).sample(4000) for k in range(s.lines)], 1)
            if v:
                for k in range(s.lines): x[:, k * 155 + 140:(k + 1) * 155] ^= True
            out[kind, v] = x
        return {'d': D, 'lines': [list(range(29))] * s.lines}, out, {'job_id': None, 'is_simulator': True}


class IBMChip:
    real = True
    def __init__(s, name, ibm, seconds, folder, sent=None): s.name, s.ibm, s.seconds, s.folder, s.sent = name, ibm, seconds, Path(folder), sent
    def batch(s, say):
        import core
        if not s.sent: s.sent = s.send(say, core)
        i, plan, us = (s.sent[k] for k in ('job_id', 'plan', 'storage_us')); job = s.ibm.job(i); end = time.time() + 900
        while (st := str(job.status())) not in ('DONE', 'ERROR', 'CANCELLED'):
            if time.time() > end: raise TimeoutError(f'job {i} is still {st.lower()} at IBM. Later: python qlink.py collect {s.folder}')
            time.sleep(4)
        if st != 'DONE': raise RuntimeError(f'job {i} ended as {st}')
        data = {k: np.asarray(x.data.c.to_bool_array(order='little')) for k, x in zip(core.MAIN, job.result())}; return plan, data, {'job_id': i, 'is_simulator': False, 'storage_us': us, 'ibm_seconds': job.usage()}
    def send(s, say, core):
        dev = s.ibm.chip(s.name)
        if dev is None: raise RuntimeError(f'{s.name} is offline')
        with SOLO: plan = core.choose(core.Chip.of(dev)); nat, us = core.circuits(dev, plan)
        runs = int(s.seconds / 1.3e-4 / 4); tag = time.strftime(f'qlink-{s.name}-%Y%m%d-%H%M%S')
        i = s.ibm.send(dev, [(nat[k], None, runs) for k in core.MAIN], tag, 80e-6, int(s.seconds * 2)); say(f'{s.name}: job {i} sent, {len(plan["lines"])} protected qubits at once')
        s.folder.mkdir(parents=True, exist_ok=True); sent = {'chip': s.name, 'job_id': i, 'plan': plan, 'storage_us': us}; (s.folder / f'sent-{s.name}.json').write_text(json.dumps(sent)); return sent


def run(chips, folder):
    """All chips at once. Whatever arrives first is shared out first; the machines never wait for the slower chip."""
    import core
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); t0 = time.time(); log = []; say = lambda m: (log.append([round(time.time() - t0, 1), m]), print(f'{time.time() - t0:6.1f} s  {m}', flush=True)); N = machines(); say('connected: ' + ', '.join(dict.fromkeys(f'{n.name} ({n.what})' for n in N))); P = Pool(N); res = {}; saved = {}      # noqa: E731
    if not N: raise SystemExit('No machine is available, so nothing was sent.')
    def go(c):
        try:
            plan, data, info = c.batch(say); got = time.time(); d = plan['d']; W = (d - 1) * R + d; say(f'{c.name}: read-outs arrived, sharing them out'); jobs = []; r = {k: {'judged': 0, 'wrong': 0} for k in ('bit', 'phase')}
            np.savez_compressed(folder / f'raw-{c.name}.npz', **{f'{k}_{v}': np.packbits(x, axis=1) for (k, v), x in data.items()})
            for kind in r:
                x = np.concatenate([data[kind, v] for v in (0, 1)]); val = np.repeat([False, True], [len(data[kind, 0]), len(data[kind, 1])])
                for k in range(len(plan['lines'])):
                    y = x[:, k * W:(k + 1) * W]; f = y[:, -d:].astype(bool); e = core.QEC(d, R, kind).detectors(y[:, :-d].reshape(-1, R, d - 1), f).reshape(-1, R + 1, d - 1); w = pack(e); half = np.arange(len(e)) % 2
                    for h in (0, 1): te = np.flatnonzero(half != h); head = odds(e[half == h]); saved.setdefault('words', []).append(w[te]); saved.setdefault('odds', np.frombuffer(head, '<f4')); jobs.append((kind, val[te], f[te, 0], P.submit((c.name, kind, k, h), head, w[te], np.zeros(len(te), '<f4'))))
            for kind, v, first, wait in jobs: g = first ^ (wait() < 0); r[kind]['judged'] += len(v); r[kind]['wrong'] += int((g != v).sum())
            took = time.time() - got
            with SOLO: m = core.judge(plan, data)
            res[c.name] = info | {'backend': c.name, 'plan': plan, 'result': r, 'decoding_s': round(took, 1), 'matching_decoder_wrong': {k: m[k]['wrong'] for k in r}, 'vote_wrong': {k: m[k]['vote_wrong'] for k in r}, 'single_data_qubit_right': {k: m[k]['single_data_qubit_right'] for k in r}}; say(f"{c.name}: {sum(x['wrong'] for x in r.values())} wrong of {sum(x['judged'] for x in r.values()):,}, decoded in {took:.1f} s")
        except Exception as e: res[c.name] = {'backend': c.name, 'error': f'{type(e).__name__}: {e}'}; say(f'{c.name}: {type(e).__name__}: {e}')
    T = [threading.Thread(target=go, args=(c,)) for c in chips]; [t.start() for t in T]; [t.join() for t in T]; P.close(); [n.close() for n in N]; out = {'is_simulator': not all(c.real for c in chips), 'chips': res, 'machines': P.stats, 'log': log}; (folder / 'result.json').write_text(json.dumps(out, indent=1))
    if saved: np.savez_compressed(folder / 'alarms.npz', words=np.concatenate(saved['words']), odds=saved['odds'])
    return out


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''; stamp = time.strftime('%Y%m%d-%H%M%S'); qec = os.environ.get('QLINK_QEC', '/opt/brion-qec'); sys.path.insert(0, qec)
    if cmd in ('run', 'collect', 'rehearse') and not (Path(qec) / 'core.py').exists(): raise SystemExit('This command needs the Brion QEC package, which is not part of this repository. Set QLINK_QEC to its folder. check and bench work without it.')
    if cmd == 'check': print(json.dumps(check(), indent=1))
    elif cmd == 'bench': print(json.dumps(bench(sys.argv[2]), indent=1))
    elif cmd == 'rehearse': print(json.dumps(run([SimulatedChip('simulated-1', 3), SimulatedChip('simulated-2', 2)], HERE / 'runs' / f'rehearsal-{stamp}')['machines']))
    elif cmd == 'run':
        import service
        ibm = service.IBM(); left = ibm.left(); seconds = 10; names = ['ibm_kingston', 'ibm_fez']; need = len(names) * seconds * 1.15 + 5
        if left < need: raise SystemExit(f'Only {left} s of free IBM time are left; this needs {need:.0f} s. Nothing was sent.')
        print(f'{left} s of IBM time free, this uses about {len(names) * 11} s'); folder = HERE / 'runs' / f'real-{stamp}'; print(json.dumps(run([IBMChip(n, ibm, seconds, folder) for n in names], folder)['machines']))
    elif cmd == 'collect':
        import service
        ibm = service.IBM(); sent = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[2]).glob('sent-*.json'))]; print(json.dumps(run([IBMChip(x['chip'], ibm, 0, sys.argv[2], x) for x in sent], sys.argv[2])['machines']))
    else: print(__doc__)


if __name__ == '__main__': main()
