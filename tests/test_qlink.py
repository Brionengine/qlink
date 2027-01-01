import struct, sys
from pathlib import Path
import numpy as np, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import qlink as q
LOCAL = [str(q.HERE / 'local' / 'qlink-node')]


def params(d, R, rng, top=.2):
    h, m, i = (rng.uniform(.01, top, s).astype('<f4') for s in ((14, 10, 4), (15, 10), (15, 11))); h[:, :, 2:] = 0; return h, m, i
def ask(n, d, R, p, words): b = n.ask('qlink_decode', struct.pack('<IIII', d, R, len(words), 0) + b''.join(x.tobytes() for x in p) + words.astype('<u2').T.tobytes())(30); return np.frombuffer(b[8:], '<f2').astype(float)


def brute(d, R, p):
    """Adds up every combination of errors, one error at a time, straight from what each error does to the alarms. Shares no formula with the decoder."""
    h, m, i = p; E = []
    for j in range(d - 1):
        for t in range(R):
            for k in range(2):
                if t + k < R: E.append((h[j, t, k], [(j, t), (j, t + k + 1)], 0))
    for j in range(d):
        for t in range(R + 1):
            E.append((i[j, t], [(x, t) for x in (j - 1, j) if 0 <= x < d - 1], j == 0))
            if t < R and 0 < j < d - 1: E.append((m[j, t], [(j - 1, t), (j, t + 1)], 0))
    Z = np.zeros(2 << ((d - 1) * (R + 1))); Z[0] = 1; n = np.arange(len(Z))      # index: all alarms, and in the top bit whether the first qubit flipped
    for r, al, first in E: mask = (int(first) << ((d - 1) * (R + 1))) ^ sum(1 << (j * (R + 1) + t) for j, t in al); Z = Z + r * Z[n ^ mask]
    return Z


@pytest.mark.parametrize('d,R', [(3, 2), (3, 4), (5, 3), (6, 2)])
def test_equals_listing_every_error(d, R):
    p = params(d, R, np.random.default_rng(d * 10 + R)); Z = brute(d, R, p); half = len(Z) // 2; S = np.flatnonzero((Z[:half] > 0) & (Z[half:] > 0)); S = np.random.default_rng(1).permutation(S)[:20000]; n = q.Node('local', LOCAL)
    words = np.stack([(S >> (j * (R + 1))) & ((1 << (R + 1)) - 1) for j in range(d - 1)], 1); L = ask(n, d, R, p, words); true = np.log(Z[S]) - np.log(Z[S + half]); assert len(S) >= min(20000, half) and (np.abs(L - true) <= 3e-4 + np.abs(true) * 1e-3).all(); n.close()


def test_refuses_nonsense():
    n = q.Node('local', LOCAL)
    for body in (b'', b'x' * 50, struct.pack('<IIII', 99, 10, 1, 0) + bytes(5000)):
        with pytest.raises(ValueError): n.ask('qlink_decode', body)(5)
    assert n.ask('qlink_echo', b'still here')(5) == b'still here'; n.close()


def work(n=20000, seed=1): rng = np.random.default_rng(seed); e = rng.random((n, 11, 14)) < .05; return q.odds(e), q.pack(e)


def test_pool_equals_one_machine_even_if_one_dies():
    head, w = work(); one = q.Node('a', LOCAL); one.chunk = 4096; P = q.Pool([one]); a = P.submit('x', head, w, np.zeros(len(w), '<f4'))().copy(); P.close()
    bad = q.Node('bad', ['sh', '-c', f"head -c 100000 | {LOCAL[0]} "]); ok = q.Node('ok', LOCAL); bad.chunk = ok.chunk = 2048; P = q.Pool([bad, ok]); b = P.submit('x', head, w, np.zeros(len(w), '<f4'))(40); assert np.array_equal(a, b) and P.stats['bad'].get('error'); P.close()


def test_all_machines_lost_is_an_error():
    head, w = work(5000); n = q.Node('bad', ['false']); n.chunk = 1000; P = q.Pool([n])
    with pytest.raises(q.Lost): P.submit('x', head, w, np.zeros(len(w), '<f4'))(10)
