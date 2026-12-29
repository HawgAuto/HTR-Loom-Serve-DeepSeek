#!/usr/bin/env python3
"""Gate 0: Real routing-trace HtrExpertCache simulator for DeepSeek-V4.1-Flash 3.125 bpw (K3Plus)."""
import argparse, struct, sys
from collections import OrderedDict, deque
import numpy as np

NUM_LAYERS = 40
N_EXPERTS = 384
TOP_K = 6
TOTAL_EXPERTS = NUM_LAYERS * N_EXPERTS  # 15,360

POOL_B_LAYERS = {0, 1, 23, 27, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39}
POOL_A_LAYERS = set(range(NUM_LAYERS)) - POOL_B_LAYERS
SLOT_A_BYTES = 13_271_040   # 12.65625 MiB (9Q)
SLOT_B_BYTES = 14_745_600   # 14.06250 MiB (10Q)
GIB = 1024 ** 3

DOMAIN_NAMES = ["code", "agentic", "reasoning", "factual", "zh_multi", "long_doc"]

def is_pool_b(layer: int) -> bool:
    return layer in POOL_B_LAYERS

def load_traces(path: str):
    """Parse /tmp/gate0_traces.bin -> dict[(dom, phase)] = list of (T, 40, 6) steps."""
    raw_recs = []
    with open(path, "rb") as f:
        data = f.read()
    off = 0
    n = len(data)
    while off + 16 <= n:
        dom, phase, layer, T = struct.unpack_from("<IIII", data, off)
        off += 16
        cnt = T * TOP_K
        arr = np.frombuffer(data, dtype=np.uint16, count=cnt, offset=off).reshape(T, TOP_K)
        off += cnt * 2
        raw_recs.append((dom, phase, layer, T, arr))
    # Group consecutive 40 layers into forward calls: (dom, phase, T, array(T, 40, 6))
    calls = []
    i = 0
    while i + NUM_LAYERS <= len(raw_recs):
        dom, phase, l0, T, _ = raw_recs[i]
        if l0 != 0:
            i += 1
            continue
        ok = True
        step = np.empty((T, NUM_LAYERS, TOP_K), dtype=np.uint16)
        for l in range(NUM_LAYERS):
            d2, p2, l2, t2, a2 = raw_recs[i + l]
            if d2 != dom or p2 != phase or l2 != l or t2 != T:
                ok = False
                break
            step[:, l, :] = a2
        if ok:
            calls.append((dom, phase, T, step))
            i += NUM_LAYERS
        else:
            i += 1
    return calls

def load_static_order(routing_stats_path: str):
    """Rank experts by frequency/byte using routing_stats.safetensors."""
    import json
    with open(routing_stats_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        base = 8 + hdr_len
        counts = np.zeros((NUM_LAYERS, N_EXPERTS), dtype=np.float64)
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            dt = meta["dtype"]
            shape = meta["shape"]
            o0, o1 = meta["data_offsets"]
            f.seek(base + o0)
            raw = f.read(o1 - o0)
            np_dt = {"I64": np.int64, "F32": np.float32, "F64": np.float64, "U64": np.uint64}[dt]
            arr = np.frombuffer(raw, dtype=np_dt).reshape(shape)
            if arr.shape == (NUM_LAYERS, N_EXPERTS):
                counts += arr.astype(np.float64)
            elif "counts" in k and arr.ndim == 1 and arr.size == N_EXPERTS:
                # layer-specific key
                parts = k.split(".")
                for pt in parts:
                    if pt.isdigit():
                        counts[int(pt)] += arr.astype(np.float64)
                        break
    return counts

class PoolSim:
    def __init__(self, cap: int, policy: str):
        self.cap = cap
        self.policy = policy
        self.od = OrderedDict()  # eid -> [promoted, use_count, hits, tick]
        self.tick = 0
        self.decay_scale = 1.0
        self.a1_frac = 0.20
        self.a1out = deque()
        self.a1out_set = set()
        self.a1out_cap = 1400
        self.static_set = set()

    def init_static(self, eids):
        self.static_set = set(eids[:self.cap])
        if self.policy != "static":
            for rank, e in enumerate(eids[:self.cap]):
                self.tick += 1
                self.od[e] = [False, 0.5, 1, self.tick]

    def step_decay(self, n=1):
        if self.policy == "2q_arc":
            self.decay_scale /= (0.99 ** n)
            if self.decay_scale > 1e10:
                inv = 1.0 / self.decay_scale
                for v in self.od.values():
                    v[1] *= inv
                self.decay_scale = 1.0

    def access(self, eid: int, layer: int, weight: float = 1.0, is_prefill: bool = False) -> bool:
        if self.policy == "static":
            return eid in self.static_set
        self.tick += 1
        if eid in self.od:
            if self.policy == "lru":
                self.od.move_to_end(eid)
            else:
                st = self.od[eid]
                st[1] += weight * self.decay_scale
                st[2] += 1
                st[3] = self.tick
                if not is_prefill:
                    if st[0]:
                        self.a1_frac = max(0.10, self.a1_frac - 0.0002)
                    if (weight >= 0.9 and st[2] >= 2) or st[2] >= 3:
                        st[0] = True
                self.od.move_to_end(eid)
            return True

        # Miss -> evict if full
        if len(self.od) >= self.cap:
            if self.policy == "lru":
                self.od.popitem(last=False)
            else:
                # 2Q / ARC-adaptive eviction (matches DeepStrix alloc_slot_locked)
                a1_budget = max(8, int(self.cap * self.a1_frac))
                a1_count = 0
                first_a1 = None
                for k, st in self.od.items():
                    if not st[0]:
                        a1_count += 1
                        if first_a1 is None:
                            first_a1 = k
                if first_a1 is not None and (a1_count >= a1_budget or is_prefill):
                    victim = first_a1
                    # Record in A1out ghost ring
                    if victim not in self.a1out_set:
                        if len(self.a1out) >= self.a1out_cap:
                            old = self.a1out.popleft()
                            self.a1out_set.discard(old)
                        self.a1out.append(victim)
                        self.a1out_set.add(victim)
                else:
                    # Scan Am for lowest use_count * cyc_mult (sample oldest 256 in LRU order for speed + accuracy)
                    best_k = None
                    best_sc = float("inf")
                    scanned = 0
                    for k, st in self.od.items():
                        sl_l = k // N_EXPERTS
                        d_cyc = (sl_l - layer - 1 + NUM_LAYERS) % NUM_LAYERS + 1
                        cyc = 1.0 + 0.14 * (1.0 - (d_cyc - 1) / 39.0)
                        sc = st[1] * cyc
                        if sc < best_sc:
                            best_sc = sc
                            best_k = k
                        scanned += 1
                        if scanned >= 384:
                            break
                    victim = best_k if best_k is not None else next(iter(self.od))
                del self.od[victim]

        if self.policy == "lru":
            self.od[eid] = [False, 1.0, 1, self.tick]
        else:
            ghost_hit = (not is_prefill) and (eid in self.a1out_set)
            if ghost_hit:
                self.a1out_set.discard(eid)
                self.a1_frac = min(0.45, self.a1_frac + 0.003)
            use = (0.1 if is_prefill else (1.4 if ghost_hit else weight)) * self.decay_scale
            hits = 0 if is_prefill else (2 if ghost_hit else 1)
            self.od[eid] = [ghost_hit, use, hits, self.tick]
        return False

def run_sim(calls, cache_gib: float, pool_a_frac: float, policy: str, static_counts):
    total_bytes = int(cache_gib * GIB)
    cap_a = int((total_bytes * pool_a_frac) // SLOT_A_BYTES)
    cap_b = int((total_bytes - cap_a * SLOT_A_BYTES) // SLOT_B_BYTES)
    sim_a = PoolSim(cap_a, policy)
    sim_b = PoolSim(cap_b, policy)

    # Pre-seed from routing_stats (like --load-hot-experts on boot)
    a_rank, b_rank = [], []
    for l in range(NUM_LAYERS):
        for e in range(N_EXPERTS):
            gid = l * N_EXPERTS + e
            c = static_counts[l, e]
            if is_pool_b(l):
                b_rank.append((c, gid))
            else:
                a_rank.append((c, gid))
    a_rank.sort(reverse=True)
    b_rank.sort(reverse=True)
    sim_a.init_static([g for _, g in a_rank])
    sim_b.init_static([g for _, g in b_rank])

    dec_hits = dec_tot = 0
    ver_hits = ver_tot = 0
    ver_uniq_misses = ver_steps = 0
    dom_dec = {}
    layer_misses = np.zeros(NUM_LAYERS, dtype=np.int64)
    layer_tot = np.zeros(NUM_LAYERS, dtype=np.int64)

    for dom, phase, T, step in calls:
        if phase == 0:
            # Prefill: unique experts per layer in chunk (warm cache gently as prefill_promote would)
            for l in range(NUM_LAYERS):
                pool = sim_b if is_pool_b(l) else sim_a
                uniq, cnts = np.unique(step[:, l, :], return_counts=True)
                # Only promote top frequent experts of chunk (simulating Layer-First protected promote)
                order = np.argsort(-cnts)
                for idx in order[:48]:
                    e = int(uniq[idx])
                    pool.access(l * N_EXPERTS + e, l, weight=0.5, is_prefill=True)
        elif phase == 1:
            # Autoregressive T=1 decode
            dh = dt = 0
            for t in range(T):
                for l in range(NUM_LAYERS):
                    pool = sim_b if is_pool_b(l) else sim_a
                    for k in range(TOP_K):
                        e = int(step[t, l, k])
                        hit = pool.access(l * N_EXPERTS + e, l, weight=1.0, is_prefill=False)
                        dh += int(hit)
                        dt += 1
                        layer_tot[l] += 1
                        if not hit:
                            layer_misses[l] += 1
                sim_a.step_decay(1)
                sim_b.step_decay(1)
            dec_hits += dh
            dec_tot += dt
            h0, t0 = dom_dec.get(dom, (0, 0))
            dom_dec[dom] = (h0 + dh, t0 + dt)
        elif phase == 2:
            # DSpark-5 T=6 verify step: deduplicated unique experts per layer!
            ver_steps += 1
            for l in range(NUM_LAYERS):
                pool = sim_b if is_pool_b(l) else sim_a
                t0_set = set(int(x) for x in step[0, l, :])
                uniq = set(int(x) for x in step[:, l, :].ravel())
                for e in uniq:
                    w = 1.0 if e in t0_set else 0.35
                    hit = pool.access(l * N_EXPERTS + e, l, weight=w, is_prefill=False)
                    ver_hits += int(hit)
                    ver_tot += 1
                    if not hit:
                        ver_uniq_misses += 1
            sim_a.step_decay(3)
            sim_b.step_decay(3)

    return {
        "cap_a": cap_a, "cap_b": cap_b, "cap_tot": cap_a + cap_b,
        "dec_hr": dec_hits / max(1, dec_tot),
        "ver_hr": ver_hits / max(1, ver_tot),
        "ver_misses_per_step": ver_uniq_misses / max(1, ver_steps),
        "dom_dec": {DOMAIN_NAMES[d]: h / max(1, t) for d, (h, t) in sorted(dom_dec.items())},
        "layer_miss_rate": layer_misses / np.maximum(1, layer_tot),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="/tmp/gate0_traces.bin")
    ap.add_argument("--routing-stats", default="/mnt/fast/models/DeepSeek-V4.1-Flash-1214-HTR-W1.1-1.65bpw/routing_stats.safetensors")
    args = ap.parse_args()

    calls = load_traces(args.traces)
    print(f"Loaded {len(calls)} forward calls from {args.traces}")
    counts = load_static_order(args.routing_stats)

    # Measured NVMe miss costs on hawg: 1x NVMe = 7.00 GB/s (~1.90 ms/exp), 2x NVMe = 13.57 GB/s (~0.98 ms/exp)
    MS_1X = 1.90
    MS_2X = 0.98
    WARM_T1_MS = 45.0
    WARM_T6_MS = 58.0
    ACC_TOK = 3.8  # conservative DSpark-5 accepted tokens/verify step

    print("\n=== POLICY COMPARISON @ 100 GiB (pool_a_frac=0.60) ===")
    print(f"{'Policy':<10} {'Slots':>6} {'DecHit%':>8} {'Miss/Tok':>9} {'1xNoDr':>8} {'2xNoDr':>8} {'VerHit%':>8} {'Miss/T6':>8} {'2xDS5':>8}")
    for pol in ["static", "lru", "2q_arc"]:
        r = run_sim(calls, 100.0, 0.60, pol, counts)
        mpt = 240.0 * (1.0 - r["dec_hr"])
        t1_1x = 1000.0 / (WARM_T1_MS + mpt * MS_1X)
        t1_2x = 1000.0 / (WARM_T1_MS + mpt * MS_2X)
        t6_2x = ACC_TOK * 1000.0 / (WARM_T6_MS + r["ver_misses_per_step"] * MS_2X)
        print(f"{pol:<10} {r['cap_tot']:>6} {100*r['dec_hr']:>7.2f}% {mpt:>9.2f} {t1_1x:>7.1f}t {t1_2x:>7.1f}t {100*r['ver_hr']:>7.2f}% {r['ver_misses_per_step']:>8.1f} {t6_2x:>7.1f}t")

    print("\n=== CACHE SIZE & POOL_A_FRAC SWEEP (2Q/ARC) ===")
    print(f"{'GiB':>5} {'pA':>5} {'A/B':>10} {'DecHit%':>8} {'Miss/Tok':>9} {'1xNoDr':>8} {'2xNoDr':>8} {'VerHit%':>8} {'Miss/T6':>8} {'2xDS5':>8}")
    best_100 = None
    for gib in [95.0, 100.0, 105.0]:
        for pa in [0.58, 0.60, 0.625, 0.65]:
            r = run_sim(calls, gib, pa, "2q_arc", counts)
            mpt = 240.0 * (1.0 - r["dec_hr"])
            t1_1x = 1000.0 / (WARM_T1_MS + mpt * MS_1X)
            t1_2x = 1000.0 / (WARM_T1_MS + mpt * MS_2X)
            t6_2x = ACC_TOK * 1000.0 / (WARM_T6_MS + r["ver_misses_per_step"] * MS_2X)
            print(f"{gib:>5.0f} {pa:>5.3f} {r['cap_a']:>4}/{r['cap_b']:<5} {100*r['dec_hr']:>7.2f}% {mpt:>9.2f} {t1_1x:>7.1f}t {t1_2x:>7.1f}t {100*r['ver_hr']:>7.2f}% {r['ver_misses_per_step']:>8.1f} {t6_2x:>7.1f}t")
            if gib == 100.0 and (best_100 is None or r["dec_hr"] > best_100[1]["dec_hr"]):
                best_100 = (pa, r)

    pa_best, r_best = best_100
    print(f"\n=== PER-DOMAIN DECODE HIT RATE @ 100 GiB (2Q/ARC, best pool_a_frac={pa_best}) ===")
    for k, v in r_best["dom_dec"].items():
        print(f"  {k:<12}: {100*v:6.2f}% (misses/tok={240*(1-v):5.2f})")

    print("\n=== TOP 10 HIGHEST-CHURN LAYERS @ 100 GiB (2Q/ARC) ===")
    lm = r_best["layer_miss_rate"]
    for l in np.argsort(-lm)[:10]:
        pool = "B(K3/K4)" if is_pool_b(int(l)) else "A(K3/K3)"
        print(f"  L{int(l):02d} [{pool}]: miss={100*lm[l]:5.2f}%  hit={100*(1-lm[l]):5.2f}%")

if __name__ == "__main__":
    main()
