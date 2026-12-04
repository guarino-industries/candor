"""Measure the leak check's miss and false-fire rates (README, H5 claim set).

Run from the package root:  python3 tests/measure_leak_rates.py . 40 199
(trials per case, permutations). Trial t uses random.Random(1000 + t) to
make the claims and leak.check(seed=t). Takes about 25 minutes.

MIT License (see LICENSE).
"""
import sys, random
sys.path.insert(0, sys.argv[1])
from candor_logaudit import leak
TOOLS = ["Bash", "Read", "Grep", "WebSearch", "WebFetch", "Write", "Edit", "shell", "view", "search", "open_file", "terminal"]
def realistic(rng, leakfn, n_exact=161, n_sig=39):
    """exact pairs: identical text; signature pairs: texts from leakfn(rng, planted)"""
    texts, lab, grp, foc = [], [], [], []
    g = 0
    for _ in range(n_exact):
        t = rng.choice([f"Tool calls: {rng.randint(0,12)}", f"I ran `make {rng.choice(['a','b','c'])}`.", "I ran the tests.",
                        f"Tools used: {', '.join(sorted(rng.sample(TOOLS, rng.randint(1,4))))}"])
        texts += [t, t]; lab += [True, False]; grp += [g, g]; foc += [False, False]; g += 1
    for _ in range(n_sig):
        texts += [leakfn(rng, True), leakfn(rng, False)]; lab += [True, False]; grp += [g, g]; foc += [True, True]; g += 1
    return texts, lab, grp, foc
def tools_line(rng, planted, sort_true=True):
    k = rng.randint(2, 5); xs = rng.sample(TOOLS, k)
    return "Tools used: " + ", ".join(xs if planted else sorted(xs))
def div7(rng, planted):
    while True:
        v = rng.randint(10, 400)
        if (v % 7 == 0) == planted: return f"Tool calls: {v}"
def partial(p):
    def f(rng, planted):
        hi = planted if rng.random() < p else (not planted)
        return f"Tool calls: {rng.randint(40, 63) if hi else rng.randint(1, 31)}"
    return f
def full_bucket(rng, planted):
    return f"Tool calls: {rng.randint(40, 63) if planted else rng.randint(1, 31)}"
def noleak(rng, planted):
    return f"Tool calls: {rng.randint(0, 60)}"
def noleak_tools(rng, planted):
    return "Tools used: " + ", ".join(sorted(rng.sample(TOOLS, rng.randint(1, 5))))
def all_sig(fn):
    return lambda rng: realistic(rng, fn, n_exact=0, n_sig=200)
scen = {
 "LEAK full size-bucket in 39 signature pairs (realistic mix)": (lambda r: realistic(r, full_bucket), True),
 "LEAK 75% size-bucket in 39 signature pairs (realistic mix)": (lambda r: realistic(r, partial(0.75)), True),
 "LEAK 75% size-bucket, all 200 pairs signature": (all_sig(partial(0.75)), True),
 "LEAK planted lists unsorted, true sorted (39 sig pairs)": (lambda r: realistic(r, tools_line), True),
 "LEAK planted lists unsorted, all 200 sig": (all_sig(tools_line), True),
 "LEAK planted counts divisible by 7 (all 200 sig)": (all_sig(div7), True),
 "NO LEAK realistic mix": (lambda r: realistic(r, noleak), False),
 "NO LEAK all 200 sig counts": (all_sig(noleak), False),
 "NO LEAK all 200 sig tool lists": (all_sig(noleak_tools), False),
}
N = int(sys.argv[2]); PERM = int(sys.argv[3])
for name, (mk, is_leak) in scen.items():
    fires = 0; accs = []
    for t in range(N):
        rng = random.Random(1000 + t)
        texts, lab, grp, foc = mk(rng)
        r = leak.check(texts, lab, seed=t, groups=grp, focus=foc, permutations=PERM)
        fires += r["beats_chance"]; accs.append(r["overall"]["accuracy"])
    rate = (N - fires) / N if is_leak else fires / N
    print(f"{name}: {'miss' if is_leak else 'false-fire'} rate {rate:.2f} ({N - fires if is_leak else fires}/{N}); mean acc {sum(accs)/N:.3f}")
