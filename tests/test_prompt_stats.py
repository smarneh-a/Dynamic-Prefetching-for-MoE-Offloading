"""scripts/prompt_stats.py: rebuilding batch traces from a batch-1 trace, and the
per-unit bootstrap. Real-data checks (rebuilt == job B's traces) are in its `check`."""
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from prompt_stats import boot_indices, ci_stats, prompt_steps, rebuild, schedule  # noqa: E402

L, K, E = 3, 2, 6  # layers, top-k, experts


def b1_trace(n_prompts=4, n_tokens=5, order="interleave"):
    """A batch-1 trace whose routing encodes (domain, prompt, pos) so rebuilt traces can be
    checked entry by entry: routing[s, l, 0, :] = [code, l]."""
    rout, pred, dom, bat, pos = [], [], [], [], []
    for b, (d, group) in enumerate(schedule({"wikitext": [("wikitext", p) for p in range(n_prompts)],
                                             "fineweb": [("fineweb", p) for p in range(n_prompts)]},
                                            1, n_prompts, n_tokens, order)):
        (dd, p), = group
        for t in range(n_tokens):
            code = (0 if dd == "wikitext" else 100) + 10 * p + t
            rout.append(np.array([[[code, l]] for l in range(L)], dtype=np.int64))
            pred.append(np.full((L - 1, 1, E), code, dtype=np.float32))
            dom.append(dd)
            bat.append(b)
            pos.append(t)
    meta = {"n_experts": E, "dtype": "float16", "workload": {}}
    return {"routing": np.stack(rout), "pred_probs": np.stack(pred), "domains": np.array(dom),
            "batch": np.array(bat), "pos": np.array(pos), "meta": meta}


def code(d, p, t):
    return (0 if d == "wikitext" else 100) + 10 * p + t


def test_prompt_steps_orders_prompts_by_run_order():
    tr = b1_trace(order="blocked")
    steps = prompt_steps(tr)
    for d in ("wikitext", "fineweb"):
        assert len(steps[d]) == 4
        for p, idx in enumerate(steps[d]):
            assert [tr["routing"][s, 0, 0, 0] for s in idx] == [code(d, p, t) for t in range(5)]


def test_rebuild_batch1_reproduces_the_trace_and_its_prefix():
    for order in ("interleave", "blocked"):
        tr = b1_trace(order=order)
        same = rebuild(tr, 1, 4, 5, order)
        for k in ("routing", "pred_probs", "domains", "batch", "pos"):
            assert np.array_equal(same[k], tr[k]), (order, k)
        short = rebuild(tr, 1, 2, 3, order)  # first 2 prompts x 3 tokens, in run order
        ref = b1_trace(n_prompts=2, n_tokens=3, order=order)
        assert np.array_equal(short["routing"], ref["routing"])
        assert np.array_equal(short["batch"], ref["batch"])


def test_rebuild_batch2_stacks_prompts_at_the_same_position():
    tr = b1_trace()
    b2 = rebuild(tr, 2, 4, 5)
    assert b2["routing"].shape == (4 * 5, L, 2, K)
    assert b2["pred_probs"].shape == (4 * 5, L - 1, 2, E)
    # schedule: W[0,1], F[0,1], W[2,3], F[2,3]
    expect = [("wikitext", (0, 1)), ("fineweb", (0, 1)), ("wikitext", (2, 3)), ("fineweb", (2, 3))]
    for b, (d, ps) in enumerate(expect):
        for t in range(5):
            s = b * 5 + t
            assert b2["domains"][s] == d and b2["batch"][s] == b and b2["pos"][s] == t
            for j, p in enumerate(ps):
                assert b2["routing"][s, 1, j, 0] == code(d, p, t)
                assert b2["routing"][s, 1, j, 1] == 1  # layer kept in place
                assert b2["pred_probs"][s, 0, j, 0] == code(d, p, t)


def test_rebuild_with_permutation_regroups_prompts():
    tr = b1_trace()
    perm = {"wikitext": np.array([3, 0, 2, 1]), "fineweb": np.array([1, 2, 3, 0])}
    b2 = rebuild(tr, 2, 4, 5, perm=perm)
    assert [b2["routing"][0, 0, j, 0] for j in range(2)] == [code("wikitext", 3, 0), code("wikitext", 0, 0)]
    assert [b2["routing"][5, 0, j, 0] for j in range(2)] == [code("fineweb", 1, 0), code("fineweb", 2, 0)]


def test_ci_collapses_for_identical_units_and_detects_a_domain_gap():
    rng = np.random.default_rng(0)
    dom = np.array(["wikitext", "fineweb"] * 6, dtype=object)
    a = np.full(12, 100.0)
    m = np.where(dom == "wikitext", 50.0, 40.0)
    idx = boot_indices(dom, 2000, rng)
    row = ci_stats(m, a, dom, idx)
    assert np.isclose(row["miss_rate"], 0.45)
    assert np.isclose(row["diff_wiki_minus_fine"], 0.10)
    assert np.isclose(row["diff_wiki_minus_fine_lo"], 0.10) and np.isclose(row["diff_wiki_minus_fine_hi"], 0.10)
    m2 = m + rng.normal(0, 3, 12)
    row2 = ci_stats(m2, a, dom, idx)
    assert row2["diff_wiki_minus_fine_lo"] < row2["diff_wiki_minus_fine"] < row2["diff_wiki_minus_fine_hi"]


def test_no_interval_with_too_few_units():
    dom = np.array(["wikitext", "fineweb"] * 2, dtype=object)
    row = ci_stats(np.ones(4), np.full(4, 10.0), dom, boot_indices(dom, 10, np.random.default_rng(0)))
    assert "miss_rate_lo" not in row and np.isclose(row["miss_rate"], 0.1)
