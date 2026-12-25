import numpy as np
import pytest

from lab_feet.distill import dataset_level_kd_gate, distill_kl_student, teacher_kl_sample_weights
from lab_feet.distill_gating import ARMS, run_gating_arms, summarize


def _toy(seed=0, n=240, d=6, c=3):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, size=(c, d))
    y = rng.integers(0, c, size=n)
    X = (centers[y] + rng.normal(0, 1, size=(n, d))).astype(np.float32)
    return X, y


def test_sample_weights_modes():
    z = np.array([[3.0, 0.0], [0.0, 3.0], [2.0, 0.0]])
    y = np.array([0, 0, 0])
    np.testing.assert_array_equal(teacher_kl_sample_weights(z, y, mode="mask"), [1.0, 0.0, 1.0])
    conf = teacher_kl_sample_weights(z, y, mode="mask_conf")
    assert conf[1] == 0.0 and 0.5 < conf[2] < conf[0] < 1.0
    np.testing.assert_array_equal(teacher_kl_sample_weights(z, y, mode="none"), [1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        teacher_kl_sample_weights(z, y, mode="other")


def test_gate_falls_back_to_ce_when_teacher_is_weaker():
    g = dataset_level_kd_gate(0.48, 0.77, alpha=0.25)
    assert g["use_kd"] is False and g["alpha"] == 1.0
    g = dataset_level_kd_gate(0.9, 0.8, alpha=0.25)
    assert g["use_kd"] is True and g["alpha"] == 0.25


def test_unit_weights_reproduce_unweighted_training():
    X, y = _toy()
    tl = np.eye(3)[y] * 4.0
    a, _ = distill_kl_student(X, y, tl, epochs=5, seed=0)
    b, _ = distill_kl_student(X, y, tl, epochs=5, seed=0, kl_sample_weights=np.ones(len(y)))
    for (wa, ba), (wb, bb) in zip(a, b):
        np.testing.assert_allclose(wa, wb, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ba, bb, rtol=1e-6, atol=1e-6)


def test_zero_weights_equal_pure_ce_gradient_scale():
    X, y = _toy()
    tl = np.random.default_rng(0).normal(size=(len(y), 3))
    # alpha=0.25 with all KL weights 0 leaves only 0.25 * CE; it must still learn.
    layers, _ = distill_kl_student(X, y, tl, epochs=40, seed=0, kl_sample_weights=np.zeros(len(y)))
    from lab_feet.runtime import accuracy

    assert accuracy(layers, X, y) > 0.8


def test_invalid_weights_rejected():
    X, y = _toy()
    tl = np.eye(3)[y]
    with pytest.raises(ValueError):
        distill_kl_student(X, y, tl, epochs=1, kl_sample_weights=np.ones(3))
    with pytest.raises(ValueError):
        distill_kl_student(X, y, tl, epochs=1, kl_sample_weights=np.full(len(y), 2.0))


def test_run_gating_arms_smoke():
    X, y = _toy(n=300)
    idx = np.random.default_rng(0).permutation(len(y))
    tr, va, te = idx[:180], idx[180:240], idx[240:]
    out = run_gating_arms(
        X[tr], y[tr], X[va], y[va], X[te], y[te], 3, seed=0,
        student_epochs=5, teacher_max_iter=30, grid=((0.25, 4.0), (1.0, 4.0)), include_wht_gptq=False,
    )
    assert set(out["arms"]) == set(ARMS)
    assert out["gate"]["alpha"] in (0.25, 1.0)
    s = summarize([out, out])
    assert s["kl_ce"]["wtl_vs_ce"][0] + s["kl_ce"]["wtl_vs_ce"][1] + s["kl_ce"]["wtl_vs_ce"][2] == 2


def test_gate_is_capped_by_distillation_teacher_train_accuracy():
    """#49: the proxy teacher can look strong on the gate split while the real teacher underfits."""
    g = dataset_level_kd_gate(0.74, 0.716, alpha=0.25, teacher_train_acc=0.598)
    assert g["use_kd"] is False and g["alpha"] == 1.0
    assert g["teacher_bound_by_train_acc"] is True
    assert "train accuracy" in g["reason"]
    g = dataset_level_kd_gate(0.9, 0.8, alpha=0.25, teacher_train_acc=1.0)
    assert g["use_kd"] is True and g["teacher_bound_by_train_acc"] is False


def _fake_run(seed, teacher, ce, kl, use_kd):
    gate = kl if use_kd else ce
    arms = {a: {"test_acc": kl} for a in ARMS}
    arms["ce"] = {"test_acc": ce}
    arms["kl_ce"] = {"test_acc": kl}
    arms["dataset_gate"] = {"test_acc": gate}
    return {"seed": seed, "teacher_test_acc": teacher, "gate": {"use_kd": use_kd}, "arms": arms}


def test_gate_success_criteria_success_and_kill():
    from lab_feet.distill_gating import gate_success_criteria

    ok = gate_success_criteria(
        {
            "ethanol_nir_spectroscopy": [_fake_run(s, 0.48, 0.78, 0.55, s == 0) for s in range(5)],
            "mnist1d": [_fake_run(s, 0.59, 0.56, 0.555, True) for s in range(3)],
        }
    )
    assert ok["weak_teacher"]["gate_selected_ce_on_most_seeds"] is True
    assert ok["per_dataset"]["ethanol_nir_spectroscopy"]["gate_selected_ce"] == 4
    # 4/5 CE seeds, one KD seed 0.23 below CE -> mean gap 0.046 > 0.02.
    assert ok["weak_teacher"]["passed"] is False and ok["weak_teacher"]["kill_criterion_triggered"] is False
    assert ok["other_datasets"]["passed"] is True

    kill = gate_success_criteria(
        {"ethanol_nir_spectroscopy": [_fake_run(s, 0.48, 0.78, 0.55, True) for s in range(5)]}
    )
    assert kill["weak_teacher"]["kill_criterion_triggered"] is True

    bad_other = gate_success_criteria({"meat_ftir": [_fake_run(s, 0.9, 0.95, 0.97, False) for s in range(3)]})
    assert bad_other["other_datasets"]["failing"] == ["meat_ftir"]


def test_bench_script_fails_on_missing_dataset_unless_allow_skip(tmp_path, capsys):
    import json
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import scripts.bench_distill_gating as bench

    empty = tmp_path / "data"
    empty.mkdir()
    out = tmp_path / "gating.json"
    rc = bench.main(["--data-dir", str(empty), "--datasets", "coffee_ftir", "--digits-seeds", "0", "--json-out", str(out)])
    assert rc == 2 and not out.exists()
    assert "--allow-skip" in capsys.readouterr().err

    rc = bench.main(
        ["--data-dir", str(empty), "--datasets", "coffee_ftir", "--digits-seeds", "0", "--allow-skip", "--json-out", str(out)]
    )
    assert rc == 0
    report = json.loads(out.read_text())
    assert report["skipped"] == {"coffee_ftir": {"error": "FileNotFoundError"}}
    assert str(tmp_path) not in out.read_text()


def test_committed_gating_receipt_has_all_datasets_and_no_local_paths():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "distill_gating.json"
    text = path.read_text(encoding="utf-8")
    report = json.loads(text)
    assert report["skipped"] == {}
    assert "/workspace" not in text and "/home/" not in text and "\\\\Users" not in text
    open_ds = set(report["datasets"]) - {"sklearn_digits"}
    assert len(open_ds) == 10
    assert report["datasets"]["ethanol_nir_spectroscopy"]["n_seeds"] >= 5
    crit = report["success_criteria"]
    assert crit["weak_teacher"]["dataset_id"] == "ethanol_nir_spectroscopy"
    for ds_id, row in crit["per_dataset"].items():
        runs = report["datasets"][ds_id]["runs"]
        assert row["gate_selected_ce"] == sum(not r["gate"]["use_kd"] for r in runs)
    # README section is generated from this receipt (#49).
    readme = (path.parents[2] / "README.md").read_text(encoding="utf-8")
    assert "benchmarks/results/distill_gating.json" in readme
    eth = report["datasets"]["ethanol_nir_spectroscopy"]["summary"]
    for arm in ("ce", "kl_ce", "dataset_gate"):
        assert f"`{eth[arm]['mean_test_acc']:.4f}`" in readme
    assert crit["weak_teacher"]["passed"] is True
