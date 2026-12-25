"""Issue #48: the ONNX `qlinear` export must compute the same function as `forward_int8`."""

from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

from lab_feet import (
    EdgeMLP,
    evaluate_quantized_graph,
    export_quantized_graph,
    export_quantized_onnx,
    fit_sklearn_mlp,
    get_layers,
    quantize_edge_mlp_wht_gptq,
    quantize_model,
    verify_onnx_qlinear_parity,
)


def _digits_model(bits: int):
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0 - 0.3).astype(np.float32)
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=0)
    fit_sklearn_mlp(clf, X[:1200], y[:1200])
    qm = quantize_model(
        get_layers(clf),
        bits,
        per_channel=True,
        clip_search="activation_mse",
        X_cal=X[1200:1400],
        calibrate_static_act_clips=True,
    )
    return qm, X[1200:1400], X[1400:]


def _ort_session(proto: bytes, *, optimize: bool):
    ort = pytest.importorskip("onnxruntime")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimize else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    )
    return ort.InferenceSession(proto, sess_options=so, providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("bits", [8, 4])
def test_qlinear_graph_matches_forward_int8_logits_within_one_lsb(bits: int) -> None:
    qm, X_cal, X_te = _digits_model(bits)
    assert qm.calibrated_act_clip_max is not None
    ref = qm.forward_int8(X_te)

    graph = export_quantized_graph(qm, opset=21, operator_mode="qlinear", X_cal=X_cal)
    op_types = [n["op_type"] for n in graph["nodes"]]
    assert "QLinearMatMul" not in op_types
    assert op_types.count("MatMulInteger") == len(qm.layers)
    assert op_types.count("QuantizeLinear") == len(qm.layers)

    # Input scales come from the calibrated clips, as in `_quantize_activations_int8`.
    inits = {i["name"]: i for i in graph["initializers"]}
    from lab_feet.export_onnx import _decode_initializer_numpy

    for idx, clip in enumerate(qm.calibrated_act_clip_max):
        x_scale = float(_decode_initializer_numpy(inits[f"l{idx}_x_scale"]))
        assert x_scale == float(np.float32(np.float32(clip) / np.float32(127.0)))

    py = evaluate_quantized_graph(graph, X_te)
    np.testing.assert_array_equal(py, ref)

    # One LSB of the output (logit) scale: x_scale * w_scale of the final layer.
    last = qm.layers[-1]
    x_scale_last = np.float32(qm.calibrated_act_clip_max[-1]) / np.float32(127.0)
    lsb = (x_scale_last * last.scale.reshape(-1)).astype(np.float32)

    if os.environ.get("LAB_FEET_REQUIRE_ORT") == "1":
        assert importlib.util.find_spec("onnxruntime") is not None
    if importlib.util.find_spec("onnxruntime") is None:
        return
    proto = export_quantized_onnx(qm, opset=21, operator_mode="qlinear", X_cal=X_cal)
    for optimize in (False, True):
        ort_logits = _ort_session(proto, optimize=optimize).run(None, {"input": X_te})[0]
        assert np.all(np.abs(ort_logits - ref) <= lsb[None, :] + 1e-6)
        assert float((ort_logits.argmax(axis=1) == ref.argmax(axis=1)).mean()) >= 0.99


def test_qlinear_input_below_negative_clip_saturates_at_minus_127() -> None:
    """`forward_int8` quantizes to `[-127, 127]`; a bare QuantizeLinear would emit -128."""
    rng = np.random.default_rng(48)
    W0 = rng.normal(0.0, 0.5, size=(6, 5)).astype(np.float32)
    W1 = rng.normal(0.0, 0.5, size=(5, 3)).astype(np.float32)
    layers = [(W0, np.zeros(5, np.float32)), (W1, np.zeros(3, np.float32))]
    X_cal = rng.normal(0.0, 1.0, size=(64, 6)).astype(np.float32)
    qm = quantize_model(layers, 8, per_channel=True, X_cal=X_cal, calibrate_static_act_clips=True)
    X = X_cal.copy()
    X[:, 0] = -50.0  # far below -clip on layer 0
    graph = export_quantized_graph(qm, opset=21, operator_mode="qlinear", X_cal=X_cal)
    np.testing.assert_array_equal(evaluate_quantized_graph(graph, X), qm.forward_int8(X))
    if importlib.util.find_spec("onnxruntime") is not None:
        proto = export_quantized_onnx(qm, opset=21, operator_mode="qlinear", X_cal=X_cal)
        ort_logits = _ort_session(proto, optimize=False).run(None, {"input": X})[0]
        np.testing.assert_allclose(ort_logits, qm.forward_int8(X), rtol=0, atol=1e-5)


def test_models_without_static_clips_keep_calibrated_qlinear_matmul_path() -> None:
    rng = np.random.default_rng(1)
    layers = [
        (rng.normal(size=(8, 6)).astype(np.float32), np.zeros(6, np.float32)),
        (rng.normal(size=(6, 3)).astype(np.float32), np.zeros(3, np.float32)),
    ]
    qm = quantize_model(layers, 8, per_channel=True)
    assert qm.calibrated_act_clip_max is None
    graph = export_quantized_graph(qm, opset=21, operator_mode="qlinear", X_cal=rng.normal(size=(32, 8)))
    assert "QLinearMatMul" in [n["op_type"] for n in graph["nodes"]]


def test_wht_gptq_edge_mlp_qlinear_parity_report_is_exact() -> None:
    """The Wave 8 EdgeMLP path (`quantize_edge_mlp_wht_gptq` -> `verify_onnx_qlinear_parity`)."""
    rng = np.random.default_rng(7)
    n, d, c = 400, 24, 4
    centers = rng.normal(0.0, 1.5, size=(c, d))
    y = rng.integers(0, c, size=n)
    X = (centers[y] + rng.normal(0.0, 1.0, size=(n, d))).astype(np.float32)
    W0 = rng.normal(0.0, 0.3, size=(d, 32)).astype(np.float32)
    W1 = rng.normal(0.0, 0.3, size=(32, 16)).astype(np.float32)
    W2 = rng.normal(0.0, 0.3, size=(16, c)).astype(np.float32)
    student = EdgeMLP(
        layers=[(W0, np.zeros(32, np.float32)), (W1, np.zeros(16, np.float32)), (W2, np.zeros(c, np.float32))]
    )
    q = quantize_edge_mlp_wht_gptq(student, X[:200], bits=4, seed=0)
    ref_preds = q.forward_int8(X[200:]).argmax(axis=1)
    rep = verify_onnx_qlinear_parity(
        q.qmodel,
        X_cal=q.rotate_input(X[:200]),
        X_eval=q.rotate_input(X[200:]),
        y_eval=y[200:],
        ref_preds=ref_preds,
        opset=21,
    )
    # LFT1 drops the static clips; the parity check must still export the forward_int8 graph.
    assert rep["graph_is_forward_int8"] is True
    assert rep["qlinear_top1_agreement_with_w4a8"] == 1.0


def test_committed_cpu_parity_receipt_meets_0_99_on_every_dataset_and_seed() -> None:
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "onnx_qlinear_parity_cpu.json"
    text = path.read_text(encoding="utf-8")
    assert "/workspace" not in text and "/home/" not in text
    receipt = json.loads(text)
    assert len(receipt["datasets"]) == 10
    for ds_id, row in receipt["datasets"].items():
        cur = row["exporter_current"]
        assert cur["graph_is_forward_int8"] and cur["ort_executed"] and cur["ort_py_allclose"], ds_id
        assert min(cur["onnx_top1_agreement_with_w4a8"]["per_seed"]) >= 0.99, ds_id
        assert row["exporter_legacy"]["graph_is_forward_int8"] is False
        # No loss in ONNX accuracy relative to W4A8.
        for onnx_acc, w4a8_acc in zip(cur["onnx_acc"]["per_seed"], row["w4a8_acc"]["per_seed"]):
            assert onnx_acc >= w4a8_acc, ds_id
    assert receipt["summary"]["current_meets_0_99_everywhere"] is True
