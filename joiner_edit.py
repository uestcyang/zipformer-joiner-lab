"""Write a bounded logit edit into a streaming transducer joiner."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort
from scipy.optimize import minimize


def fit(positive, negative):
    """Fit one direction by weighted squared hinge loss. No backbone gradients."""
    p, n = (np.asarray(a, dtype=np.float64) for a in (positive, negative))
    if any(a.ndim != 2 or not a.size or not np.isfinite(a).all() for a in (p, n)):
        raise ValueError("expected two finite, nonempty matrices")
    x = np.vstack([p, n])
    x = np.column_stack([x, np.ones(len(x))])
    x[len(p):] *= -1
    weight = np.where(np.arange(len(x)) < len(p), 1., .65)

    def objective(w):
        error = np.maximum(0, 1 - x @ w)
        loss = w @ w + .5 * np.dot(weight, error * error)
        return loss, 2 * w - x.T @ (weight * error)

    result = minimize(objective, np.zeros(x.shape[1]), jac=True,
                      method="L-BFGS-B", options={"maxiter": 90})
    if not result.success and result.status != 1:
        raise ValueError(result.message)
    return result.x.astype(np.float32)


def session(raw):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])


def compile_edit(raw, direction, changes, low=-.4, high=.55):
    """Return new bytes. Preserve all original initializers and the public I/O."""
    model = onnx.load_model_from_string(raw)
    graph = model.graph
    if len(graph.output) != 1 or [v.name for v in graph.input] != ["encoder_out", "decoder_out"]:
        raise ValueError("expected a two-input Zipformer joiner")
    add, tanh = graph.node[:2]
    if (add.op_type != "Add" or set(add.input) != {"encoder_out", "decoder_out"}
            or tanh.op_type != "Tanh" or tanh.input[0] != add.output[0]):
        raise ValueError("expected Tanh(Add(encoder_out, decoder_out))")
    width = graph.input[0].type.tensor_type.shape.dim[1].dim_value
    vocab = graph.output[0].type.tensor_type.shape.dim[1].dim_value
    w = np.asarray(direction, dtype=np.float32)
    if not width or not vocab or w.shape != (width + 1,) or not np.isfinite(w).all():
        raise ValueError("bad activation width or direction")
    if not np.isfinite([low, high]).all() or not low < high or not changes:
        raise ValueError("invalid thresholds or empty edit")
    delta = np.zeros((1, vocab), np.float32)
    for token, value in changes.items():
        if not isinstance(token, int) or not 0 <= token < vocab or not np.isfinite(value):
            raise ValueError("bad token or gain")
        delta[0, token] = value
    if any(v.name.startswith("jl_") for v in graph.initializer):
        raise ValueError("already edited")
    out = graph.output[0].name
    producer = [node for node in graph.node if out in node.output]
    if len(producer) != 1 or any(out in node.input for node in graph.node):
        raise ValueError("expected terminal logits")
    producer[0].output[list(producer[0].output).index(out)] = "jl_original"
    params = {"jl_w": w[:-1, None], "jl_b": np.array([w[-1] - low], "f"),
              "jl_cap": np.array([high-low], "f"), "jl_zero": np.zeros(1, "f"),
              "jl_gain": (delta / (high-low)).astype("f")}
    graph.initializer.extend(numpy_helper.from_array(v, name) for name, v in params.items())
    for op, inputs, output in [
        ("MatMul", [tanh.output[0], "jl_w"], "jl_score"),
        ("Add", ["jl_score", "jl_b"], "jl_shift"),
        ("Clip", ["jl_shift", "jl_zero", "jl_cap"], "jl_gate"),
        ("MatMul", ["jl_gate", "jl_gain"], "jl_change"),
        ("Add", ["jl_original", "jl_change"], out),
    ]:
        graph.node.append(helper.make_node(op, inputs, [output]))
    onnx.checker.check_model(model)
    return model.SerializeToString()


def verify(raw, edited, w, changes):
    """Cross-check the exported graph against the explicit NumPy formula."""
    base, new = session(raw), session(edited)
    rng = np.random.default_rng(42)
    for batch in (1, 8, 31):
        feed = {k: rng.standard_normal((batch, len(w)-1)).astype("f")
                for k in ("encoder_out", "decoder_out")}
        y = base.run(None, feed)[0]
        gate = np.clip((np.tanh(sum(feed.values())) @ w[:-1] + w[-1] + .4) / .95, 0, 1)
        for k, value in changes.items():
            y[:, k] += gate * value
        np.testing.assert_allclose(new.run(None, feed)[0], y, atol=3e-5, rtol=1e-5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("joiner", type=Path)
    ap.add_argument("output", type=Path)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--fit", type=Path, help="NPZ with positive and negative frame matrices")
    source.add_argument("--direction", type=Path, help="NPY with D coefficients then intercept")
    ap.add_argument("--gain", action="append", required=True, help="token_id:logit_delta")
    args = ap.parse_args()
    changes = {}
    for pair in args.gain:
        tok, value = pair.split(":")
        if int(tok) in changes:
            ap.error("duplicate token ID")
        changes[int(tok)] = float(value)
    if args.fit:
        with np.load(args.fit, allow_pickle=False) as data:
            w = fit(data["positive"], data["negative"])
    else:
        w = np.load(args.direction, allow_pickle=False).astype("f")
    raw = args.joiner.read_bytes()
    edited = compile_edit(raw, w, changes)
    verify(raw, edited, w, changes)
    with args.output.open("xb") as f:
        f.write(edited)
    for label, blob in [("base", raw), ("edited", edited)]:
        print(label, len(blob), hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
