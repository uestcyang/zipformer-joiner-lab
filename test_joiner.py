import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from joiner_edit import compile_edit, fit, session, verify


def toy():
    inp = [helper.make_tensor_value_info(k, TensorProto.FLOAT, ["N", 2])
           for k in ("encoder_out", "decoder_out")]
    out = helper.make_tensor_value_info("logit", TensorProto.FLOAT, ["N", 4])
    weights = numpy_helper.from_array(np.arange(8, dtype="f").reshape(2, 4), "weights")
    graph = helper.make_graph([
        helper.make_node("Add", [k.name for k in inp], ["sum"]),
        helper.make_node("Tanh", ["sum"], ["hidden"]),
        helper.make_node("MatMul", ["hidden", "weights"], ["logit"]),
    ], "toy", inp, [out], [weights])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    return model.SerializeToString()


class EditTests(unittest.TestCase):
    def test_edit_and_caps(self):
        raw = toy()
        w = np.array([3, 0, 0], "f")
        gains = {0: 1, 3: -6}
        edited = compile_edit(raw, w, gains)
        verify(raw, edited, w, gains)
        x = np.array([[-2, 0], [0, 0], [2, 0]], "f")
        feed = {"encoder_out": x, "decoder_out": x * 0}
        delta = session(edited).run(None, feed)[0] - session(raw).run(None, feed)[0]
        np.testing.assert_allclose(delta[:, 0], [0, .4/.95, 1], atol=1e-6)
        np.testing.assert_array_equal(delta[:, 1:3], 0)
        np.testing.assert_allclose(delta[:, 3], -6 * delta[:, 0], atol=1e-6)
        with self.assertRaises(ValueError):
            compile_edit(edited, w, gains)

    def test_fit(self):
        p = np.array([[1, 0], [.8, .1], [.9, -.1]])
        w = fit(p, -p)
        self.assertGreater((p @ w[:-1] + w[-1]).min(), .5)
        self.assertLess((-p @ w[:-1] + w[-1]).max(), -.4)
        edited = compile_edit(toy(), w, {1: 1})
        verify(toy(), edited, w, {1: 1})

    def test_invalid(self):
        for w, gains in [([1, 0], {0: 1}), ([1, 0, 0], {4: 1}),
                         ([1, 0, 0], {-1: 1}), ([1, 0, 0], {0: np.inf}),
                         ([0, np.nan, 0], {0: 1}), ([1, 0, 0], {})]:
            with self.assertRaises(ValueError):
                compile_edit(toy(), w, gains)
        with self.assertRaises(ValueError):
            fit(np.empty((0, 2)), np.ones((1, 2)))


if __name__ == "__main__":
    unittest.main()
