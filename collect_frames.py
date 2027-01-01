"""Collect local calibration frames for a two-token suffix confusion."""
import argparse
import hashlib
import wave
from pathlib import Path

import kaldi_native_fbank as fbank
import numpy as np

from joiner_edit import session


def read_wav(path):
    with wave.open(str(path)) as wav:
        if wav.getparams()[:3] != (1, 2, 16000) or wav.getcomptype() != "NONE":
            raise ValueError("expected mono 16 kHz PCM16 WAV")
        pcm = wav.readframes(wav.getnframes())
    if len(pcm) < 3200:
        raise ValueError("clip shorter than 100 ms")
    return pcm


def encode(encoder, pcm):
    opts = fbank.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    audio = np.frombuffer(pcm, dtype="<i2").astype("f") / 32768
    fb = fbank.OnlineFbank(opts)
    fb.accept_waveform(16000, np.pad(audio, (0, 9600)).tolist())
    fb.input_finished()
    x = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])
    inputs = encoder.get_inputs()
    if inputs[0].shape != [1, 39, 80]:
        raise ValueError("expected the 39-frame streaming encoder")
    state = {i.name: np.zeros(i.shape, np.int64 if i.type == "tensor(int64)" else np.float32)
             for i in inputs[1:]}
    frames = []
    for start in range(0, len(x) - 38, 32):
        output, *next_state = encoder.run(None, {"x": x[None, start:start+39], **state})
        state = dict(zip(state, next_state, strict=True))
        frames.append(output[0])
    return np.concatenate(frames)


def collect(model, positive, negative, context, suffix):
    def load(pattern):
        path, = model.glob(pattern + "-*.onnx")
        return session(str(path))

    enc, dec, join = (load(k) for k in ("encoder", "decoder", "joiner"))
    width = join.get_outputs()[0].shape[1]
    if len(context) != 2 or not suffix or not all(0 < k < width for k in [*context, *suffix]):
        raise ValueError("expected two context IDs and valid nonblank suffix IDs")
    fixed = dec.run(None, {"y": np.array([context], dtype=np.int64)})[0]
    blank = dec.run(None, {"y": np.array([[-1, 0]], dtype=np.int64)})[0]
    pos, neg, seen = [], [], set()
    for folder, is_target in [(positive, True), (negative, False)]:
        files = sorted(folder.glob("*.wav"))
        if not files:
            raise ValueError("both calibration directories must contain .wav files")
        for path in files:
            pcm = read_wav(path)
            digest = hashlib.sha256(pcm).digest()
            if digest in seen:
                raise ValueError("duplicate PCM in calibration data")
            seen.add(digest)
            e = encode(enc, pcm)
            h = np.tanh(e + fixed)
            if is_target:
                z = join.run(None, {"encoder_out": e,
                                    "decoder_out": np.repeat(fixed, len(e), axis=0)})[0]
                # Keep only frames where a competing suffix is plausible.
                plausible = z[:, suffix].max(axis=1) > z[:, 0] - 10.
                pos.append(h[plausible])
            else:
                neg.extend([h, np.tanh(e + blank)])
    p, n = np.vstack(pos), np.vstack(neg)
    if not len(p):
        raise ValueError("no competing suffix frames found")
    return p, n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "positive", "negative", "output"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--context", type=int, nargs=2, required=True)
    ap.add_argument("--suffix", type=int, nargs="+", required=True)
    a = ap.parse_args()
    p, n = collect(a.model, a.positive, a.negative, a.context, a.suffix)
    with a.output.open("xb") as f:
        np.savez(f, positive=p, negative=n)
    print("positive", p.shape, "negative", n.shape)


if __name__ == "__main__":
    main()
