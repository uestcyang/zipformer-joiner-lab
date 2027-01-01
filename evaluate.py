"""Paired CPU replay. Only aggregate scores go to stdout."""
import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
from collect_frames import read_wav


def make(model, joiner, threads):
    enc, = model.glob("encoder-*.onnx")
    dec, = model.glob("decoder-*.onnx")
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        encoder=str(enc), decoder=str(dec), joiner=str(joiner),
        tokens=str(model / "tokens.txt"), model_type="zipformer",
        num_threads=threads, decoding_method="modified_beam_search",
        max_active_paths=8, enable_endpoint_detection=False)


def replay(rec, samples):
    stream = rec.create_stream()
    for start in range(0, len(samples), 320):
        stream.accept_waveform(16000, samples[start:start + 320])
        while rec.is_ready(stream):
            rec.decode_stream(stream)
    t = time.perf_counter_ns()
    stream.accept_waveform(16000, np.zeros(15360, dtype="f"))
    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    result = rec.get_result(stream)
    return result, (time.perf_counter_ns() - t) / 1e6


def units(text):
    return re.findall(r"[A-Z]+|[0-9]+|[\u3400-\u9fff]", text.upper())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("edited", type=Path)
    parser.add_argument("tsv", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    base, = args.model.glob("joiner-*.onnx")
    engines = [make(args.model, path, args.threads) for path in (base, args.edited)]
    scores = [[], []]
    times = [[], []]
    seen = set()
    with args.tsv.open(encoding="utf-8", newline="") as f:
        for i, (name, reference) in enumerate(csv.reader(f, delimiter="\t")):
            pcm = read_wav(args.tsv.parent / name)
            digest = hashlib.sha256(pcm).digest()
            if digest in seen or not units(reference):
                raise ValueError(f"duplicate audio or empty reference on row {i+1}")
            seen.add(digest)
            x = np.frombuffer(pcm, dtype="<i2").astype("f") / 32768
            if i == 0:
                for engine in engines:
                    replay(engine, x)
            for j in (i % 2, 1 - i % 2):
                text, ms = replay(engines[j], x)
                scores[j].append(units(text) == units(reference))
                times[j].append(ms)
    if not seen:
        parser.error("empty test set")
    pairs = list(zip(*scores))
    print(json.dumps(dict(n=len(pairs), base_exact=sum(scores[0]), edited_exact=sum(scores[1]),
                          gains=pairs.count((False, True)), losses=pairs.count((True, False)),
                          finish_p50_ms=np.median(times, axis=1).round(2).tolist(),
                          finish_p95_ms=np.percentile(times, 95, axis=1).round(2).tolist(),
                          paired_delta_ms=round(float(np.median(np.subtract(*times[::-1]))), 2))))


if __name__ == "__main__":
    main()
