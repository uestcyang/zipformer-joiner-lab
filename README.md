# Zipformer Joiner Lab

Edit a streaming speech recognizer when it keeps adding a suffix to a short name. This Python toolkit writes a bounded correction into an ONNX transducer joiner. The encoder, decoder, original parameters and public tensor interface stay intact. The exported graph runs without Python.

中文简介：给中英混说的流式 Zipformer 增加一个有幅度上限的纠错方向。可直接写入指定方向，也可用本地正反样本拟合。支持新旧模型逐句对照。仓库只含代码和汇总数据，不含录音、个人词表、模型或应用安装包。

[Experiment notes and limits](EXPERIMENTS.md) · [MIT license](LICENSE)

## Add words without retraining

[Dynamic vocabulary for streaming ASR](stream_vocab/) shows how to favor new terms on the next recording, normalize spelled initials and learn from corrections. Run the Kotlin and Dart examples independently. No microphone, Android SDK or downloaded weights are required for the examples.

中文用法见[动态听写词表](stream_vocab/)。词表在录音开始时生效。你可以先测试热词偏置，遇到长期稳定的误识别再评估下方的权重编辑。

## What changes

The joiner combines an acoustic vector e with a decoder context d. For each frame the added branch computes

```text
h = tanh(e + d)
gate = clip((h @ w + b + 0.40) / 0.95, 0, 1)
new_logits = old_logits + gate * token_gains
```

A gain of -6 can remove at most six logit units from one specified token. Unlisted logits stay unchanged. Beam search can still change subsequent words. Inspect full transcripts for truncation and regressions. The decoder can share a two-token history between a name and a legitimate English word.

Two ways to choose the direction are included. The direct mode takes a vector you provide. The fitted mode uses SciPy L-BFGS-B on a weighted squared-hinge objective with L2 regularization. Only the direction and intercept are fitted. The token IDs, gains and thresholds are programmed explicitly. This is a hybrid weight-editing experiment, with no claim to reproduce a specific paper.

## Run the tests

Use Python 3.11 or 3.12 in an isolated environment. The tests construct a tiny ONNX model locally.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

## Try the bilingual model

Use the upstream [sherpa-onnx bilingual mobile archive](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-mobile.tar.bz2). Verify the archive SHA-256 before extracting it.

```text
45b8d04fe8faf5146397ff2e71d90ca8effdfcbe9adc30fdce769e92cabd6b03
```

Point MODEL to a directory with exactly one encoder, decoder and joiner ONNX file plus tokens.txt. Use the matching decoder and vocabulary. The tested base joiner SHA-256 is `1ed689c5ed19dbaa725d9d191bb4822b5f4855a39e1ffd28cbc1f340d25b2ee0`. Keep outputs outside the model directory. Load only trusted models.

For the example, put short, mono 16 kHz signed PCM16 WAV clips of a name ending in “MP RO” into calibration/positive. Put similar words where the suffix should survive, including “improve”, “improved” and “improvement”, and unrelated speech into calibration/negative. Use separate prompts and speakers for evaluation. Verify token IDs in tokens.txt before changing models.

```sh
MODEL=./sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20-mobile
JOINER="$MODEL/joiner-epoch-99-avg-1.int8.onnx"
python collect_frames.py "$MODEL" calibration/positive calibration/negative frames.npz \
  --context 224 173 --suffix 200 9
python joiner_edit.py "$JOINER" edited.onnx --fit frames.npz \
  --gain 0:1 --gain 200:-6 --gain 9:-6
python evaluate.py "$MODEL" edited.onnx heldout.tsv
```

Each heldout.tsv line contains a WAV path relative to the TSV, one tab, and its reference transcript. Omit the header. The evaluation alternates models for each utterance and reports aggregate counts, including newly correct and newly wrong sentences. Timing covers the final padding and decoding after the last audio chunk. This CPU runner uses eight hypotheses, no hotwords and no endpoint resets. It accepts short clips. It ignores punctuation and case, groups English letters and digits, and splits Chinese characters.

The collector assumes a 39-frame input with stride 32, 80-bin features, blank ID 0 and a two-token predictor. It probes the chosen history throughout each short clip, retaining frames where a suffix logit is within ten units of blank or higher. It uses fixed and initial histories for controls. This is a starting point. Longer utterances need alignment. The CLI rejects duplicate calibration PCM and duplicate evaluation PCM within each run. Keep the two sets disjoint yourself.

## Supply a direction directly

Save a one-dimensional float array of length D + 1 with `numpy.save`. Its last entry is the intercept. For the tested model D is 512. A zero vector with intercept 0 produces a partially open gate. Use an intercept below -0.4 with zero coefficients for a no-op check.

```sh
python joiner_edit.py "$JOINER" custom.onnx --direction direction.npy --gain 200:-2
```

For custom fitting, provide an NPZ with two finite matrices named `positive` and `negative`, one row per joiner activation after tanh. Every export checks the graph and compares its logits against the NumPy formula on three batch sizes. Outputs use exclusive creation. Keep the original file for rollback.

The code is MIT licensed. Weights and data remain subject to their respective licenses. No private checkpoints, calibration data or user transcripts are distributed. Keep generated features and weights private unless you have clearance to publish them.
