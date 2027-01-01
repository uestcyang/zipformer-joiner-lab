# What the measurements cover

These are local engineering results on 132 synthetic Mandarin and mixed English utterances. The set contains 44 prompts spoken by three synthetic voice profiles. Ten prompts contain the target name, twelve contain near sounds, fourteen cover other names and eight are Mandarin controls. The voices were reused from development and the test PCM was held out from fitting. The prompts heavily favor code-switching. The results do not estimate general dictation accuracy or any individual's speech.

## Public example

The WAV collector and three-gain example in the README were run from the unmodified bilingual joiner with 24 positive and 30 control clips. They produced 457 positive and 2,880 control frames. The exported joiner grew from 3,228,404 to 3,255,759 bytes. Python CPU replay, with no custom hotwords, scored 47 → 48 exact sentences out of 132, with two corrections and one regression. The paired median change in finalization was +0.66 ms. This small difference is inconclusive.

The source clips and private models are excluded. The code supports repeating the procedure with your own recordings. The built-in toy tests exercise the export and numerical checks independently of any speech data.

## Separate Android experiment

These runs used a private, multi-stage bilingual model. Its last edit used aligned frames, background controls and ten programmed token gains. Earlier stages include other fitted corrections. The public three-gain example cannot reconstruct that model on its own.

Android 35 x86-64 emulator with two virtual CPUs, ONNX CPU inference, loaded models, a warm-up before measurement, rotating order within each utterance. Finalization measures wall time after the last audio chunk, including zero padding and decoding. First text records the duration of audio consumed before nonempty text, excluding capture and display overhead. The two columns measure different things.

| Configuration | Sentence exact | Target hits | First text p50 | Finish p50 | Finish p95 |
|---|---:|---:|---:|---:|---:|
| Chinese 14M, greedy, two threads | 15/132 | 0/30 | 440 ms | 25.34 ms | 47.66 ms |
| Adapted bilingual, beam 8, two threads | 83/132 | 30/30 | 420 ms | 146.47 ms | 310.57 ms |
| Adapted bilingual, beam 8, one thread | 83/132 | 30/30 | 420 ms | 96.56 ms | 183.56 ms |

The original Chinese model used 640-sample chunks and 9,600 samples of final padding. Both bilingual runs used 320 and 15,360 respectively. That comparison changes multiple variables. The bilingual runs had identical normalized transcripts. Their paired median finish-time difference was -45.27 ms for one thread. Timing varies with host load and CPU topology. No physical handset benchmark was performed.

A separate paired run changed only the joiner, keeping the bilingual encoder, decoder, hotwords, formatting, eight paths and single thread fixed.

| Joiner | Sentence exact | Target hits | Finish p50 |
|---|---:|---:|---:|
| Stock bilingual | 56/132 | 13/30 | 100.88 ms |
| All private edits | 83/132 | 30/30 | 104.61 ms |

There were 31 corrections and four regressions. The paired median finish-time change was +3.57 ms. The Mandarin-only subset remained at 22/24. The stock-to-adapted difference includes every joiner edit. In a separate comparison of the final two private versions, the last edit took exact sentences from 74 to 83 and target hits from 16 to 30. One regression dropped part of a command after the target word. Check full utterances before deployment.

## Numerical cross-check

Given the original calibration matrices, the public fitter reproduced all 512 float32 direction coefficients of the last private edit. With the same preceding checkpoint and gains, the public Clip graph and a two-ReLU implementation agreed on top-1 for 2,048 random pairs of 512-dimensional inputs. Maximum absolute logit difference was 0.00001526. This checks the implementation, not transcription quality.

Tested locally using Python 3.12, NumPy 2.6.0, SciPy 1.18.1, ONNX 1.24.0, ONNX Runtime 1.32.0, kaldi-native-fbank 1.24.0 and sherpa-onnx 1.12.26 for the Python replay.
