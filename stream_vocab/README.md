# Dynamic vocabulary for streaming ASR

A product name changes faster than an acoustic model. Start with a small local vocabulary and apply it at the next stream boundary. This directory contains two independent, dependency-free examples. The Kotlin example snapshots terms for a decoder. The Dart example handles correction evidence. Neither example opens a microphone, contacts a service or ships a model.

中文说明：临时出现的新术语可以在下次录音时加入解码词表。原音频、上下文和词表都留在本地。词表只影响识别倾向，并不能保证读音相近的名字一定分得清。日常编辑可以删除词条。要处理持续存在的读音混淆，可再对照上级目录的权重编辑实验。

## Kotlin • one vocabulary per recording

With Kotlin/JVM and a JDK installed, run these commands from this directory.

```sh
kotlinc StreamVocabulary.kt StreamVocabularyTest.kt -include-runtime -d vocab-tests.jar
java -jar vocab-tests.jar
```

A host using sherpa-onnx can pass a slash-separated hotword string to the streaming recognizer. Example for a bilingual transducer built with modified beam search and its matching BPE vocabulary:

```kotlin
val words = StreamVocabulary(listOf("API", "MoE", "梯度下降"))
val stream = recognizer.createStream(words.bias)
try {
    // Feed audio and decode in the host's normal loop.
    val partial = words.display(recognizer.getResult(stream).text)
} finally {
    stream.release()
}
```

- Snapshot once, then retain the same vocabulary for the recording. A later edit affects the next stream.
- Each term must contain 2–18 ASCII letters or 2–12 basic Han characters. Empty lines are ignored. Case-insensitive duplicates retain the last spelling. At most 48 distinct terms are accepted. Reject unsupported entries before saving. Match your model's token inventory separately.
- The example converts short letter sequences such as `A P I` to their preferred spelling. Run it on recognizer hypotheses only. Applying it to typed text, code, credentials or pasted URLs can corrupt input.
- Decode-time bias can alter nearby words. Keep the original model, use the same audio for each comparison and report both term hits and complete utterance matches. Include ordinary speech and confusable names as controls. Check false insertions before increasing bias. The examples exercise vocabulary behavior without claiming device latency or recognition accuracy.

## Dart • extract a correction candidate

Run from this directory with Dart 3.

```sh
dart analyze .
dart correction_learner_test.dart
```

```dart
import 'correction_learner.dart';

void main() {
  final candidate = correctedTerm('图形 APY', '图形 API');
  print(candidate); // API
}
```

The extractor compares a dictation hypothesis with the user's edit of that same span. It trims the common prefix and suffix, expands a partial Latin edit to word boundaries, and checks Chinese phrases against a small list of technical endings. It returns a candidate or null. It retains no state and does not train a model.

In an app, compare only the dictated span when an edit is committed. Keep the user's term list editable, deduplicate by case and allow undo. Require repeated evidence or an explicit tap before learning a term if mistakes are costly. Keep sensitive fields and private sessions out of this flow. A lexical heuristic can still admit a private name, a secret made of letters or an unintended correction. Do not use this extractor as a secret scanner.

中文用法：只把同一次听写的原句和用户修改后的对应片段交给函数。返回的是候选词。不要传入聊天记录、密码或整份草稿。是否采纳、保存和撤回由调用方决定。
