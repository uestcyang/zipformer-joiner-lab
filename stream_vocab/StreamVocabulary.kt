package lab.zipformer

/**
 * Snapshot the vocabulary once per audio stream. Use bias as the argument
 * to sherpa-onnx createStream. Apply display only to ASR hypotheses.
 */
class StreamVocabulary(terms: Iterable<String>) {
    private val words = linkedMapOf<String, String>()

    init {
        for (term in terms) {
            val word = term.trim()
            if (word.isEmpty()) continue
            require(valid.matches(word)) { "Expected 2–18 ASCII letters or 2–12 basic Han characters" }
            words[word.uppercase()] = word
            require(words.size <= 48) { "At most 48 distinct words" }
        }
    }

    val bias: String = words.keys.joinToString("/")
    private val latin = words.keys.filter { it.first() in 'A'..'Z' }

    // Longest first so a short initialism cannot consume part of a longer one.
    private val spelling = if (latin.isEmpty()) null else Regex(
        "(?<![a-zA-Z0-9_./@-])(?:" +
            latin.sortedByDescending { it.length }.joinToString("|") {
                if (it.length <= 5) it.toList().joinToString(" *") else it
            } + ")(?![a-zA-Z0-9_./@-])", RegexOption.IGNORE_CASE
    )

    fun display(hypothesis: String): String = spelling?.replace(hypothesis) {
        words[it.value.replace(" ", "").uppercase()] ?: it.value
    } ?: hypothesis

    private companion object {
        val valid = Regex("[a-zA-Z]{2,18}|[\\u4e00-\\u9fff]{2,12}")
    }
}
