package lab.zipformer

fun main() {
    val saved = mutableListOf("API", "MoE", "  ", "梯度下降", " api ", "API", "AP")
    val first = StreamVocabulary(saved)
    check(first.bias == "API/MOE/梯度下降/AP")
    check(first.display("看一下 A P I 和 moe") == "看一下 API 和 MoE")
    check(first.display("AP I") == "API")
    check(first.display("看一下aPi") == "看一下API")
    check(first.display("A P I，A P") == "API，AP")
    for (s in listOf("rapid", "api.py", "api/test", "my_api", "api-2", "api@lab", "api2", "梯度下降")) {
        check(first.display(s) == s)
    }
    saved.add("JIT")
    check(first.display("J I T") == "J I T")
    check(StreamVocabulary(saved).display("J I T") == "JIT")
    check(StreamVocabulary(emptyList()).bias.isEmpty())
    check(StreamVocabulary(listOf("梯度下降")).display("A P I") == "A P I")
    fun rejects(words: List<String>) {
        check(runCatching { StreamVocabulary(words) }.exceptionOrNull() is IllegalArgumentException)
    }
    for (invalid in listOf("x", "xy/ab", "xy:2", "ab\ncd", "ab cd", "测试1", "x".repeat(19), "词".repeat(13))) {
        rejects(listOf(invalid))
    }
    val many = List(49) { "T" + ('A' + it / 26) + ('A' + it % 26) }
    check(StreamVocabulary(many.take(48)).bias.split('/').size == 48)
    rejects(many)
    println("Stream vocabulary checks passed")
}
