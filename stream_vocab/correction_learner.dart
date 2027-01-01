/// Infer a single technical term from a local edit to a speech hypothesis.
/// Returns null for appends, deleted text, arbitrary prose and ambiguous edits.
String? correctedTerm(String spoken, String edited) {
  if (spoken.isEmpty ||
      edited.isEmpty ||
      spoken == edited ||
      spoken.length > 2048 ||
      edited.length > 2048)
    return null;
  final n = spoken.length, m = edited.length;
  int i = 0, j = 0;
  while (i < n && i < m && spoken[i] == edited[i]) {
    i++;
  }
  while (j < n - i && j < m - i && spoken[n - 1 - j] == edited[m - 1 - j]) {
    j++;
  }
  if (i == n || i == m || i + j == m || n - i - j > 20 || m - i - j > 18)
    return null;
  final old = spoken.substring(i, n - j).trim();
  if (RegExp(r'[0-9@:/_\n]').hasMatch(old)) return null;
  final letters = RegExp('[A-Za-z]');
  final risky = RegExp(r'[0-9_@./:#=+-]');
  final separator = RegExp(r'[\s，。！？：、,!?；;]');
  int left = i, right = m - j;
  while (left < right && edited[left].trim().isEmpty) {
    left++;
  }
  while (left < right && edited[right - 1].trim().isEmpty) {
    right--;
  }
  if (left == right) return null;
  if (letters.hasMatch(edited[left])) {
    while (left > 0 && letters.hasMatch(edited[left - 1])) {
      left--;
    }
    while (right < m && letters.hasMatch(edited[right])) {
      right++;
    }
    final term = edited.substring(left, right);
    if (!RegExp(r'^[A-Za-z]{2,12}$').hasMatch(term) ||
        !RegExp(r'[A-Z]').hasMatch(term.substring(1)) ||
        (left > 0 && risky.hasMatch(edited[left - 1])) ||
        (right < m && risky.hasMatch(edited[right])) ||
        (old.isEmpty && left == i && right == m - j) ||
        RegExp(
          r'^(?:OTP|PIN|PASSWORD|SECRET|TOKEN|KEY)$',
          caseSensitive: false,
        ).hasMatch(term))
      return null;
    return term;
  }
  if (old.isEmpty) return null;
  // Avoid retaining a sentence just because its final word is technical.
  final begin = edited.lastIndexOf(separator, left - 1 < 0 ? 0 : left - 1) + 1;
  final stop = edited.indexOf(separator, right);
  final phrase = edited.substring(begin, stop < 0 ? m : stop);
  if (!RegExp(
        r'^[\u4e00-\u9fff]{2,8}(?:编程|蒸馏|量化|注意力|微调|推理|检索|模型|缓存|路由|解码|向量|算法|权重)$',
      ).hasMatch(phrase) ||
      RegExp('我|你|他|请|把|的|这|那|了|用|要|不|让|是|还|帮|再|先').hasMatch(phrase))
    return null;
  return phrase;
}
