import 'correction_learner.dart';

void main() {
  const cases = <(String, String, String?)>[
    ('看一下九 AT 的接口', '看一下 QAT 的接口', 'QAT'),
    ('图形 APY', '图形 API', 'API'),
    ('看一下 moE', '看一下 MoE', 'MoE'),
    ('打开 A P I 文档', '打开 API 文档', 'API'),
    ('讨论，向量检所。', '讨论，向量检索。', '向量检索'),
    ('稀输注意力', '稀疏注意力', '稀疏注意力'),
    ('参数亮化', '参数量化', '参数量化'),
    ('', 'API', null),
    ('API', 'API', null),
    ('接口', '接口 API', null),
    ('保留这些字', '保留', null),
    ('今天', '明天', null),
    ('帮我查推里', '帮我查推理', null),
    ('看一下这个', '看一下新接口', null),
    ('test_api', 'test_API', null),
    ('A@api.org', 'A@API.org', null),
    ('https://api/dev', 'https://API/dev', null),
    ('使用 api2', '使用 API2', null),
    ('问一下 123', '问一下 API', null),
    ('old', 'SECRET', null),
    ('old', 'TOKEN', null),
    ('old', 'OTP', null),
    ('old', 'KEY', null),
    ('old', 'PIN', null),
    ('old', 'PASSWORD', null),
    ('test', 'Test', null),
    ('测试', 'ASR API', null),
  ];
  for (final (spoken, edited, expected) in cases) {
    final actual = correctedTerm(spoken, edited);
    if (actual != expected) {
      throw StateError('Expected $expected for "$edited", got $actual');
    }
  }
  if (correctedTerm('a' * 2049, 'API') != null) {
    throw StateError('Oversized input');
  }
  print('${cases.length + 1} correction checks passed');
}
