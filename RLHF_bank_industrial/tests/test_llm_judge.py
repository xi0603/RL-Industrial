"""LLM 评审的位置交换去偏：A、B 两个标签对应固定的回答内容，只改变呈现的先后顺序。"""
from evaluation.llm_judge import LLMJudge


def _judge(ask) -> LLMJudge:
    judge = object.__new__(LLMJudge)
    judge._ask = ask
    return judge


def test_两次判定指向同一回答则采信():
    # 无论谁排在前面，评审都认为 A 更好
    judge = _judge(lambda q, first, second, label: "A")
    assert judge.judge_pair("问题", "回答甲", "回答乙") == "A"


def test_只偏向排在前面的回答时记平局():
    # 这个评审总是选排在第一位的回答，说明结论来自位置而不是内容
    def always_first(question, first, second, first_label):
        return first_label
    assert _judge(always_first).judge_pair("问题", "回答甲", "回答乙") == "TIE"


def test_任一次判平局即平局():
    answers = iter(["A", "TIE"])
    judge = _judge(lambda *args: next(answers))
    assert judge.judge_pair("问题", "回答甲", "回答乙") == "TIE"


def test_中文回复中的判定可被识别():
    from evaluation.llm_judge import _VERDICT
    assert _VERDICT.search("回答A更好").group(1) == "A"
    assert _VERDICT.search("TIE").group(1) == "TIE"
    assert _VERDICT.search("ABORT") is None
