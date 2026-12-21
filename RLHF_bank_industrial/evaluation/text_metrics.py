"""文本质量指标，不依赖模型。"""
import re
from collections import Counter

# 中文按字切分，英文和数字按词切分
_TOKEN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z]+|\d+")


def repetitive_rate(text: str) -> float:
    """重复率：出现最多的二元组占全部二元组的比例，用来检测复读机式退化。"""
    tokens = _TOKEN.findall(text)
    if len(tokens) < 3:
        return 0.0
    bigrams = list(zip(tokens, tokens[1:], strict=False))
    return Counter(bigrams).most_common(1)[0][1] / len(bigrams)


