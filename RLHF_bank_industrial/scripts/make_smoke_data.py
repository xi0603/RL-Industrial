"""生成冒烟测试用的最小数据集。只用于验证流程能走通，不代表真实数据分布。

每条样本包含：customer / agent / rejected / chosen_a / chosen_b。
- rejected 是明显更差的回复，供奖励模型做偏好学习
- chosen_a / chosen_b 是两位标注员对同一偏好对的选择，供标注一致性（kappa）计算
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 支持直接运行脚本

from config import RAW_DATA, SEED, ensure_dirs

TOPICS = [
    {
        "question": "银行卡被冻结了怎么办",
        "answer": "请携带本人身份证前往任意网点办理解冻，具体以柜台审核为准。",
        "rejected": "这个我不清楚，您随便试试吧。",
    },
    {
        "question": "手机银行登录不上",
        "answer": "请检查网络后重试，如仍无法登录可拨打客服热线协助处理。",
        "rejected": "重启手机就好了。",
    },
    {
        "question": "跨行转账多久到账",
        "answer": "同行转账一般实时到账，跨行转账到账时间以收款行为准。",
        "rejected": "马上就到的，放心。",
    },
    {
        "question": "信用卡额度怎么调整",
        "answer": "信用卡额度由系统综合评估，您可以通过手机银行申请调整。",
        "rejected": "额度是系统定的，没办法。",
    },
]
VARIANTS = [
    ("我在手机上看不到进度", "如涉及具体账户信息，请通过官方渠道核实后办理。"),
    ("今天上午刚发现这个问题", "建议您先确认账户状态，再按页面提示操作。"),
    ("之前没有遇到过这种情况", "如有疑问可携带证件到就近网点咨询。"),
    ("家人也遇到了同样的问题", "请用本人账户操作，不要向他人透露验证码。"),
    ("已经等了很长时间了", "处理时效以网点或官方客服告知为准。"),
    ("想确认具体需要哪些材料", "具体材料清单以办理网点的要求为准。"),
    ("能帮我查一下原因吗", "您可以通过客服热线或官方 App 查询办理进度。"),
    ("着急用卡，想尽快处理", "建议优先联系官方客服确认紧急处理方式。"),
]


def main(size: int = 32):
    ensure_dirs()
    rng = random.Random(SEED)
    rows = []
    for i in range(size):
        topic = TOPICS[i % len(TOPICS)]
        variant_q, variant_a = VARIANTS[(i // len(TOPICS)) % len(VARIANTS)]
        agree = rng.random() < 0.8
        chosen_a = 1 if i % 4 else 0
        chosen_b = chosen_a if agree else 1 - chosen_a
        rows.append({
            "customer": f"{topic['question']}，{variant_q}（编号 {i}）",
            "agent": f"{topic['answer']}{variant_a}",
            "rejected": topic["rejected"],
            "chosen_a": chosen_a,
            "chosen_b": chosen_b,
        })
    with open(RAW_DATA, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"已生成 {size} 条冒烟数据: {RAW_DATA}")


if __name__ == "__main__":
    main()
