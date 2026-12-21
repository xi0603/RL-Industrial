# -*- coding: utf-8 -*-
"""
离线 DQN Agent（PyTorch 干净实现）。

为什么不用 stable-baselines3 的 DQN 然后 hack _setup_learn？
原项目就是这么干的——重写私有方法绕过环境交互，脆弱且不可控。
这里直接实现离线 DQN 核心：
- 经验来自标注数据（不是环境交互）
- Q-network + target network（软更新）
- Hubert loss（比 MSE 更稳）
- 可复现种子、梯度裁剪、checkpoint
- CQL（Conservative Q-Learning）正则项，抑制离线场景下对数据外动作的过高估计

面试可讲点：为什么离线 RL 不用 environment step、target network 解决什么、
Double DQN 怎么抑制过高估计、CQL 为什么能缓解离线数据分布外动作的高估。
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from marketing_agent.config.settings import settings


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """标准 experience replay，numpy 存储，采样时转 tensor。"""

    def __init__(self, state_dim: int, capacity: int, seed: int):
        self.capacity = capacity
        self.pos = 0
        self.rng = np.random.default_rng(seed)
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.size = 0

    def add(self, s, a, r, s_, done):
        i = self.pos
        self.states[i] = s
        self.actions[i] = a
        self.rewards[i] = r
        self.next_states[i] = s_
        self.dones[i] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.states[idx]),
            torch.as_tensor(self.actions[idx]),
            torch.as_tensor(self.rewards[idx]),
            torch.as_tensor(self.next_states[idx]),
            torch.as_tensor(self.dones[idx]),
        )


class OfflineDQNAgent:
    def __init__(self, state_dim: int, n_actions: int, seed: int = None):
        self.seed = seed if seed is not None else settings.seed
        self._seed_everything()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.q = QNetwork(state_dim, n_actions).to(self.device)
        self.q_target = QNetwork(state_dim, n_actions).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.AdamW(self.q.parameters(), lr=settings.learning_rate)
        self.buffer = ReplayBuffer(state_dim, settings.buffer_size, self.seed)
        self.n_actions = n_actions
        self.steps = 0

    def _seed_everything(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)

    def fill_buffer(self, transitions):
        for t in transitions:
            self.buffer.add(
                t["state"], t["action"], t["reward"], t["next_state"], t["done"]
            )
        print(f"[buffer] 已填充 {self.buffer.size} 条经验")

    def train_step(self) -> float:
        if self.buffer.size < settings.batch_size:
            return 0.0
        s, a, r, s_, done = self.buffer.sample(settings.batch_size)
        s, a, r, s_, done = [x.to(self.device) for x in (s, a, r, s_, done)]

        # 当前 Q(s,a)
        q_all = self.q(s)
        q_a = q_all.gather(1, a.unsqueeze(1)).squeeze(1)

        # Double DQN：用 q 选动作，用 q_target 评估，抑制过高估计
        with torch.no_grad():
            next_actions = self.q(s_).argmax(dim=1, keepdim=True)
            q_next = self.q_target(s_).gather(1, next_actions).squeeze(1)
            target = r + settings.gamma * (1 - done) * q_next

        # CQL 正则项：压低数据里没出现过的动作的 Q 值，抬高出现过的。
        # 离线数据覆盖不到所有动作，普通 DQN 会给没见过的动作估出虚高的 Q 值。
        cql_regularizer = torch.logsumexp(q_all, dim=1).mean() - q_a.mean()
        loss = F.huber_loss(q_a, target) + settings.cql_alpha * cql_regularizer

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
        self.optimizer.step()

        # 软更新目标网络
        with torch.no_grad():
            for p, tp in zip(self.q.parameters(), self.q_target.parameters()):
                tp.data.mul_(1 - settings.tau).add_(p.data * settings.tau)

        self.steps += 1
        return float(loss.item())

    def train(self, total_timesteps: int | None = None):
        total = total_timesteps or settings.total_timesteps
        running = 0.0
        for step in range(1, total + 1):
            loss = self.train_step()
            running += loss
            if step % 500 == 0:
                print(f"[train] step={step}/{total} avg_loss={running/500:.4f}")
                running = 0.0

    def eval_loss(self, transitions: list[dict]) -> float:
        """在给定 transition 集合上计算平均损失，不更新参数。用于留出集检测过拟合。"""
        if not transitions:
            return 0.0
        s = torch.as_tensor(np.stack([t["state"] for t in transitions])).to(self.device)
        a = torch.as_tensor([t["action"] for t in transitions]).to(self.device)
        r = torch.as_tensor([t["reward"] for t in transitions],
                            dtype=torch.float32).to(self.device)
        s_ = torch.as_tensor(np.stack([t["next_state"] for t in transitions])).to(self.device)
        d = torch.as_tensor([t["done"] for t in transitions],
                            dtype=torch.float32).to(self.device)
        self.q.eval()
        with torch.no_grad():
            q_a = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
            next_actions = self.q(s_).argmax(dim=1, keepdim=True)
            q_next = self.q_target(s_).gather(1, next_actions).squeeze(1)
            target = r + settings.gamma * (1 - d) * q_next
            loss = F.huber_loss(q_a, target)
        self.q.train()
        return float(loss.item())

    def predict(self, state: np.ndarray, deterministic: bool = True) -> int:
        self.q.eval()
        with torch.no_grad():
            x = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            if deterministic:
                action = self.q(x).argmax(dim=1).item()
            else:
                probs = F.softmax(self.q(x), dim=1)
                action = torch.multinomial(probs, 1).item()
        self.q.train()
        return action

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "q_state_dict": self.q.state_dict(),
            "n_actions": self.n_actions,
            "steps": self.steps,
            "seed": self.seed,
        }, path)
        print(f"[save] 模型已保存: {path}")

    @classmethod
    def load(cls, path: str | Path, state_dim: int):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)   # 只加载权重，不反序列化任意对象
        agent = cls(state_dim, ckpt["n_actions"], seed=ckpt["seed"])
        agent.q.load_state_dict(ckpt["q_state_dict"])
        agent.q_target.load_state_dict(ckpt["q_state_dict"])
        agent.steps = ckpt["steps"]
        return agent
