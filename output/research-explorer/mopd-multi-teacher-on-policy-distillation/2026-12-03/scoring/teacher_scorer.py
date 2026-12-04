"""
Teacher scoring interface for multi-teacher on-policy distillation (MOPD).

设计目标
--------
1. 同源约束:所有专才从学生的 SFT checkpoint 分叉,因此 tokenizer 与词表完全一致。
   本模块在入口处断言这一点;跨词表不在本研究的范围内。
2. 两条打分路径:
   - ``topk_kl_intersection``:便宜,用于 K 扫描的网格实验。
   - ``full_vocab_kl_from_hidden``:精确反向 KL,用于复核 K∈{1,4,16} 的主结论。
3. 教师权重换载而非共驻:GPU 上只保留一个模型体,其余是 CPU 快照。

为什么全词表路径不需要落盘 logits
----------------------------------
对某个位置,记学生分布 p_s、教师分布 p_t。教师最后层隐状态 h(维度 d),
输出头 W(|V|×d)与偏置 b:

    z_v       = W_v · h + b_v
    log p_t(v)= z_v − logZ,   logZ = logsumexp_v z_v

    KL(p_s‖p_t) = Σ_v p_s(v)[log p_s(v) − log p_t(v)]
                = Σ_v p_s(v) log p_s(v)
                  − Σ_v p_s(v) z_v
                  + logZ

中间项可以改写为

    Σ_v p_s(v)(W_v · h) = (Σ_v p_s(v) W_v) · h

所以只需要一个 d 维向量 (p_sᵀW) 与 h 做内积。logZ 仍需遍历 |V|,
但可以分块流式计算。

显存:O(d + chunk);计算:O(|V|·d),与一次矩阵乘同阶。
这就是"缓存最后一层隐状态 + 用预测头重建"的由来。

纯 Python 参考实现
------------------
本文件刻意不依赖 numpy/torch,以便在任何环境直接跑自测。
生产版本应保持相同签名,把 list 换成张量,把循环换成 chunked matmul。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

NEG_INF = float("-inf")


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TeacherSpec:
    """一个专才的静态描述。"""
    teacher_id: str
    domain: str                  # tasks.yaml 里的 id
    checkpoint: str
    tokenizer_id: str            # 必须与学生一致
    hidden_size: int
    vocab_size: int


@dataclass
class TopKOutput:
    """教师在一个 batch 上的 top-k 输出。

    形状约定(生产实现):
        indices:   [B, T, k]  int32
        logprobs:  [B, T, k]  float32
        entropy:   [B, T]     float32,可选
    """
    indices: Sequence[Sequence[Sequence[int]]]
    logprobs: Sequence[Sequence[Sequence[float]]]
    entropy: Optional[Sequence[Sequence[float]]] = None


@dataclass
class HiddenOutput:
    """教师最后层隐状态(用于全词表 KL)。"""
    hidden: Sequence[Sequence[Sequence[float]]]   # [B, T, d]
    head: Sequence[Sequence[float]]               # [V, d]
    bias: Optional[Sequence[float]] = None        # [V]


class TeacherPool(Protocol):
    """教师池接口。

    生产实现建议:
      - GPU 上只常驻一个教师;其余以 CPU state_dict 保存。
      - 按 teacher_id 对 batch 分组,减少换载次数。
      - 换载后做一次 warmup 前向,避免第一个 batch 的延迟尖峰。
    """

    def acquire(self, teacher_id: str) -> object: ...

    def release(self, handle: object) -> None: ...

    def score_topk(
        self, teacher_id: str, input_ids, attention_mask, top_k: int
    ) -> TopKOutput: ...

    def score_hidden(
        self, teacher_id: str, input_ids, attention_mask
    ) -> HiddenOutput: ...


# ---------------------------------------------------------------------------
# 前置检查
# ---------------------------------------------------------------------------

def assert_same_tokenizer(specs: Iterable[TeacherSpec]) -> None:
    """同源约束的运行时检查。

    MOPD 论文 §4.4.2 已核实:异源教师会直接训崩。这里把约束变成断言,
    避免配置错误静默地产生无效实验。
    """
    tokenizers = {s.tokenizer_id for s in specs}
    if len(tokenizers) != 1:
        raise ValueError(
            "all teachers must share the student's tokenizer; "
            f"got {sorted(tokenizers)}. Cross-tokenizer OPD is out of scope."
        )
    vocab_sizes = {s.vocab_size for s in specs}
    if len(vocab_sizes) != 1:
        raise ValueError(f"vocab size mismatch across teachers: {sorted(vocab_sizes)}")


def check_position_alignment(
    student_ids: Sequence[int], teacher_ids: Sequence[int]
) -> None:
    """因果 LM 的位置对齐检查。

    教师在第 t 个位置输出的分布预测第 t+1 个 token。学生与教师必须
    看到完全相同的前缀,否则 KL 没有意义。
    """
    if len(student_ids) != len(teacher_ids):
        raise ValueError(
            f"prefix length mismatch: student {len(student_ids)} "
            f"vs teacher {len(teacher_ids)}"
        )
    for i, (a, b) in enumerate(zip(student_ids, teacher_ids)):
        if a != b:
            raise ValueError(f"token mismatch at position {i}: {a} vs {b}")


# ---------------------------------------------------------------------------
# 路径 1:全词表 KL(精确)
# ---------------------------------------------------------------------------

def logsumexp(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("logsumexp of empty sequence")
    m = max(values)
    if m == NEG_INF:
        return NEG_INF
    return m + math.log(sum(math.exp(v - m) for v in values))


def log_softmax(logits: Sequence[float]) -> List[float]:
    lse = logsumexp(logits)
    return [x - lse for x in logits]


def full_vocab_kl_from_hidden(
    logp_s: Sequence[float],
    h_t: Sequence[float],
    W: Sequence[Sequence[float]],
    b: Optional[Sequence[float]] = None,
    chunk: int = 4096,
    skip_below: float = -700.0,
) -> float:
    """单个位置上的 KL(p_s ‖ p_t),不显式构造教师 logits。

    Args:
        logp_s: [V] 学生的 log 概率(log_softmax 的输出)。
        h_t:    [d] 教师在该位置的最后一层隐状态。
        W:      [V, d] 教师输出头(不含偏置行)。
        b:      [V] 可选偏置。
        chunk:  词表分块大小。
        skip_below: log p_s 低于此值的 token 视为概率 0,跳过累加。

    Returns:
        KL 值(自然对数,nats)。

    Raises:
        ValueError: 维度不一致。
    """
    V = len(logp_s)
    d = len(h_t)
    if V == 0:
        raise ValueError("empty vocabulary")
    if len(W) != V:
        raise ValueError(f"head rows {len(W)} != vocab {V}")
    if any(len(row) != d for row in W):
        raise ValueError("head dimension mismatch")
    if b is not None and len(b) != V:
        raise ValueError("bias length mismatch")

    term1 = 0.0           # Σ p_s log p_s
    acc = [0.0] * d       # Σ_v p_s(v) W_v
    bacc = 0.0            # Σ_v p_s(v) b_v
    mx = NEG_INF          # 流式 logsumexp
    ssum = 0.0

    for start in range(0, V, chunk):
        end = min(V, start + chunk)
        for v in range(start, end):
            lp = logp_s[v]
            if lp < skip_below:
                continue
            ps = math.exp(lp)
            term1 += ps * lp
            wv = W[v]
            for j in range(d):
                acc[j] += ps * wv[j]
            if b is not None:
                bacc += ps * b[v]
            z = 0.0
            for j in range(d):
                z += wv[j] * h_t[j]
            if b is not None:
                z += b[v]
            if z > mx:
                ssum = ssum * math.exp(mx - z) + 1.0
                mx = z
            else:
                ssum += math.exp(z - mx)

    if mx == NEG_INF:
        raise ValueError("all teacher logits are -inf")

    logZ = mx + math.log(ssum)
    term2 = 0.0
    for j in range(d):
        term2 += acc[j] * h_t[j]
    # KL = Σ p_s log p_s − (p_sᵀW)·h − p_s·b + logZ
    return term1 - term2 - bacc + logZ


def brute_force_kl(
    logp_s: Sequence[float],
    h_t: Sequence[float],
    W: Sequence[Sequence[float]],
    b: Optional[Sequence[float]] = None,
) -> float:
    """参考实现,仅用于自测。会显式构造 [V] 的教师 logits。"""
    d = len(h_t)
    z = []
    for v in range(len(W)):
        zz = sum(W[v][j] * h_t[j] for j in range(d))
        if b is not None:
            zz += b[v]
        z.append(zz)
    logZ = logsumexp(z)
    kl = 0.0
    for v in range(len(logp_s)):
        ps = math.exp(logp_s[v])
        kl += ps * (logp_s[v] - (z[v] - logZ))
    return kl


# ---------------------------------------------------------------------------
# 路径 2:top-k 交集 KL(便宜,有偏)
# ---------------------------------------------------------------------------

def topk_kl_intersection(
    logp_s_topk: Sequence[float],
    idx_s: Sequence[int],
    logp_t_topk: Sequence[float],
    idx_t: Sequence[int],
) -> Tuple[float, float, float]:
    """在 top-k 交集上计算并重新归一化的 KL。

    这是估计量,不是精确 KL:两侧在交集外的概率质量被丢弃。
    因此同时返回被覆盖的学生质量,用于报告近似误差。

    Returns:
        (kl, student_mass_in_intersection, teacher_mass_in_intersection)
        三者都在 [0, 1] 或为正的 KL;交集为空时返回 (nan, 0, 0)。
    """
    ds: Dict[int, float] = dict(zip(idx_s, logp_s_topk))
    dt: Dict[int, float] = dict(zip(idx_t, logp_t_topk))
    common = sorted(set(ds) & set(dt))
    if not common:
        return float("nan"), 0.0, 0.0

    ps = [math.exp(ds[i]) for i in common]
    pt = [math.exp(dt[i]) for i in common]
    zs = sum(ps)
    zt = sum(pt)
    if zs <= 0.0 or zt <= 0.0:
        return float("nan"), zs, zt

    kl = 0.0
    for a, b in zip(ps, pt):
        an = a / zs
        bn = b / zt
        kl += an * (math.log(an) - math.log(bn))
    return kl, zs, zt


# ---------------------------------------------------------------------------
# 自测
# ---------------------------------------------------------------------------

def _rand(seed: int) -> float:
    # 简单 LCG,避免依赖 random 的实现细节
    x = (1103515245 * seed + 12345) % (2 ** 31)
    return x / (2 ** 31)


def _self_test() -> None:
    import random
    rng = random.Random(0)

    # 1) 全词表路径 vs 暴力实现
    for trial in range(5):
        V = rng.choice([17, 97, 1000])
        d = rng.choice([4, 13, 64])
        logits_t = [rng.gauss(0, 2) for _ in range(V)]
        h = [rng.gauss(0, 1) for _ in range(d)]
        W = [[rng.gauss(0, 0.1) for _ in range(d)] for _ in range(V)]
        b = [rng.gauss(0, 0.1) for _ in range(V)]
        logp_s = log_softmax([rng.gauss(0, 2) for _ in range(V)])

        fast = full_vocab_kl_from_hidden(logp_s, h, W, b, chunk=rng.choice([7, 64, 4096]))
        slow = brute_force_kl(logp_s, h, W, b)
        assert abs(fast - slow) < 1e-9, (trial, fast, slow, V, d)

    # 2) 同一分布 KL ≈ 0:令教师头为单位矩阵、隐状态为学生 logits
    V = 31
    logits = [rng.gauss(0, 1) for _ in range(V)]
    logp = log_softmax(logits)
    W = [[1.0 if j == v else 0.0 for j in range(V)] for v in range(V)]
    kl = full_vocab_kl_from_hidden(logp, logits, W, None)
    assert abs(kl) < 1e-9, kl

    # 3) KL 非负
    for _ in range(20):
        V, d = 50, 6
        logp_s = log_softmax([rng.gauss(0, 2) for _ in range(V)])
        h = [rng.gauss(0, 1) for _ in range(d)]
        W = [[rng.gauss(0, 0.3) for _ in range(d)] for _ in range(V)]
        kl = full_vocab_kl_from_hidden(logp_s, h, W)
        assert kl >= -1e-9, kl

    # 4) top-k 交集:完全一致时 KL ≈ 0
    idx = list(range(10))
    lp = log_softmax([rng.gauss(0, 1) for _ in range(10)])
    kl, zs, zt = topk_kl_intersection(lp, idx, lp, idx)
    assert abs(kl) < 1e-9, kl
    assert abs(zs - 1.0) < 1e-9 and abs(zt - 1.0) < 1e-9

    # 5) top-k 交集:部分重叠时质量 < 1
    a = log_softmax([rng.gauss(0, 1) for _ in range(20)])
    bb = log_softmax([rng.gauss(0, 1) for _ in range(20)])
    kl, zs, zt = topk_kl_intersection(a[:5], list(range(5)), bb[5:10], list(range(5, 10)))
    assert math.isnan(kl) and zs == 0.0

    print("self-test OK: full-vocab KL matches brute force; top-k path behaves.")


if __name__ == "__main__":
    _self_test()
