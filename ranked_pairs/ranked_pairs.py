#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""应急处置优先级排序：ranked pairs（Tideman）计票。

规则约定：
- 每张票为分层排名：同层方案为同级（同级不投票）；未列出的方案
  不参与该票上的任何相关比较。
- 成对比较：胜负按支持人数差；胜差相同先取支持人数多者；再相同
  按两方案编号（胜者编号、负者编号）升序确定先后。
- 按上述顺序逐条锁边；若锁入某条会形成环，跳过该边并记录已锁边
  构成的具体阻断链。
- 最终顺序由锁边图拓扑取出；多个节点可同时取出时选编号最小者。
- 缺少可比较票（没有任何一张票同时给两方案排名）的方案对保持无边，
  单独列出；有可比较票但战平（支持差为 0）的方案对也无边，分开报告。

输入 JSON：
{
  "candidates": [1, 2, 3],
  "ballots": [
    [[1], [2, 3]],   // 第 1 层：1；第 2 层：2 与 3 同级；其余未列出
    ...
  ]
}

用法：
    python ranked_pairs.py spec.json            出报告
    python ranked_pairs.py spec.json --recount  重新计票并逐票核对整张表
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass

MAX_CANDIDATES = 7
MAX_BALLOTS = 9


@dataclass(frozen=True)
class Edge:
    winner: int
    loser: int
    sup: int   # 胜者支持人数
    opp: int   # 负者支持人数

    @property
    def margin(self) -> int:
        return self.sup - self.opp


@dataclass
class PairStat:
    a: int
    b: int
    ab: int         # a 排在 b 前的票数
    ba: int         # b 排在 a 前的票数
    comparable: int  # 两方案同被排名的票数


@dataclass
class Result:
    candidates: list
    stats: dict                 # (a, b) -> PairStat，a < b
    edges: list                 # 按锁定顺序排好的 Edge
    locked: list                # 已锁边 [(w, l), ...]
    blocked: list               # [(Edge, 阻断链节点列表), ...]
    incomparable_pairs: list    # 缺少可比较票而保持无边的方案对
    tied_pairs: list            # 有可比较票但战平无边的方案对
    order: list                 # 最终规范化处置顺序


def validate(spec: dict) -> None:
    candidates = spec.get("candidates")
    ballots = spec.get("ballots")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidates 必须是非空编号列表")
    if len(candidates) > MAX_CANDIDATES:
        raise ValueError(f"方案数超过上限 {MAX_CANDIDATES}")
    if len(set(candidates)) != len(candidates):
        raise ValueError("方案编号重复")
    if not all(isinstance(c, int) for c in candidates):
        raise ValueError("方案编号必须为整数")
    if not isinstance(ballots, list):
        raise ValueError("ballots 必须是列表")
    if len(ballots) > MAX_BALLOTS:
        raise ValueError(f"票数超过上限 {MAX_BALLOTS}")
    cset = set(candidates)
    for i, ballot in enumerate(ballots):
        if not isinstance(ballot, list) or not ballot:
            raise ValueError(f"第 {i + 1} 张票必须是非空分层列表")
        seen = set()
        for tier in ballot:
            if not isinstance(tier, list) or not tier:
                raise ValueError(f"第 {i + 1} 张票存在空层级")
            for x in tier:
                if x not in cset:
                    raise ValueError(f"第 {i + 1} 张票出现未知方案 {x}")
                if x in seen:
                    raise ValueError(f"第 {i + 1} 张票中方案 {x} 重复出现")
                seen.add(x)


def ballot_ranks(ballot: list) -> dict:
    """方案 -> 层级号；未列出者不在字典中。"""
    rank = {}
    for level, tier in enumerate(ballot):
        for x in tier:
            rank[x] = level
    return rank


def compute(spec: dict) -> Result:
    validate(spec)
    candidates = sorted(spec["candidates"])
    ranks = [ballot_ranks(b) for b in spec["ballots"]]

    # 成对统计
    stats = {}
    for i, a in enumerate(candidates):
        for b in candidates[i + 1:]:
            ab = ba = comparable = 0
            for r in ranks:
                ra, rb = r.get(a), r.get(b)
                if ra is None or rb is None:
                    continue  # 未列出的方案不参加该票比较
                comparable += 1
                if ra < rb:
                    ab += 1
                elif rb < ra:
                    ba += 1
                # 同级不投票
            stats[(a, b)] = PairStat(a, b, ab, ba, comparable)

    # 生成有向边；胜差 -> 支持人数 -> 两方案编号 排序
    edges = []
    incomparable_pairs = []
    tied_pairs = []
    for (a, b), s in stats.items():
        if s.comparable == 0:
            incomparable_pairs.append((a, b))
        elif s.ab == s.ba:
            tied_pairs.append((a, b))
        elif s.ab > s.ba:
            edges.append(Edge(a, b, s.ab, s.ba))
        else:
            edges.append(Edge(b, a, s.ba, s.ab))
    edges.sort(key=lambda e: (-e.margin, -e.sup, e.winner, e.loser))

    # 逐条锁边，成环则记录阻断链
    locked = []
    blocked = []
    adj = defaultdict(set)
    for e in edges:
        chain = find_path(adj, e.loser, e.winner)
        if chain is not None:
            blocked.append((e, chain))
        else:
            locked.append((e.winner, e.loser))
            adj[e.winner].add(e.loser)

    # 拓扑取出，并列可取时选编号最小者
    order = []
    indeg = {c: 0 for c in candidates}
    for w, l in locked:
        indeg[l] += 1
    remaining = set(candidates)
    while remaining:
        available = [c for c in remaining if indeg[c] == 0]
        x = min(available)  # 锁边图无环，available 必非空
        order.append(x)
        remaining.discard(x)
        for w, l in locked:
            if w == x:
                indeg[l] -= 1

    return Result(candidates, stats, edges, locked, blocked,
                  incomparable_pairs, tied_pairs, order)


def find_path(adj: dict, src: int, dst: int):
    """在已锁边中寻找 src -> ... -> dst 的路径，返回节点列表或 None。"""
    stack = [(src, [src])]
    visited = {src}
    while stack:
        node, path = stack.pop()
        if node == dst:
            return path
        for nxt in adj[node]:
            if nxt not in visited:
                visited.add(nxt)
                stack.append((nxt, path + [nxt]))
    return None


def recount_table(spec: dict) -> dict:
    """独立重新计票：逐票展开每个方案对的投向，供核对整张表。

    返回 {(a, b): [每票结果...]}，每票结果为 'a>b' / 'b>a' / '同级' / '未参与'。
    """
    validate(spec)
    candidates = sorted(spec["candidates"])
    table = {}
    for i, a in enumerate(candidates):
        for b in candidates[i + 1:]:
            table[(a, b)] = []
    for ballot in spec["ballots"]:
        rank = ballot_ranks(ballot)
        for (a, b) in table:
            ra, rb = rank.get(a), rank.get(b)
            if ra is None or rb is None:
                table[(a, b)].append("未参与")
            elif ra < rb:
                table[(a, b)].append(f"{a}>{b}")
            elif rb < ra:
                table[(a, b)].append(f"{b}>{a}")
            else:
                table[(a, b)].append("同级")
    return table


def format_report(res: Result) -> str:
    lines = []
    lines.append("== 成对比较表 ==")
    for (a, b) in sorted(res.stats):
        s = res.stats[(a, b)]
        if s.comparable == 0:
            verdict = "无边（缺少可比较票）"
        elif s.ab == s.ba:
            verdict = "无边（战平）"
        elif s.ab > s.ba:
            verdict = f"{a} 胜（差 {s.ab - s.ba}，支持 {s.ab}）"
        else:
            verdict = f"{b} 胜（差 {s.ba - s.ab}，支持 {s.ba}）"
        lines.append(f"  {a} vs {b}: {s.ab}:{s.ba}"
                     f"（可比较票 {s.comparable}）-> {verdict}")

    lines.append("== 锁边过程 ==")
    locked_set = set(res.locked)
    for e in res.edges:
        if (e.winner, e.loser) in locked_set:
            lines.append(f"  锁定 {e.winner} -> {e.loser}"
                         f"（差 {e.margin}，支持 {e.sup}）")
        else:
            chain = next(c for be, c in res.blocked
                         if (be.winner, be.loser) == (e.winner, e.loser))
            chain_str = " -> ".join(map(str, chain))
            lines.append(f"  跳过 {e.winner} -> {e.loser}"
                         f"（差 {e.margin}，支持 {e.sup}）："
                         f"锁入将成环，阻断链 {chain_str}")

    lines.append("== 缺少可比较票而保持无边的方案对 ==")
    if res.incomparable_pairs:
        for a, b in res.incomparable_pairs:
            lines.append(f"  ({a}, {b})")
    else:
        lines.append("  无")

    lines.append("== 战平无边的方案对 ==")
    if res.tied_pairs:
        for a, b in res.tied_pairs:
            lines.append(f"  ({a}, {b})")
    else:
        lines.append("  无")

    lines.append("== 最终处置顺序 ==")
    lines.append("  " + " > ".join(map(str, res.order)))
    return "\n".join(lines)


def format_recount(spec: dict, res: Result) -> str:
    table = recount_table(spec)
    lines = ["== 重新计票核对（逐票明细）=="]
    ok = True
    for (a, b) in sorted(table):
        votes = table[(a, b)]
        ab = sum(1 for v in votes if v == f"{a}>{b}")
        ba = sum(1 for v in votes if v == f"{b}>{a}")
        comparable = sum(1 for v in votes if v != "未参与")
        s = res.stats[(a, b)]
        match = (ab, ba, comparable) == (s.ab, s.ba, s.comparable)
        ok = ok and match
        detail = ", ".join(f"票{i + 1}:{v}" for i, v in enumerate(votes))
        lines.append(f"  {a} vs {b}: 合计 {ab}:{ba}"
                     f"（可比较票 {comparable}）"
                     f"{' [与主表一致]' if match else ' [不一致!]'}"
                     f"  明细: {detail}")
    lines.append("核对结果：" + ("整张表一致" if ok else "存在不一致，请检查"))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ranked pairs 应急处置优先级排序")
    parser.add_argument("spec", help="输入 JSON 文件路径")
    parser.add_argument("--recount", action="store_true",
                        help="重新计票并逐票核对整张表")
    args = parser.parse_args(argv)

    with open(args.spec, encoding="utf-8") as f:
        spec = json.load(f)
    try:
        res = compute(spec)
    except ValueError as exc:
        print(f"输入错误: {exc}", file=sys.stderr)
        return 2
    print(format_report(res))
    if args.recount:
        print()
        print(format_recount(spec, res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
