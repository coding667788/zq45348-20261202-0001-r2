#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ranked_pairs 的单元测试。

覆盖：
1. 多数偏好循环（含长阻断链）；
2. 部分排名（漏排）改变边序、缺少可比较票保持无边；
3. 同级不投票、并列只按输入规定的规则消解（胜差 -> 支持人数 -> 编号）。
"""

import unittest

from ranked_pairs import compute, recount_table


def spec(candidates, ballots):
    return {"candidates": candidates, "ballots": ballots}


class MajorityCycleTest(unittest.TestCase):
    """1>2>3、2>3>1、3>1>2 三票构成多数循环。"""

    def setUp(self):
        self.res = compute(spec(
            [1, 2, 3],
            [[[1], [2], [3]],
             [[2], [3], [1]],
             [[3], [1], [2]]],
        ))

    def test_all_edges_equal_strength(self):
        # 三条边均为 2:1，胜差与支持人数相同，按编号排序
        self.assertEqual(
            [(e.winner, e.loser) for e in self.res.edges],
            [(1, 2), (2, 3), (3, 1)],
        )

    def test_third_edge_blocked_with_chain(self):
        self.assertEqual(self.res.locked, [(1, 2), (2, 3)])
        self.assertEqual(len(self.res.blocked), 1)
        edge, chain = self.res.blocked[0]
        self.assertEqual((edge.winner, edge.loser), (3, 1))
        self.assertEqual(chain, [1, 2, 3])  # 已锁边构成的阻断链

    def test_order(self):
        self.assertEqual(self.res.order, [1, 2, 3])


class LongCycleChainTest(unittest.TestCase):
    """四方案循环，阻断链由三条已锁边构成。"""

    def setUp(self):
        self.res = compute(spec(
            [1, 2, 3, 4],
            [[[1], [2], [3], [4]],
             [[2], [3], [4], [1]],
             [[3], [4], [1], [2]],
             [[4], [1], [2], [3]]],
        ))

    def test_blocking_chain(self):
        self.assertEqual(self.res.locked, [(1, 2), (2, 3), (3, 4)])
        edge, chain = self.res.blocked[0]
        self.assertEqual((edge.winner, edge.loser), (4, 1))
        self.assertEqual(chain, [1, 2, 3, 4])

    def test_diagonal_pairs_tied(self):
        # (1,3) 与 (2,4) 各为 2:2 战平，无边
        self.assertEqual(sorted(self.res.tied_pairs), [(1, 3), (2, 4)])

    def test_order(self):
        self.assertEqual(self.res.order, [1, 2, 3, 4])


class PartialRankingTest(unittest.TestCase):
    """漏排改变各边强度与顺序；互不出现的方案对保持无边。"""

    def setUp(self):
        self.res = compute(spec(
            [1, 2, 3, 4, 5],
            [[[1], [2], [3]],        # 票1
             [[1], [2]],             # 票2：3、4、5 未列出
             [[2], [3]],             # 票3：1、4、5 未列出
             [[4], [3], [2], [1]],   # 票4：5 未列出
             [[5], [1]]],            # 票5：2、3、4 未列出
        ))

    def test_edge_strengths_from_partial_rankings(self):
        # (1,2): 票1、票2 支持 1>2，票4 支持 2>1 -> 2:1
        # (2,3): 票1、票3 支持 2>3，票4 支持 3>2 -> 2:1
        # 其余有效边均为 1:0，按编号排序
        self.assertEqual(
            [(e.winner, e.loser, e.sup, e.opp) for e in self.res.edges],
            [(1, 2, 2, 1), (2, 3, 2, 1),
             (4, 1, 1, 0), (4, 2, 1, 0), (4, 3, 1, 0), (5, 1, 1, 0)],
        )

    def test_incomparable_pairs(self):
        # 5 只与 1 同票出现；2/3/4 与 5 从不同票
        self.assertEqual(self.res.incomparable_pairs, [(2, 5), (3, 5), (4, 5)])

    def test_tied_pair(self):
        # (1,3): 票1 支持 1>3，票4 支持 3>1 -> 1:1 战平无边
        self.assertEqual(self.res.tied_pairs, [(1, 3)])

    def test_no_cycle_all_locked(self):
        self.assertEqual(self.res.blocked, [])
        self.assertEqual(len(self.res.locked), 6)

    def test_order(self):
        self.assertEqual(self.res.order, [4, 5, 1, 2, 3])


class TieResolutionTest(unittest.TestCase):
    """同级不投票；胜差相同先比支持人数，再比编号。"""

    def setUp(self):
        self.res = compute(spec(
            [1, 2, 3, 4],
            [[[1], [2]],          # 票1
             [[1], [2]],          # 票2
             [[1], [2]],          # 票3
             [[2], [1]],          # 票4
             [[3], [4]],          # 票5
             [[3], [4]],          # 票6
             [[1, 3], [2, 4]]],   # 票7：1 与 3 同级、2 与 4 同级
        ))

    def test_same_tier_casts_no_vote(self):
        s13 = self.res.stats[(1, 3)]
        self.assertEqual((s13.ab, s13.ba, s13.comparable), (0, 0, 1))
        s24 = self.res.stats[(2, 4)]
        self.assertEqual((s24.ab, s24.ba, s24.comparable), (0, 0, 1))
        self.assertEqual(sorted(self.res.tied_pairs), [(1, 3), (2, 4)])

    def test_margin_then_support_ordering(self):
        # (1,2) 为 4:1（差 3 支持 4），(3,4) 为 3:0（差 3 支持 3）
        # 胜差相同，支持人数多者 (1,2) 先锁
        self.assertEqual(
            [(e.winner, e.loser) for e in self.res.edges[:2]],
            [(1, 2), (3, 4)],
        )

    def test_id_ordering_for_full_ties(self):
        # (1,4) 与 (3,2) 均为 1:0，按（胜者、负者）编号排序
        self.assertEqual(
            [(e.winner, e.loser) for e in self.res.edges[2:]],
            [(1, 4), (3, 2)],
        )

    def test_order_smallest_id_first(self):
        # 锁边后 1 与 3 同时可取，取编号最小者 1
        self.assertEqual(self.res.order, [1, 3, 2, 4])


class RecountTest(unittest.TestCase):
    """重新计票结果与主表一致。"""

    def test_recount_matches(self):
        s = spec(
            [1, 2, 3, 4, 5],
            [[[1], [2], [3]],
             [[1], [2]],
             [[2], [3]],
             [[4], [3], [2], [1]],
             [[5], [1]]],
        )
        res = compute(s)
        table = recount_table(s)
        for (a, b), votes in table.items():
            ab = sum(1 for v in votes if v == f"{a}>{b}")
            ba = sum(1 for v in votes if v == f"{b}>{a}")
            comparable = sum(1 for v in votes if v != "未参与")
            st = res.stats[(a, b)]
            self.assertEqual((ab, ba, comparable),
                             (st.ab, st.ba, st.comparable), msg=f"对 ({a},{b})")


class ValidationTest(unittest.TestCase):
    def test_too_many_candidates(self):
        with self.assertRaises(ValueError):
            compute(spec(list(range(1, 9)), [[[1]]]))

    def test_too_many_ballots(self):
        with self.assertRaises(ValueError):
            compute(spec([1, 2], [[[1], [2]]] * 10))

    def test_unknown_candidate_in_ballot(self):
        with self.assertRaises(ValueError):
            compute(spec([1, 2], [[[1], [3]]]))

    def test_duplicate_in_ballot(self):
        with self.assertRaises(ValueError):
            compute(spec([1, 2], [[[1], [1, 2]]]))


if __name__ == "__main__":
    unittest.main()
