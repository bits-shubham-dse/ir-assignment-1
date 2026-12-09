"""Binary Search Tree and B-Tree dictionary implementations for term lookup."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# ---------- Binary Search Tree ----------


class BSTNode:
    __slots__ = ("key", "left", "right")

    def __init__(self, key: str):
        self.key = key
        self.left: Optional["BSTNode"] = None
        self.right: Optional["BSTNode"] = None


class BinarySearchTree:
    def __init__(self):
        self.root: Optional[BSTNode] = None
        self.size = 0

    def insert(self, key: str) -> None:
        if self.root is None:
            self.root = BSTNode(key)
            self.size = 1
            return
        cur = self.root
        while True:
            if key == cur.key:
                return
            if key < cur.key:
                if cur.left is None:
                    cur.left = BSTNode(key)
                    self.size += 1
                    return
                cur = cur.left
            else:
                if cur.right is None:
                    cur.right = BSTNode(key)
                    self.size += 1
                    return
                cur = cur.right

    def search(self, key: str) -> bool:
        cur = self.root
        while cur is not None:
            if key == cur.key:
                return True
            cur = cur.left if key < cur.key else cur.right
        return False

    def build(self, keys: Iterable[str]) -> None:
        self.root = None
        self.size = 0
        # Insert in given order (unsorted insertion shows BST behavior)
        for k in keys:
            self.insert(k)


# ---------- B-Tree ----------


class BTreeNode:
    def __init__(self, t: int, leaf: bool = True):
        self.t = t
        self.leaf = leaf
        self.keys: List[str] = []
        self.children: List["BTreeNode"] = []

    def is_full(self) -> bool:
        return len(self.keys) == 2 * self.t - 1


class BTree:
    """Simple B-Tree for string keys (order t)."""

    def __init__(self, t: int = 3):
        if t < 2:
            raise ValueError("B-Tree minimum degree t must be >= 2")
        self.t = t
        self.root = BTreeNode(t, leaf=True)
        self.size = 0

    def search(self, key: str) -> bool:
        return self._search(self.root, key)

    def _search(self, node: BTreeNode, key: str) -> bool:
        i = 0
        while i < len(node.keys) and key > node.keys[i]:
            i += 1
        if i < len(node.keys) and key == node.keys[i]:
            return True
        if node.leaf:
            return False
        return self._search(node.children[i], key)

    def insert(self, key: str) -> None:
        if self.search(key):
            return
        root = self.root
        if root.is_full():
            new_root = BTreeNode(self.t, leaf=False)
            new_root.children.append(root)
            self._split_child(new_root, 0)
            self.root = new_root
            self._insert_non_full(new_root, key)
        else:
            self._insert_non_full(root, key)
        self.size += 1

    def _insert_non_full(self, node: BTreeNode, key: str) -> None:
        i = len(node.keys) - 1
        if node.leaf:
            node.keys.append("")
            while i >= 0 and key < node.keys[i]:
                node.keys[i + 1] = node.keys[i]
                i -= 1
            node.keys[i + 1] = key
            return
        while i >= 0 and key < node.keys[i]:
            i -= 1
        i += 1
        if node.children[i].is_full():
            self._split_child(node, i)
            if key > node.keys[i]:
                i += 1
        self._insert_non_full(node.children[i], key)

    def _split_child(self, parent: BTreeNode, i: int) -> None:
        t = self.t
        y = parent.children[i]
        z = BTreeNode(t, leaf=y.leaf)
        mid = y.keys[t - 1]
        z.keys = y.keys[t:]
        y.keys = y.keys[: t - 1]
        if not y.leaf:
            z.children = y.children[t:]
            y.children = y.children[:t]
        parent.children.insert(i + 1, z)
        parent.keys.insert(i, mid)

    def build(self, keys: Iterable[str]) -> None:
        self.root = BTreeNode(self.t, leaf=True)
        self.size = 0
        for k in keys:
            self.insert(k)


def compare_tree_performance(
    vocabulary: Sequence[str],
    queries: Sequence[str],
    btree_t: int = 3,
    repeats: int = 5,
) -> Dict[str, object]:
    """Build BST and B-Tree dictionaries and time search over multiple queries."""
    vocab = sorted(set(vocabulary))
    # BST: insert in sorted order (worst-ish chain) and also shuffled for fairness note
    bst = BinarySearchTree()
    # Insert mid-first to keep BST reasonably balanced without extra balancing logic
    bst.build(_balanced_insert_order(vocab))
    btree = BTree(t=btree_t)
    btree.build(vocab)

    rows = []
    bst_total = 0.0
    btree_total = 0.0

    for q in queries:
        # warm + timed repeats
        bst_times = []
        btree_times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            bst_found = bst.search(q)
            bst_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            btree_found = btree.search(q)
            btree_times.append(time.perf_counter() - t0)

        bst_ms = (sum(bst_times) / repeats) * 1000
        btree_ms = (sum(btree_times) / repeats) * 1000
        bst_total += bst_ms
        btree_total += btree_ms
        rows.append(
            {
                "query_term": q,
                "found": bst_found and btree_found,
                "bst_search_ms": round(bst_ms, 6),
                "btree_search_ms": round(btree_ms, 6),
                "faster": "BST" if bst_ms < btree_ms else ("B-Tree" if btree_ms < bst_ms else "tie"),
            }
        )

    n = max(1, len(queries))
    avg_bst = bst_total / n
    avg_btree = btree_total / n
    faster = "BST" if avg_bst < avg_btree else ("B-Tree" if avg_btree < avg_bst else "tie")
    inference = (
        f"Over {len(queries)} queries on a vocabulary of {len(vocab)} terms, "
        f"{faster} had lower average search time "
        f"(BST={avg_bst:.6f} ms, B-Tree={avg_btree:.6f} ms). "
        "B-Trees keep short height via high fan-out and are preferred for disk-resident "
        "dictionaries; in-memory microbenchmarks can favor BST when trees are balanced "
        "and keys are small strings."
    )
    return {
        "vocab_size": len(vocab),
        "bst_size": bst.size,
        "btree_size": btree.size,
        "btree_t": btree_t,
        "rows": rows,
        "avg_bst_ms": round(avg_bst, 6),
        "avg_btree_ms": round(avg_btree, 6),
        "faster": faster,
        "inference": inference,
    }


def _balanced_insert_order(sorted_keys: Sequence[str]) -> List[str]:
    """Insert midpoints recursively so BST stays reasonably balanced."""
    if not sorted_keys:
        return []
    order: List[str] = []

    def rec(lo: int, hi: int) -> None:
        if lo > hi:
            return
        mid = (lo + hi) // 2
        order.append(sorted_keys[mid])
        rec(lo, mid - 1)
        rec(mid + 1, hi)

    rec(0, len(sorted_keys) - 1)
    return order
