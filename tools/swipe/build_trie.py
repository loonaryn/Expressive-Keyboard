#!/usr/bin/env python3
"""Builds the compact binary word trie used by the Russian neural swipe decoder.

Adapted vocabulary sources:
  - voc.txt from proshian/neural-swipe-keyboard-android (MIT), ~500k Russian word forms
  - app/src/main/assets/dict/ru.txt from Expressive Keyboard, ~50k frequent words
    (adds common words and frequency-ordered forms to the neural vocabulary)

Output format (little-endian):
  magic  "NSTR" (4 bytes)
  version u32 = 1
  node_count u32
  edge_count u32
  offsets:  u32[node_count + 1]   edge range for each node
  tokens:   u8[edge_count]        token id of each edge (0..32, see word_ru.json)
  children: u32[edge_count]       child node index for each edge
  terminal: u8[node_count]        1 if a dictionary word ends at this node

The beam-search logits processor walks this trie with generated token ids and
masks every token that cannot continue a dictionary word (plus <eos> at
terminal nodes). Keeping the trie in CSR arrays takes ~15 MB instead of the
~170 MB Java object graph of the original prebuilt trie.
"""
import argparse
import json
import struct
import time
from array import array
from pathlib import Path

MAGIC = b"NSTR"
VERSION = 1


def load_char_to_id(word_tokenizer_path: Path) -> dict[int, int]:
    data = json.loads(word_tokenizer_path.read_text(encoding="utf-8"))
    char_to_id = {}
    for k, v in data["idToToken"].items():
        token_id = int(k)
        if len(v) == 1 and token_id < 33:
            char_to_id[ord(v)] = token_id
    return char_to_id


def normalize_word(raw: str, char_to_id: dict[int, int]) -> bytes | None:
    word = raw.strip().lower().replace("ё", "е")
    if not word:
        return None
    out = bytearray()
    for ch in word:
        token_id = char_to_id.get(ord(ch))
        if token_id is None:
            return None
        out.append(token_id)
    if len(out) < 1:
        return None
    return bytes(out)


def main() -> None:
    here = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", required=True, help="nst voc.txt (500k Russian words)")
    ap.add_argument("--extra", default=str(here / "app/src/main/assets/dict/ru.txt"))
    ap.add_argument("--tokenizer", default=str(here / "app/src/main/assets/swipe_nst/word_ru.json"))
    ap.add_argument("--out", default=str(here / "app/src/main/assets/swipe_nst/trie_ru.bin"))
    args = ap.parse_args()

    t0 = time.time()
    char_to_id = load_char_to_id(Path(args.tokenizer))
    words: set[bytes] = set()
    for path in (args.voc, args.extra):
        p = Path(path)
        if not p.exists():
            print(f"skip missing source: {p}")
            continue
        count = 0
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                w = normalize_word(line, char_to_id)
                if w is not None:
                    words.add(w)
                    count += 1
        print(f"{p}: {count} lines")
    ordered = sorted(words)
    print(f"unique words: {len(ordered)} ({time.time() - t0:.1f}s)")

    # Build trie in preorder without per-node Python objects:
    # every non-root node is an edge (parent -> node, token = token of node).
    parent = array("i", [-1])
    token = bytearray([0])
    terminal = bytearray([0])
    stack: list[tuple[bytes, int]] = [(b"", 0)]
    prev = b""
    for w in ordered:
        # longest common prefix with previous word
        limit = min(len(prev), len(w))
        lcp = 0
        while lcp < limit and prev[lcp] == w[lcp]:
            lcp += 1
        del stack[lcp + 1:]
        node = stack[-1][1]
        for i in range(lcp, len(w)):
            node = len(parent)
            parent.append(stack[-1][1])
            token.append(w[i])
            terminal.append(0)
            stack.append((w[: i + 1], node))
        terminal[node] = 1
        prev = w

    node_count = len(parent)
    edge_count = node_count - 1
    print(f"trie nodes: {node_count}, edges: {edge_count} ({time.time() - t0:.1f}s)")

    # CSR: count children per node, prefix sums, scatter edges.
    offsets = array("I", [0]) * (node_count + 1)
    counts = array("I", [0]) * node_count
    for node in range(1, node_count):
        counts[parent[node]] += 1
    total = 0
    for i in range(node_count):
        offsets[i] = total
        total += counts[i]
    offsets[node_count] = total

    cursor = array("I", offsets[:-1])
    edge_tokens = bytearray(edge_count)
    edge_children = array("I", [0]) * edge_count
    for node in range(1, node_count):
        p = parent[node]
        pos = cursor[p]
        edge_tokens[pos] = token[node]
        edge_children[pos] = node
        cursor[p] = pos + 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<III", VERSION, node_count, edge_count))
        offsets.tofile(f)
        f.write(edge_tokens)
        edge_children.tofile(f)
        f.write(terminal)
    size = out.stat().st_size
    print(f"wrote {out} ({size} bytes = {size / 1024 / 1024:.2f} MiB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
