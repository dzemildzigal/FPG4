#!/usr/bin/env python3
"""check_drivers.py -- a signal may be assigned in exactly one always block and by no assign when it is procedural.

WHY THIS EXISTS. Twice now a signal had two drivers: `acc_we` in `forward_seq` and then `acc_addr` in the same file.
Simulation resolves a double driver one way and synthesis the other, so the gate passed and the silicon read zeros. The
compiler says nothing. This script says something.

It reports a signal that two different always blocks assign, and a signal that both a continuous assign and an always
block assign.
"""
import re
import sys
from pathlib import Path

KEYWORDS = {"if", "else", "for", "while", "case", "begin", "end", "do", "return"}


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def blocks(text):
    """Yield (index, body) for every always block, the body matched to its closing `end`."""
    for m in re.finditer(r"\balways(?:_ff|_comb|_latch)?\b", text):
        # A block may be one statement without `begin`, and jumping to the next `begin` would then swallow the block
        # after it. Whichever comes first wins.
        i = text.find("begin", m.end())
        semi = text.find(";", m.end())
        if i < 0 or (0 <= semi < i):
            yield text[m.start():semi + 1]
            continue
        depth, j = 0, i
        while j < len(text):
            token = re.match(r"\b(begin|end)\b", text[j:])
            if token:
                depth += 1 if token.group(1) == "begin" else -1
                j += len(token.group(0))
                if depth == 0:
                    break
                continue
            j += 1
        yield text[m.start():j]


def lhs_names(body):
    names = set()
    for m in re.finditer(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*<=", body):
        if m.group(1) not in KEYWORDS:
            names.add(m.group(1))
    return names


def main(paths):
    bad = 0
    for path in paths:
        text = strip_comments(path.read_text())
        seen, dup = {}, {}
        for idx, body in enumerate(blocks(text)):
            for name in lhs_names(body):
                if name in seen and seen[name] != idx:
                    dup.setdefault(name, set()).update({seen[name], idx})
                else:
                    seen.setdefault(name, idx)
        assigned = set(re.findall(r"\bassign\s+([A-Za-z_]\w*)", text))
        both = sorted(assigned & set(seen))
        if dup or both:
            bad += 1
            print("%s" % path)
            for name in sorted(dup):
                print("   TWO ALWAYS BLOCKS ASSIGN: %s" % name)
            for name in both:
                print("   ASSIGN AND AN ALWAYS BLOCK ASSIGN: %s" % name)
    print("DRIVER_CHECK %s, %d files with a conflict" % ("PASS" if bad == 0 else "FAIL", bad))
    return 1 if bad else 0


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]] or sorted(Path(".").glob("*.sv"))
    sys.exit(main([a for a in args if a.suffix == ".sv"]))
