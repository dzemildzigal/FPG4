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


def undriven_outputs(path):
    """AN OUTPUT PORT WITH NO DRIVER ANYWHERE IS A BLOCK THAT ANSWERS NOTHING. A full file rewrite of `forward_seq.sv`
    dropped its `assign acc_we` line: the port stayed in the list, the bench compiled, the double driver check passed, and
    the design ran with the enable tied low, so the accumulator store was never written and `done` never rose. Silence is
    the one symptom a driver check must not allow.

    A driver is one of three things, and a port needs at least one of them:
      an assign that names it, an assignment inside an always block, or a connection to a sub block.
    The name is taken from the END of each port declaration, because the type in front of it can be a package type, a
    packed vector or nothing at all.
    """
    text = strip_comments(Path(path).read_text())
    m = re.search(r"\bmodule\s+(\w+)(.*?)\bendmodule", text, re.S)
    if not m:
        return []
    body = m.group(2)
    head = body[:body.index(");")] if ");" in body else ""
    rest = body[len(head):]
    outs = []
    for seg in re.split(r",(?![^\[]*\])", head):
        if "output" not in seg:
            continue
        seg = seg.split("output", 1)[1]
        seg = seg.split(")")[0] if "(" in seg else seg
        seg = re.sub(r"\[[^\]]*\]", "", seg)          # a port's array size is not its name
        names = re.findall(r"[A-Za-z_]\w*", seg)
        if not names:
            continue
        outs.append(names[-1])
    bad = []
    for name in outs:
        n = re.escape(name)
        driven = (
            re.search(r"\bassign\b[^;]*\b%s\b(?!\s*=)" % n, rest) is not None
            or re.search(r"\b%s\b\s*(?:\[[^\]]*\])?\s*(?:<=|=(?!=))" % n, rest) is not None
            or re.search(r"\.\w+\s*\(\s*%s\s*(?:\[[^\]]*\])?\s*\)" % n, rest) is not None
        )
        if not driven:
            bad.append(name)
    return bad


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
    for path in paths:
        for name in undriven_outputs(path):
            print("%s: output '%s' has NO DRIVER anywhere" % (path, name))
            bad += 1
    print("DRIVER_CHECK %s, %d files with a conflict or an undriven output" % ("PASS" if bad == 0 else "FAIL", bad))
    return 1 if bad else 0


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]] or sorted(p for d in ("package","number","datapath","encoder","engine","memory","stream",
                             "registers","top") for p in Path(d).glob("*.sv"))
    sys.exit(main([a for a in args if a.suffix == ".sv"]))
