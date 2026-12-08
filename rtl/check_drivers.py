#!/usr/bin/env python3
"""check_drivers.py: a signal must not be assigned in two `always_ff` blocks of one module.

WHY THIS EXISTS. SystemVerilog allows two always_ff blocks to write the same variable, and the language says the last
assignment in simulation order wins. Synthesis does not agree: Vivado gives every bit of that variable two drivers and
either replicates the register or refuses with `DRC MDRV-1`. Build 97 met that exactly: a rotation written as a second
`always_ff` passed the whole gate, because a bench compares answers and cannot see a second driver, and then died in
implementation on 768 nets after eleven minutes.

NO LINT CAN CATCH IT. `pyslang` reports nothing, because the code is legal. A text check can, and it is enough: two
`always_ff` blocks in one file that assign the same name is either a bug or a generate loop worth reading by hand.

WHAT IT REPORTS. One line per name assigned from more than one `always_ff` block in the same file, with the line numbers.
"""
import re
import sys
import pathlib

# AN ASSIGNMENT IS `name <=` ANYWHERE ON A LINE, NOT ONLY AT THE START OF IT. `if (pv) for (...) val[i] <= val[...]` is one
# line, and it was exactly the assignment build 97 wrote twice, so a check that reads only the start of a line reads nothing.
# `<=` is also a comparison in this language, so a `<=` in an `if` or a `for` condition can be reported as an assignment;
# the report names the line and a human resolves it in one look.
ASSIGN = re.compile(r"\b([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*<=(?!=)")
KEYWORDS = {"if", "for", "while", "case", "repeat", "assert", "wait", "return"}


def blocks(text):
    """Yield (first line number, body) for every always_ff block, by begin/end depth."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if re.search(r"\balways_ff\b", lines[i]):
            start = i + 1
            depth = 0
            opened = False
            body = []
            j = i
            while j < len(lines):
                line = lines[j]
                body.append(line)
                code = re.sub(r"//.*", "", line)
                code = re.sub(r'"[^"]*"', "", code)
                for tok in re.findall(r"\b(begin|end)\b", code):
                    if tok == "begin":
                        depth += 1
                        opened = True
                    else:
                        depth -= 1
                if opened and depth <= 0:
                    break
                j += 1
            yield start, "\n".join(body)
            i = j + 1
        else:
            i += 1


def names(body):
    got = set()
    for line in body.splitlines():
        line = re.sub(r"//.*", "", line)
        line = re.sub(r'"[^"]*"', "", line)
        for m in ASSIGN.finditer(line):
            if m.group(1) not in KEYWORDS:
                got.add(m.group(1))
    return got


def main(paths):
    bad = 0
    for path in paths:
        seen = {}
        for start, body in blocks(pathlib.Path(path).read_text()):
            for name in names(body):
                seen.setdefault(name, []).append(start)
        for name, at in sorted(seen.items()):
            if len(at) > 1:
                bad += 1
                print("%s: %s is assigned in %d always_ff blocks at lines %s"
                      % (path, name, len(at), ", ".join(str(a) for a in at)))
    print("DRIVERS %d" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    args = [pathlib.Path(p) for p in sys.argv[1:]]
    if not args:
        here = pathlib.Path(__file__).resolve().parent
        args = [p for d in ("number", "datapath", "encoder", "engine", "memory", "stream", "registers", "top")
                for p in sorted((here / d).glob("*.sv"))]
    sys.exit(main(args))
