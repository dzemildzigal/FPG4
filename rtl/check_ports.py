#!/usr/bin/env python3
"""check_ports.py -- every instance must connect every port of its module.

WHY THIS EXISTS. An unconnected output port is legal Verilog and it reads as zero. On 2026-12-01 the engine instance in
`fwd_top` was missing nine ports, one of them `.d_p_exp`, and the silicon read zeros where counters should have moved.
Neither the compiler nor the elaborator said a word. This script says it.

It reads the module headers for the port names and the instantiations for the connections, and it reports both directions:
a port that no connection reaches, and a connection that no port declares.
"""
import re
import sys
from pathlib import Path


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def module_ports(text):
    """Every module's port names, from its header up to the first `);`."""
    out = {}
    for m in re.finditer(r"\bmodule\s+(\w+)", text):
        name = m.group(1)
        rest = text[m.end():]
        end = rest.find(");")
        if end < 0:
            continue
        header = rest[:end]
        ports = set()
        depth = 0
        for line in header.splitlines():
            line = line.strip()
            if not line:
                continue
            if depth == 0 and not line.startswith(("input", "output", "inout")) and "(" not in line:
                continue
            depth += line.count("(") - line.count(")")
            for piece in line.split(","):
                piece = piece.strip()
                # the packed range and the unpacked dimension both name things that are not ports
                piece = re.sub(r"\[[^\]]*\]", "", piece)
                ids = re.findall(r"\b([A-Za-z_]\w*)\b", piece)
                if not ids:
                    continue
                if piece.startswith(("input", "output", "inout")):
                    ports.add(ids[-1])
                elif depth >= 0 and ports:
                    ports.add(ids[-1].split("[")[0])
        out[name] = ports
    return out


def instances(text):
    """Every instantiation: the module named and the connections made to it."""
    out = []
    for m in re.finditer(r"\b(\w+)\s*(?:#\s*\([^;]*?\))?\s+(\w+)\s*\(", text):
        mod, inst = m.group(1), m.group(2)
        if mod in ("if", "for", "case", "always", "assign", "module", "function", "task", "logic", "else"):
            continue
        depth, i = 0, m.end() - 1
        while i < len(text):
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body = text[m.end():i]
        names = re.findall(r"\.\s*([A-Za-z_]\w*)\s*\(", body)
        if names:
            # A COUNT AS WELL AS A SET. A port connected twice is a synthesis error that a set comparison accepted,
            # and it cost a build: measured, `u_regs` passed 62 connections and the module takes 61.
            out.append((mod, inst, set(names), names))
    return out


def main(paths):
    files = {p.name: strip_comments(p.read_text()) for p in paths}
    ports = {}
    for text in files.values():
        ports.update(module_ports(text))
    bad = 0
    for fname, text in files.items():
        for mod, inst, conns, order in instances(text):
            if mod not in ports:
                continue
            want = ports[mod]
            if not want:
                continue
            missing = sorted(want - conns)
            extra = sorted(conns - want)
            dup = sorted({n for n in order if order.count(n) > 1})
            if missing or extra or dup:
                bad += 1
                print("%s: %s of %s" % (fname, inst, mod))
                if missing:
                    print("   NOT CONNECTED: %s" % ", ".join(missing))
                if extra:
                    print("   NOT A PORT:    %s" % ", ".join(extra))
                if dup:
                    print("   CONNECTED TWICE: %s" % ", ".join(dup))
    print("PORT_CHECK %s, %d bad instances" % ("PASS" if bad == 0 else "FAIL", bad))
    return 1 if bad else 0


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]] or sorted(Path(".").glob("*.sv"))
    sys.exit(main([a for a in args if a.suffix in (".sv", ".v")]))
