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


def params_of(text):
    """The parameter list of a module and its defaults, read from its header."""
    out = {}
    head = text[:text.index(");")] if ");" in text else text
    body = head[head.index("#("):] if "#(" in head else ""
    for m in re.finditer(r"parameter\s+[^=]*?\b(\w+)\s*=\s*([^,\n\)]+)", body):
        out[m.group(1)] = m.group(2).strip()
    return out


def norm(v):
    """A sized literal and a plain number are the same value. `9'sd40` in one file and `40` in the other is not a
    difference, and a checker that says it is would be turned off within a day."""
    v = v.strip()
    m = re.match(r"^\d*'\s*[sS]?([dDhHbBoO])([0-9a-fA-F_]+)$", v)
    if m:
        base = {"d": 10, "h": 16, "b": 2, "o": 8}[m.group(1).lower()]
        return str(int(m.group(2).replace("_", ""), base))
    return v


def check_wrapper(wrapper_path, inner_path):
    """A WRAPPER THAT OVERRIDES A PARAMETER SILENTLY UNDOES THE INNER DEFAULT. The old `fwd_top_bd` kept AW 10 and DEPTH 1024
    while its top moved to 11 and 2048, so the built design had a memory of a thousand blocks while the ring was planned
    for twenty four windows of forty nine blocks above block 784. The ring wrapped at block 1024, the twenty four window
    run wrote over the weights and over window zero, and every accumulator came back about twenty four times too large.
    Four windows end at block 979 and were correct, which is exactly how this hid. This compares the two parameter lists
    and fails on any difference."""
    w = params_of(open(wrapper_path).read())
    i = params_of(open(inner_path).read())
    bad = []
    for name, val in w.items():
        if name not in i:
            bad.append("%s is in the wrapper and not in %s" % (name, inner_path))
        elif norm(i[name]) != norm(val):
            bad.append("%s is %s in the wrapper and %s in %s" % (name, val, i[name], inner_path))
    for name in i:
        if name not in w:
            bad.append("%s is in %s and not in the wrapper" % (name, inner_path))
    return bad


def check_sources(top="engine_top_bd", script="bd_top.tcl"):
    """EVERY MODULE THE TOP MODULE NEEDS MUST BE NAMED IN THE BUILD SCRIPT, AND FORGETTING ONE IS SILENT UNTIL IT COSTS A
    BUILD. `tile_mem_bank5.sv` went into `gate.bat` and not into `bd_top.tcl`, so the gate was green and synthesis said
    `module 'tile_mem_bank5' not found` fifteen minutes later. This walks the instantiation tree from the top module and
    checks that the file holding every module it reaches is named in the build script.

    Modules that nothing in the tree reaches are not demanded, because the training blocks and their helpers are compiled
    by the gate and are deliberately not part of this design yet.
    """
    from pathlib import Path
    files = {}
    for p in sorted(p for d in ("package","number","datapath","encoder","engine","memory","stream",
                             "registers","top") for p in Path(d).glob("*.sv")) + sorted(Path(".").glob("*.v")):
        text = p.read_text()
        for m in re.finditer(r"^\s*(?:module)\s+(\w+)", text, re.M):
            # THE FULL PATH, NOT THE BARE NAME. This used to store `p.name` because every file was in this
            # one directory; with the folders it reopened the file by a name that resolves nowhere.
            files[m.group(1)] = p
    text_of = {n: (Path(f).read_text(), f) for n, f in files.items()}

    needed, todo = set(), [top]
    while todo:
        mod = todo.pop()
        if mod in needed or mod not in text_of:
            continue
        body, _ = text_of[mod]
        needed.add(mod)
        for m in re.finditer(r"^\s*(\w+)\s*(?:#\s*\([^;]*?\)\s*)?\w+\s*\(", body, re.M):
            todo.append(m.group(1))
    wanted = sorted({text_of[m][1] for m in needed})
    if not (Path(script).exists()):
        return ["%s is missing" % script]
    text = Path(script).read_text()
    missing = [f for f in wanted if f not in text]
    if missing:
        return ["%s does not name %s, and the hierarchy under %s needs it"
                % (script, ", ".join(missing), top)]
    return []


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
    for line in check_sources():
        print("SOURCE_CHECK FAIL: %s" % line)
        bad += 1
    wrap = check_wrapper("top/engine_top_bd.v", "top/engine_top.sv")
    if wrap:
        print("WRAPPER_CHECK FAIL, the pass through wrapper does not match its module")
        for line in wrap:
            print("   %s" % line)
        bad += 1
    else:
        print("WRAPPER_CHECK PASS, engine_top_bd carries every engine_top parameter at the same default")
    return 1 if bad else 0


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]] or sorted(p for d in ("package","number","datapath","encoder","engine","memory","stream",
                             "registers","top") for p in Path(d).glob("*.sv"))
    sys.exit(main([a for a in args if a.suffix in (".sv", ".v")]))
