#!/usr/bin/env python3
"""check_instances.py: every instance in the RTL names every port of its module.

WHY THIS EXISTS, WITH THE FAULT THAT PAID FOR IT. On 2026-12-04 the ReLU enable reached the register file and
reached nothing else. `fwd_top.sv` holds two instances whose connection lists both begin
`.start(start), .eng_clr(eng_clr)`, and my edit hit the register file instead of the engine. The engine's new
`relu_en` port was left out, an unconnected input reads as zero, synthesis removed the activation as dead logic,
and the board returned the raw accumulators with the activation bit set. The gate was green and the build was
clean. Nothing but silicon could see it, because nothing asked whether an instance names all of its module's ports.

WHAT IT CHECKS. For every module declaration in `rtl/*.sv` and `rtl/*.v`, collect the port names. Then for every
instance of that module in those same files, require `.<port>(` or `.*`. It reports:

    MISSING  the instance does not name a port the module declares
    EXTRA    the instance names something the module does not declare, which is also a compile fault

It does not parse SystemVerilog. It reads the shapes this codebase actually uses: ANSI ports, one or more per
line, and instances whose connection list opens on the module name and closes with `);` at the same depth.

    python3 board/check_instances.py        exit 0 clean, exit 1 on any finding
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent / "rtl"


def strip_comments(text):
    """Remove comments, keeping line structure so positions stay readable."""
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("//"):
            out.append("")
            continue
        # A TRAILING COMMENT CARRIES WORDS THAT LOOK LIKE PORT NAMES. `relu_en,  // the run time activation choice`
        # put `choice` into the port list of the first version of this check.
        line = re.sub(r"/\*.*?\*/", "", line)
        line = line.split("//", 1)[0]
        out.append(line)
    return "\n".join(out)


def split_top(text):
    """Split on commas that are not inside brackets or parentheses."""
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def module_ports(path):
    """{module name: [port names]} for every module in one file.

    THE PORT LIST IS THE TEXT BETWEEN THE LAST `)(` OF THE HEADER AND ITS CLOSING `);`, and a port name is any
    identifier that is followed by a comma or the closing parenthesis. That is exactly the shape this codebase
    writes: ANSI ports, one or more per line, with the type before the name. My first attempt matched brackets and
    parentheses by hand and returned one port per module, which is worse than no check because it reports faults
    that are not there.
    """
    text = strip_comments(path.read_text())
    found = {}
    for m in re.finditer(r"\bmodule\s+([A-Za-z_]\w*)", text):
        name = m.group(1)
        rest = text[m.end():]
        close = rest.find(");")
        if close < 0:
            continue
        head = rest[:close + 1]   # keep the closing parenthesis, the last port name is followed by it
        ports_txt = head.rsplit(")(", 1)[1] if ")(" in head else head
        # A PORT MAY CARRY AN UNPACKED ARRAY DIMENSION: `acc[LANES]` is followed by a comma and not by anything
        # else. The first version of this line missed every such port and reported false faults.
        names = re.findall(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*(?=[,)])", ports_txt)
        found[name] = names
    return found


def match_paren(text, i):
    """Index of the parenthesis that closes the one at `i`, or -1."""
    depth = 0
    while i < len(text):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def instance_connections(path, modname):
    """[(line number, instance name, set of named ports, has .*)] for every instance of one module.

    THE FIRST VERSION OF THIS FUNCTION MIXED TWO STRINGS. It searched for `#(` inside the remainder of the text
    but then used that offset to index the whole file, so every parameterised instance was skipped and the check
    found ten instances where the design has thirty five. A checker that sees a third of the design is a checker
    that passes while the design is broken.
    """
    text = strip_comments(path.read_text())
    out = []
    for m in re.finditer(r"(?m)^\s+" + re.escape(modname) + r"\b", text):
        j = m.end()
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "#":
            j += 1
            while j < len(text) and text[j].isspace():
                j += 1
            if j >= len(text) or text[j] != "(":
                continue
            close_at = match_paren(text, j)
            if close_at < 0:
                continue
            j = close_at + 1
        im = re.match(r"\s*([A-Za-z_]\w*)\s*\(", text[j:])
        if not im:
            continue
        inst = im.group(1)
        open_at = j + im.end() - 1
        close_at = match_paren(text, open_at)
        if close_at < 0:
            continue
        body = text[open_at:close_at]
        names = set(re.findall(r"\.([A-Za-z_]\w*)\s*\(", body))
        line = text[:m.start()].count("\n") + 1
        out.append((line, inst, names, ".*" in body))
    return out


def main():
    files = sorted(p for p in list(ROOT.rglob("*.sv")) + list(ROOT.rglob("*.v"))
                   if "tb" not in p.parts and "exp" not in p.parts)
    ports = {}
    origin = {}
    for f in files:
        for name, plist in module_ports(f).items():
            if name in ports and ports[name] != plist:
                print("DUPLICATE %s is declared in %s and again in %s with a different port list"
                      % (name, origin[name], f.name))
            ports[name] = plist
            origin[name] = f.name

    findings = 0
    instances = 0
    for f in files:
        for modname in ports:
            for line, inst, named, dotstar in instance_connections(f, modname):
                if dotstar:
                    continue
                instances += 1
                want = ports[modname]
                missing = [p for p in want if p not in named]
                extra = [p for p in named if p not in want]
                if missing:
                    findings += 1
                    print("MISSING %s:%d  %s of %s does not name: %s"
                          % (f.name, line, inst, modname, ", ".join(missing)))
                if extra:
                    findings += 1
                    print("EXTRA   %s:%d  %s of %s names ports the module does not declare: %s"
                          % (f.name, line, inst, modname, ", ".join(sorted(extra))))

    if findings:
        print("INSTANCES FAILED: %d findings over %d instances" % (findings, instances))
        return 1
    print("INSTANCES PASS: %d instances, every port named, %d modules" % (instances, len(ports)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
