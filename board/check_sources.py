#!/usr/bin/env python3
"""check_sources.py -- every source file that exists must be in BOTH build lists.

WHY THIS EXISTS. On 2026-12-04 the same fault happened twice in one evening: `collector.sv` was added to the gate and not
to `bd_top.tcl`, and then `enc_block.sv` was added to both but its five dependencies were in neither. Each time the
synthesis build died with `[Synth 8-439] module 'x' not found` after a launch and a wait, and each time the person
running it had to read a log to find out which list was short.

The rule is already written in `docs/rtl-plan.md`: a new source file must be reachable in both build scripts. A rule
that is only written down gets broken. This checks it in a second and it is in `board/regress.sh` stage 1.

TWO LISTS, THREE PLACES. `rtl/gate.bat` holds the compile list in `set SRC=`. `rtl/bd_top.tcl` holds the synthesis list
as `$root/name.sv` on the `add_files` line. A file may be in the gate and not in the shipped design only if it is a
bench, and benches live in `tb/` where neither list looks.

Exit 0 and one line when every file is in both. Exit 1 with the exact names when it is not.
"""
import glob
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl")
GATE = os.path.join(ROOT, "gate.bat")
TCL = os.path.join(ROOT, "bd_top.tcl")

# FILES THAT EXIST ON PURPOSE AND ARE IN NEITHER LIST. Each one needs its reason here, or the next person deletes it
# thinking it was forgotten, or adds it to a build thinking that is the fix.
EXCLUDE = {
    "acc48_dsp.sv": "the DSP variant of the accumulator. The datapath must hold ZERO DSP48E1 slices, so it is never "
                    "built. It stays as the measurement that says the LUT form is cheaper than it looks.",
}

# FILES THAT ONLY THE SYNTHESIS LIST NEEDS. A bench instantiates the module under test directly, so a wrapper that
# exists only to give the block design a module reference is dead weight in the gate.
TCL_ONLY = {
    "engine_top_bd.v": "the block design's module reference wrapper. Every bench instantiates `engine_top` directly, "
                       "so this file is only ever read by synthesis.",
}


def on_disk():
    """Every .sv and .v in rtl/, by bare name. Benches are in tb/ and are not listed here."""
    out = set()
    for dirpath, dirnames, filenames in os.walk(ROOT):
        # tb/ holds benches and exp/ holds experiment files that no build reads. Both are skipped, exactly
        # as the old flat listing skipped them by not descending at all.
        dirnames[:] = [d for d in dirnames if d not in ("tb", "exp")]
        for name in filenames:
            if name.endswith(".sv") or name.endswith(".v"):
                out.add(name)
    return out


def gate_list():
    """The names on the `set SRC=` line, which is the compile list for the benches."""
    text = open(GATE, errors="ignore").read()
    m = re.search(r"^set SRC=(.*)$", text, re.M)
    if not m:
        sys.exit("FAIL: gate.bat has no `set SRC=` line")
    return set(re.findall(r"[A-Za-z0-9_]+\.(?:sv|v)\b", m.group(1)))


def tcl_list():
    """The names on the synthesis `add_files` line, which is the list that becomes the bitstream."""
    text = open(TCL, errors="ignore").read()
    names = set(re.findall(r"\$root/(?:[A-Za-z0-9_]+/)?([A-Za-z0-9_]+\.(?:sv|v))", text))
    if not names:
        sys.exit("FAIL: bd_top.tcl names no sources")
    return names


def main():
    disk, gate, tcl = on_disk(), gate_list(), tcl_list()
    # THE RAW SET IS KEPT. The exclusion check below asks whether the excluded file exists at all, and
    # after the folders arrived it cannot look in one place by name any more.
    all_files = set(disk)
    disk = {d for d in disk if d not in EXCLUDE}
    findings = []

    # AN EXCLUSION THAT NO LONGER EXISTS IS ALSO A FAULT, because the reason in the dict then describes nothing.
    # A BENCH THE GATE RUNS MUST BE A BENCH THE GATE COMPILES. `gate.bat` holds two lists: the files handed to `xvlog`
    # and the tops handed to `xelab` and `xsim`. `tb_amax16p.sv` went into the second and not the first, so the gate ran
    # and printed `Cannot find design unit work.tb_amax16p`. That is the same fault as a source file missing from a build
    # script, one level down, and it cost a thirteen minute gate run.
    #
    # THE RULE IS ABOUT THE TOPS THE GATE RUNS AND NOT ABOUT EVERY FILE IN tb/. Several benches are compiled on their own
    # by a one block synthesis run and are not part of this gate, and demanding them here would be a rule that is wrong
    # on the day it is written.
    gate_text = open(GATE).read()
    xvlog_line = next((l for l in gate_text.splitlines() if "call xvlog.bat" in l), "")
    loop_line = next((l for l in gate_text.splitlines() if "for %%T in (" in l), "")
    # THE NAMES ARE READ FROM THE `for %%T in (...)` LIST AND THE FILES FROM THE `xvlog` LINE. Reading both from the whole
    # file made the rule unable to fail: the top `tb_amax16p` is named on the loop line, so a bench missing from the
    # compile line still looked present, and removing it from the compile line changed nothing. A test that cannot fail
    # is not a test.
    wanted = set(re.findall(r"\b(tb_\w+)\b", loop_line.split("in (", 1)[1])) if "in (" in loop_line else set()
    for f in sorted(glob.glob(os.path.join(ROOT, "tb", "tb_*.sv"))):
        body = open(f, errors="replace").read()
        tops = set(re.findall(r"^\s*module\s+(tb_\w+)", body, re.M))
        if tops & wanted and ("tb\\" + os.path.basename(f)) not in xvlog_line:
            findings.append("%s defines %s, which the gate runs, and the file is not on the xvlog line of gate.bat"
                            % (os.path.basename(f), ", ".join(sorted(tops & wanted))))

    for name in sorted(EXCLUDE):
        if name not in all_files:
            findings.append("EXCLUDE names a file that does not exist: %s" % name)

    for name in sorted(disk):
        if name not in gate and name not in TCL_ONLY:
            findings.append("MISSING from gate.bat SRC: %s" % name)
        if name not in tcl:
            findings.append("MISSING from bd_top.tcl: %s" % name)
    for name in sorted(gate - disk):
        findings.append("gate.bat names a file that does not exist: %s" % name)
    for name in sorted(tcl - disk):
        findings.append("bd_top.tcl names a file that does not exist: %s" % name)

    if findings:
        for f in findings:
            print(f)
        print("SOURCES FAILED: %d findings over %d files" % (len(findings), len(disk)))
        return 1
    print("SOURCES PASS: %d files, every one in gate.bat and in bd_top.tcl, %d excluded on purpose, %d in the "
          "synthesis list only" % (len(disk), len(EXCLUDE), len(TCL_ONLY)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
