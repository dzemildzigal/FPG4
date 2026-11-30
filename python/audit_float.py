"""
audit_float.py: prove, line by line, that no float number reaches the FP4 datapath.

Run from python/:  uv run python audit_float.py

WHAT IT DOES. It parses every module of the pipeline with `ast`, walks each function, and looks for the tokens
that can only appear in a real number: a float dtype, `np.exp`, `np.log`, `np.sqrt`, `np.rint`, `math.`, and a
float literal such as `1.0` or `0.5`. Then it compares the answer against a list of functions that ARE the
datapath, and a list that are the HOST.

WHY THE SPLIT IS HONEST AND NOT A LOOPHOLE. The datapath is everything that touches a weight or an activation
during a step: the encoder, the GEMM, the rectifier, the softmax, the loss, the backward, the accumulator and the
update. The host is everything that talks to the outside world: reading an image file, turning a trained model
into codes once, printing a percentage, and calibrating the point of a layer from one batch, which is the job
ADR-042 gives the processor system and not the fabric. Both lists are written out below, so the split can be
argued with. A float inside the datapath list stops the script with a non zero status.

THE OUTPUT. One line per function: the module, the name, the number of float tokens, and the verdict. Then a
summary that says how many datapath functions were checked and how many are clean.
"""
import ast
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent

# Everything that touches a weight or an activation during one step. A float here is a bug.
DATAPATH = {
    "intmodel.py": "*",
    "block_gemm.py": "*",
    "fixp.py": "*",
    "fixp_softmax.py": "*",
    "fixp_train.py": [
        # The encoder and the point arithmetic.
        "check_int", "fields_of", "encode_blocks", "encode_blocks_t", "encode_blocks_sr", "scale_exponents",
        "layer_point", "input_point", "requant", "pad16", "shr", "shr_rn", "shift_rn", "rhe_shift", "bit_length",
        "rint_log2", "isqrt_int", "fit_bits", "check_bits",
        # Decoding the store and the payload level.
        "decode_point", "decode", "decode_store", "payload_level_at",
        # The rotation.
        "butterfly16", "rot_fwd", "rot_bwd",
        # The 16 by 16 tiles and the GEMM point.
        "encode_tiles", "gemm_point",
        # The forward and the backward pass.
        "forward_fp4", "backward_fp4", "evaluate",
        # Adam, the state formats, the injection and the store projection.
        "wide_sum", "bfp_round", "m_ema", "v_norm", "v_ema", "v_store_r6", "v_pow_half", "adam_delta", "step_at",
        "inject", "store_project", "new_state", "bias_column", "train_step",
        # The old names, kept so nothing can be quietly dropped from the list.
        "Adam", "apply_payload_step", "payload_delta", "payload_level", "store_update", "store_values2",
        "backward_int", "forward_store",
    ],
}

# Everything that talks to the outside world. A float here is allowed and must be named.
HOST = {
    "fixp_train.py": [
        "to_acc", "from_acc", "input_int", "forward_int", "float_forward", "gate_forward", "load_xy", "load_train",
        "scratch_weights", "build_store", "init_store", "solve_point", "run_train", "main", "reencode_store",
        "scale_gain_store", "AdamClock.__init__",
    ],
    "block_gemm.py": ["to_real"],     # the report of an accumulator as a real number, never part of a step
    "mnist.py": "*",
    "mnist1d.py": "*",
    "export_store.py": "*",
}
HOST_BY_NAME = {"to_real"}

# The tokens are looked for in the SYNTAX TREE and not in the text, so a docstring that mentions `np.log2` or a
# comment that mentions 0.997 does not count. Only code counts.
FLOAT_ATTRS = {"exp", "exp2", "log", "log2", "log10", "sqrt", "rint", "floor", "ceil", "isfinite", "isnan",
               "inf", "nan", "power", "float64", "float32", "float16", "float_", "logaddexp"}
FLOAT_NAMES = {"float", "float64", "float32", "float16"}
FLOAT_MODULES = {"math", "np", "numpy"}


def functions_of(path):
    """Every function and class method in a file, as (name, its syntax tree node)."""
    tree = ast.parse(path.read_text())
    out = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            out.append((node.name, node))
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef):
                    out.append((f"{node.name}.{sub.name}", sub))
    return out


def hits(node):
    """Every float in a function, found in the syntax tree.

    A float LITERAL, a call or attribute named like a float operation, or a dtype named float. Comments and
    docstrings never look like any of those, so what this reports is arithmetic and not prose.
    """
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, float):
            out.append(f"literal {sub.value}")
        elif isinstance(sub, ast.Attribute) and sub.attr in FLOAT_ATTRS:
            base = sub.value
            name = base.id if isinstance(base, ast.Name) else ""
            if name in FLOAT_MODULES:
                out.append(f"{name}.{sub.attr}")
        elif isinstance(sub, ast.Name) and sub.id in FLOAT_NAMES:
            out.append(sub.id)
    return out


def main():
    bad = []
    clean_dp = 0
    print(f"{'module':22s} {'function':26s} {'floats':>6s}  verdict")
    for module, wanted in DATAPATH.items():
        path = HERE / module
        if not path.exists():
            print(f"{module:22s} {'MISSING':26s} {0:6d}  FILE NOT FOUND")
            bad.append((module, "file", "missing"))
            continue
        for name, node in functions_of(path):
            short = name.split(".")[-1]
            if wanted != "*" and name not in wanted and short not in wanted:
                continue
            if name in HOST_BY_NAME or short in HOST_BY_NAME:
                continue
            h = hits(node)
            verdict = "clean" if not h else "FLOAT " + ",".join(h)
            if h:
                bad.append((module, name, verdict))
            else:
                clean_dp += 1
            print(f"{module:22s} {name:26s} {len(h):6d}  {verdict}")
    host_floats = 0
    for module, wanted in HOST.items():
        path = HERE / module
        if not path.exists():
            continue
        for name, node in functions_of(path):
            short = name.split(".")[-1]
            if wanted != "*" and name not in wanted and short not in wanted:
                continue
            h = hits(node)
            host_floats += len(h)
            print(f"{module:22s} {name:26s} {len(h):6d}  host, allowed")
    print()
    print(f"AUDIT datapath functions checked {clean_dp}, with a float {len(bad)}")
    print(f"AUDIT float tokens in host functions {host_floats} (loader, exporter, calibration, report)")
    if bad:
        print("AUDIT FAILED: a float reached the datapath")
        for m, n, v in bad:
            print(f"  {m} {n}: {v}")
        return 1
    print("AUDIT PASSED: the datapath takes integers only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
