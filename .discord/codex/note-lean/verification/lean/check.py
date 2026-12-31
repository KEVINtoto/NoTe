"""Check signed division MIR, layout theorems, and Rust boundary examples.

This is a narrow, trusted translator for rustc 1.99.1's human-readable MIR.
It accepts acyclic control flow on plain integers and comparisons only.
Run from the repository root with python3 verification/lean/check.py.
"""

import argparse
import os
import re
import subprocess
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HEADER = "fn floor_divmod_values(_1: i32, _2: i32) -> (i32, i32) {"
DIV_GUARDS = {"(b = 0)", "((b = -1) ∧ (a = -2147483648))"}
OP = {
    "Eq": "=", "Ne": "≠", "Lt": "<", "BitAnd": "∧", "Div": ".tdiv",
    "Rem": ".tmod", "AddWithOverflow": "+", "SubWithOverflow": "-",
    "Add": "+", "Sub": "-",
}
ASSERT = re.compile(
    r'assert\(!(?:move|copy) ([^,]+), "[^"]+", .*\) -> '
    r'\[success: (bb\d+), unwind continue\];'
)
SWITCH = re.compile(r"switchInt\((?:move|copy) (_\d+)\) -> \[0: (bb\d+), otherwise: (bb\d+)\];")


def operand(arg, env):
    if arg == "const i32::MIN":
        return "-2147483648"
    if m := re.fullmatch(r"const (-?\d+)_i32", arg):
        return m[1]
    if m := re.fullmatch(r"(?:move|copy) (.+)", arg):
        return env[m[1]]
    raise ValueError(f"Unsupported operand {arg}")


def assign(line, env, bools, guards):
    """Inline SSA values. A checked result is available only on assert success."""
    if m := re.fullmatch(r"(_\d+) = (copy|move) (.*);", line):
        env[m[1]] = operand(f"{m[2]} {m[3]}", env)
        return
    if m := re.fullmatch(r"_0 = \(([^,]+), ([^,]+)\);", line):
        env["_0"] = f"({operand(m[1], env)}, {operand(m[2], env)})"
        return
    m = re.fullmatch(r"(_\d+) = (\w+)\(([^,]+), ([^,]+)\);", line)
    if not m or m[2] not in OP:
        raise ValueError(f"Unsupported statement {line}")
    dst, op, left, right = m.groups()
    x, y = operand(left, env), operand(right, env)
    if op in ("Div", "Rem"):
        if (x, y) != ("a", "b") or not DIV_GUARDS.issubset(guards):
            raise ValueError("Expected both signed division guards on the original arguments")
        env[dst] = f"({x}{OP[op]} {y})"
    elif op in ("Add", "Sub"):
        env[dst] = f"(Int32.ofInt ({x} {OP[op]} {y})).toInt"
    elif op == "Ne" and left.split()[-1] in bools:
        env[dst] = f"¬ ({x} ↔ {y})"
    elif op.endswith("WithOverflow"):
        value = f"({x} {OP[op]} {y})"
        return dst, value
    else:
        env[dst] = f"({x} {OP[op]} {y})"


def translate(body):
    """Follow branches, keeping their environments separate. No calls or loops."""
    bools = set(re.findall(r"let (?:mut )?(_\d+): bool;", body))
    code = body[body.index("    bb0: {"):]
    chunks = re.findall(r"^    (bb\d+): \{\n((?:        [^\n]+\n)+)    \}$", code, re.M)
    blocks = dict(chunks)
    if len(blocks) != len(chunks) or code.strip() != "\n\n".join(
        f"    {label}: {{\n{lines}    }}" for label, lines in chunks
    ).strip():
        raise ValueError("Unrecognized MIR block structure")

    def visit(label, env, path, guards):
        if label in path:
            raise ValueError("Unexpected loop")
        path = path | {label}
        *statements, term = blocks[label].strip().splitlines()
        term = term.strip()
        pending = None
        for line in map(str.strip, statements):
            if pending:
                raise ValueError("Expected immediate overflow check")
            if not re.fullmatch(r"Storage(?:Live|Dead)\(_\d+\);", line):
                pending = assign(line, env, bools, guards)
        if m := ASSERT.fullmatch(term):
            if pending:
                dst, value = pending
                if m[1] != f"({dst}.1: bool)":
                    raise ValueError("Wrong overflow flag")
                err = f"¬ Fits {value}"
                env[f"({dst}.0: i32)"] = value
            else:
                err = env[m[1]]
            return f"if {err} then none else\n  " + visit(m[2], env, path, guards | {err})
        if pending:
            raise ValueError("Missing overflow check")
        if m := SWITCH.fullmatch(term):
            test = env[m[1]]
            if m[1] not in bools:
                test = f"{test} ≠ 0"
            yes = visit(m[3], env.copy(), path, guards)
            no = visit(m[2], env.copy(), path, guards)
            return f"if {test} then ({yes}) else ({no})"
        if m := re.fullmatch(r"goto -> (bb\d+);", term):
            return visit(m[1], env, path, guards)
        if term == "return;":
            return f"some ({env['_0']})"
        raise ValueError(f"Unsupported terminator {term}")

    return visit("bb0", {"_1": "a", "_2": "b"}, set(), set())


def extract(mir, profile):
    bodies = re.findall(r"^(// MIR FOR CTFE\n)?" + re.escape(HEADER) + r"\n(.*?)^\}", mir, re.M | re.S)
    if [tag for tag, _ in bodies] != ["", "// MIR FOR CTFE\n"]:
        raise ValueError("Expected exactly one runtime and one CTFE body")
    for tag, body in bodies:
        name = profile + ("CTFE" if tag else "Runtime")
        checks = "true" if profile == "debug" else "false"
        yield f"""
def {name} (a b : Int) : Option (Int × Int) :=
  {translate(body)}

theorem {name}_spec {{a b : Int}} (ha : Fits a) (hb : Fits b) :
    {name} a b = spec a b := flow_spec {checks} ha hb

#print axioms {name}_spec
"""


def merged_certificate(mir):
    """Read a fully evaluated pair. Lean checks it against the fixed input axes."""
    pattern = (
        r"^fn merged_axis\(\) -> \(i32, i32\) \{\n    let mut _0: \(i32, i32\);\n\n"
        r"    bb0: \{\n        _0 = const \((-?\d+)_i32, (-?\d+)_i32\);\n"
        r"        return;\n    \}\n\}$"
    )
    (extent, stride), = re.findall(pattern, mir, re.M)
    return f"""
def merged : Axis := ⟨{extent}, {stride}, by decide⟩

theorem merged_spec :
    let xs : List Axis := [⟨3, 1, by decide⟩, ⟨2, 3, by decide⟩]
    size xs = size [merged] ∧ ∀ i, offset xs i = offset [merged] i := by
  intro xs
  have h : Coalesces true xs [merged] :=
    .join ⟨3, 1, by decide⟩ ⟨2, 3, by decide⟩ [] (by decide)
  have hs := coalesces_sound h
  exact ⟨hs.1, fun i => hs.2.2 i (.inl rfl)⟩

#print axioms merged_spec
"""


def compile_mir(tmp, profile):
    command = ["cargo", "rustc", "--locked", "--offline", "--lib", "--target-dir", tmp]
    if profile == "release":
        command.append("--release")
    subprocess.run(command + ["--", "--emit=mir"], cwd=ROOT, check=True)
    mir, = Path(tmp, profile, "deps").glob("noodte-*.mir")
    return mir.read_text()


def compile_public(tmp, profile, *flags):
    config = tomllib.loads((ROOT / ".cargo/config.toml").read_text())
    lib, = Path(tmp, profile, "deps").glob("libnoodte-*.rlib")
    optimize = ["-O"] if profile == "release" else []
    subprocess.run(
        ["rustc", "--edition=2024", "-Dwarnings", *optimize, *config["build"]["rustflags"],
         *flags, "--extern", f"noodte={lib}", HERE / "public.rs"],
        cwd=ROOT, env={**os.environ, "RUSTC_BOOTSTRAP": config["env"]["RUSTC_BOOTSTRAP"]},
        check=True,
    )


def public_entries(tmp):
    """Extract dynamic call sites and a compile-time layout result."""
    compile_public(tmp, "release", "--crate-type=lib", "-Zmir-opt-level=4", "-Zinline-mir",
                   "-Zinline-mir-threshold=10000", "-Zinline-mir-hint-threshold=10000",
                   "--emit=mir", "--out-dir", tmp)
    mir = Path(tmp, "public.mir").read_text()
    yield merged_certificate(mir)
    for name, field in (("quotient", "fst"), ("residue", "snd")):
        pattern = rf"^fn {name}\(_1: i32, _2: i32\) -> i32 \{{\n(.*?)^\}}"
        body, = re.findall(pattern, mir, re.M | re.S)
        yield f"""
def {name} (a b : Int) : Option Int :=
  {translate(body)}

theorem {name}_spec {{a b : Int}} (ha : Fits a) (hb : Fits b) :
    {name} a b = (spec a b).map Prod.{field} := by
  rw [← flow_spec false ha hb]
  simp only [{name}, flow]
  repeat' first | rfl | split

#print axioms {name}_spec
"""


def check_proof(proof, tmp, replay):
    source = Path(tmp, "NoTeAll.lean")
    source.write_text(proof)
    run = subprocess.run(
        ["lean", "-DwarningAsError=true", f"--root={tmp}",
         "-o", source.with_suffix(".olean"), source], cwd=HERE,
        text=True, stdout=subprocess.PIPE,
    )
    print(run.stdout, end="")
    run.check_returncode()
    for name in re.findall(r"^#print axioms (\w+)$", proof, re.M):
        report = re.search(
            rf"^'NoTe\.{name}' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])$",
            run.stdout, re.M,
        )
        if not report:
            raise ValueError(f"Missing axiom report for {name}")
        if report[1]:
            unexpected = set(report[1].split(", ")) - {"propext", "Classical.choice", "Quot.sound"}
            if unexpected:
                raise ValueError(f"Unexpected axioms in {name}: {unexpected}")
    if replay:
        prefix = subprocess.check_output(["lean", "--print-prefix"], cwd=HERE, text=True).strip()
        for checker in ("leanchecker", "leanchecker-paranoid"):
            subprocess.run(
                [Path(prefix, "bin", checker), "-v", source.stem], cwd=tmp,
                env={**os.environ, "LEAN_PATH": tmp}, check=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="print generated Lean declarations")
    parser.add_argument("--replay", action="store_true", help="replay all proofs with both Lean checkers")
    args = parser.parse_args()
    lean = (HERE / "lean-toolchain").read_text().strip().split(":v")[-1]
    for cmd, version, cwd in [("rustc", "1.99.1", ROOT), ("lean", lean, HERE)]:
        try:
            actual = subprocess.check_output([cmd, "--version"], cwd=cwd, text=True).strip()
        except FileNotFoundError:
            parser.error(f"Add {cmd} {version} to PATH (see verification/lean/README.md)")
        if not re.search(rf" {re.escape(version)}[ ,]", actual):
            raise ValueError(f"Expected {cmd} {version}, found {actual}")
        print(actual, flush=True)
    with tempfile.TemporaryDirectory(prefix="noodte-mir-") as tmp:
        generated = ""
        for profile in ("debug", "release"):
            generated += "".join(extract(compile_mir(tmp, profile), profile))
            probes = Path(tmp, profile, "probes")
            compile_public(tmp, profile, "--test", "-o", probes)
            subprocess.run([probes], check=True)
        generated += "".join(public_entries(tmp))
        if args.show:
            print(generated, flush=True)
        proof = (HERE / "NoTe.lean").read_text() + "\nnamespace NoTe\n" + generated + "\nend NoTe\n"
        check_proof(proof, tmp, args.replay)


if __name__ == "__main__":
    main()
