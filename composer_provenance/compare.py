"""Read-only check for a saved Composer Python source file. Does not import the target."""
import ast
import difflib
import hashlib
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
if len(sys.argv) != 2:
    raise SystemExit("Usage: python compare.py path/to/pck_lib_v8.py.bak_pre_twostage")
path = Path(sys.argv[1])
src = path.read_text(encoding="utf-8-sig")
tree = ast.parse(src)
nodes = [node for node in tree.body if isinstance(node, ast.Assign)
         and any(getattr(t, "id", "") == "COMPOSER_SYS_V8" for t in node.targets)]
if len(nodes) != 1:
    raise SystemExit("Expected exactly one COMPOSER_SYS_V8 assignment")
text = ast.literal_eval(nodes[0].value)
print("System prompt SHA256:", hashlib.sha256(text.encode("utf8")).hexdigest())
for file in sorted(root.glob("0*.txt")):
    print(file.name, "MATCH" if text == file.read_text(encoding="utf8") else "different")
ref = (root / "03_reconstructed.txt").read_text(encoding="utf8")
for line in difflib.unified_diff(ref.splitlines(), text.splitlines(), "reconstructed", "input", lineterm=""):
    print(line)
def method(code):
    cls = next(n for n in ast.parse(code).body if isinstance(n, ast.ClassDef) and n.name == "TIDEV8Method")
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "experience")
try:
    current = method(src)
    ref = method((root / "reference.py.txt").read_text(encoding="utf8"))
    print("TIDEV8Method.experience AST matches reconstruction:", ast.dump(current) == ast.dump(ref))
except StopIteration:
    print("TIDEV8Method.experience not found")
print("These comparisons do not establish which file ran historically.")
