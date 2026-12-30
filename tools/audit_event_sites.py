"""Inventory event calls and direct buffer accesses without importing the engine."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path


WRITERS = {"emit", "emit_boost_changes", "_append_event", "_append_boost_changes",
           "capture_conditions", "capture_conditions_from_values", "_record_condition"}
CONTROL = (ast.If, ast.For, ast.While, ast.IfExp, ast.comprehension)


def expression(node):
    """Render a source expression without evaluating it."""
    return ast.unparse(node) if node is not None else None


def call_name(node):
    """Return the terminal name of a call."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


class Inventory(ast.NodeVisitor):
    """Collect syntactic event sites with their enclosing functions and branches."""

    def __init__(self, path):
        self.path = path
        self.functions = []
        self.controls = []
        self.sites = []

    def visit_FunctionDef(self, node):
        """Track the current function while visiting its body."""
        self.functions.append(node.name)
        self.generic_visit(node)
        self.functions.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def generic_visit(self, node):
        """Track syntactic control nesting for calls and attribute accesses."""
        control = None
        if isinstance(node, CONTROL):
            control = type(node).__name__
        elif isinstance(node, ast.Call) and call_name(node.func) in {
            "cond", "switch", "scan", "while_loop", "fori_loop", "vmap"}:
            control = expression(node.func)
        if control:
            self.controls.append(control)
        super().generic_visit(node)
        if control:
            self.controls.pop()

    def record(self, node, category, name, **extra):
        """Store a source location and its lexical context."""
        self.sites.append(dict(path=self.path, line=node.lineno, function=".".join(self.functions),
                               category=category, name=name, control=list(self.controls), **extra))

    def visit_Call(self, node):
        """Find append calls and condition capture calls."""
        name = call_name(node.func)
        if name in WRITERS:
            kind = expression(node.args[1]) if name == "emit" and len(node.args) > 1 else None
            self.record(node, "writer_call", name, kind=kind,
                        enabled=next((expression(k.value) for k in node.keywords if k.arg == "enabled"), None))
        self.generic_visit(node)

    def visit_Attribute(self, node):
        """Find explicit event-buffer access and known reader fields."""
        if node.attr == "events":
            self.record(node, "buffer_access", expression(node))
        elif isinstance(node.value, ast.Name) and node.value.id in {"events", "e"} and node.attr in {
                "valid", "kind", "source", "slot", "detail", "count", "unpack", "data",
                "apparent_slot", "apparent_switch_to", "overflow"}:
            self.record(node, "field_access", expression(node))
        self.generic_visit(node)


def enum_values(tree, name):
    """Extract literal integer enum members from the source."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return {target.id: ast.literal_eval(item.value) for item in node.body
                    if isinstance(item, ast.Assign) for target in item.targets
                    if isinstance(target, ast.Name) and isinstance(item.value, ast.Constant)}
    return {}


def main():
    """Write a deterministic JSON inventory of the checked-out engine."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sites = []
    for path in sorted((root / "ninjax").rglob("*.py")):
        visitor = Inventory(str(path.relative_to(root)))
        visitor.visit(ast.parse(path.read_text(), filename=str(path)))
        sites.extend(visitor.sites)
    events = ast.parse((root / "ninjax/records/events.py").read_text())
    report = dict(
        counts=dict(Counter(s["category"] for s in sites)),
        writer_calls=dict(Counter(s["name"] for s in sites if s["category"] == "writer_call")),
        writer_files=dict(Counter(s["path"] for s in sites if s["category"] == "writer_call")),
        enum_values={name: enum_values(events, name) for name in ("EventKind", "Cause")},
        packed_metadata=dict(valid=[0, 1, False], kind=[1, 5, False],
                             source=[6, 2, True], target=[8, 2, True],
                             slot=[10, 4, True], cause=[14, 5, False]),
        notes=[
            "Counts are lexical sites, including helper definitions and calls, not runtime emissions.",
            "Control annotations describe lexical nesting only. Callback branches and vmap effects may be elsewhere.",
            "Field accesses use syntactic names and may include unrelated variables named e.",
            "Metadata layout is copied from _metadata_field; validate against source before changing packing.",
            "Source/target signed fields represent -2 through 1. Slot represents -8 through 7. "
            "Masking at pack time requires validating all actual producers, including sentinels.",
            "Apparent slot and apparent switch target are separate arrays. Audit dynamic ranges and "
            "visibility semantics before packing them.",
        ],
        sites=sites,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(sites)} source sites written to {args.output}")


if __name__ == "__main__":
    main()
