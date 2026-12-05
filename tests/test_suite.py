from pathlib import Path

from astra.eval.suite import GoldenSuite


def test_demo_suite_roundtrip(tmp_path: Path):
    import sys

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from scripts.build_golden_suites import write_builtin_demo

    path = tmp_path / "demo.json"
    write_builtin_demo(path)
    suite = GoldenSuite.load(path)
    assert suite.name == "demo"
    assert len(suite.cases) >= 5
    assert any(c.expect_json for c in suite.cases)


def test_committed_suites_exist():
    root = Path(__file__).resolve().parents[1] / "data" / "suites"
    for name in ("demo", "public_qa", "instruct_format", "mini_rag"):
        path = root / f"{name}.json"
        assert path.exists(), path
        suite = GoldenSuite.load(path)
        assert len(suite.cases) >= 5
