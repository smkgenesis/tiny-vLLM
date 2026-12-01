"""Recorded-plan path: equivalence and explicit external-input failures."""
import csv
import pathlib
import subprocess
import sys
import tempfile


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    executable, config, plans = map(pathlib.Path, sys.argv[1:])
    with tempfile.TemporaryDirectory(prefix="tiny-vllm-external-") as temporary:
        root = pathlib.Path(temporary)
        def invoke(name, plan, code):
            result = subprocess.run([str(executable), "--config", str(config), "--external-plans", str(plan),
                                     "--output", str(root / name)], capture_output=True, text=True, timeout=10)
            assert result.returncode == code, (result.stdout, result.stderr)
            return root / name
        standalone = subprocess.run([str(executable), "--config", str(config), "--output", str(root / "standalone")],
                                    capture_output=True, text=True, timeout=10)
        assert standalone.returncode == 0, standalone.stderr
        external = invoke("external", plans, 0)
        base, online = rows(root / "standalone" / "summary.csv")[0], rows(external / "summary.csv")[0]
        for key in ("completed_write_bytes", "completed_read_bytes", "completed_transactions", "backend_cycles", "serving_steps"):
            assert base[key] == online[key], (key, base[key], online[key])
        completed = lambda directory: [(row["phase"], row["layer"], row["address"], row["bytes"], row["write"])
                                      for row in rows(directory / "transactions.csv") if row["event"] == "completed"]
        assert completed(root / "standalone") == completed(external)
        text = plans.read_text(encoding="utf-8")
        reused = root / "reuse.yaml"
        reused.write_text(text.replace("external-A", "external-B"), encoding="utf-8")
        reuse_output = invoke("synthetic-reuse", reused, 0)
        assert completed(external) == completed(reuse_output)
        cases = [text.replace("token_end: 3", "token_end: 0", 1),
                 text.replace("block_table: [0]", "block_table: []", 1),
                 text.replace("block_table: [0]", "block_table: [0, 0]", 1),
                 text.replace("token_end: 5", "token_end: 6", 1)]
        for index, contents in enumerate(cases):
            path = root / f"bad-{index}.yaml"; path.write_text(contents, encoding="utf-8")
            assert rows(invoke(f"bad-{index}", path, 3) / "summary.csv")[0]["status"] == "protocol_error"
        short = root / "short.yaml"; short.write_text(text, encoding="utf-8")
    print("external plans: equivalence, invalid range/table/mapping and completion checks passed")


if __name__ == "__main__":
    main()
