"""End to end: write a demo dataset with the CLI, then check it with the CLI."""

import pytest

from dstk.cli import main


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_demo_then_check_passes(tmp_path, capsys, task):
    out = tmp_path / f"{task}.parquet"
    assert main(["demo", task, str(out)]) == 0
    assert main(["check", str(out.with_suffix(".yaml")), "--strict"]) == 0
    assert "0 error(s), 0 warning(s)" in capsys.readouterr().out


def test_check_with_leak_warns_and_strict_fails(tmp_path, capsys):
    out = tmp_path / "leak.csv"
    main(["demo", "regression", str(out), "--leak"])
    cfg = str(out.with_suffix(".yaml"))
    assert main(["check", cfg]) == 0
    assert "leakage [leaky]" in capsys.readouterr().out
    assert main(["check", cfg, "--strict"]) == 1


def test_check_fails_on_errors_and_bad_config(tmp_path, capsys):
    out = tmp_path / "d.parquet"
    main(["demo", "binary", str(out)])
    cfg = out.with_suffix(".yaml")
    cfg.write_text(cfg.read_text().replace("task: binary", "task: multiclass"))
    assert main(["check", str(cfg)]) == 1
    cfg.write_text(cfg.read_text().replace("row_id", "rowid"))
    assert main(["check", str(cfg)]) == 2
    assert "error:" in capsys.readouterr().err


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.startswith("dstk ")
