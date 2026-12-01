import pytest

run_matrix = pytest.importorskip("bench.run_matrix")
report = pytest.importorskip("bench.report")


def test_prometheus_sum_adds_label_sets_and_ignores_other_metrics() -> None:
    text = (
        "# HELP m_sum help\n"
        'm_sum{version="v1"} 1.5\n'
        'm_sum{version="v2"} 2.0\n'
        'm_sum_other{version="v1"} 100\n'
        'm_count{version="v1"} 7\n'
    )
    assert report.prometheus_sum(text, "m_sum") == 3.5
    assert report.prometheus_sum(text, "missing") == 0


def test_table() -> None:
    assert report.table(["a", "b"], [["x", "1"]]) == "| a | b |\n| --- | ---: |\n| x | 1 |"


def test_missing_results_are_tbd(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{report.START}\nold\n{report.END}\noutro\n")
    monkeypatch.setattr(report, "README", readme)
    monkeypatch.setattr(report, "RESULTS", tmp_path / "results")
    report.main()
    text = readme.read_text()
    assert text.startswith("intro\n") and text.endswith("outro\n")
    assert "old" not in text
    assert text.count("TBD") == len(report.SECTIONS)


def test_a_pause_in_the_history_is_detected(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "history.csv"
    path.write_text("Timestamp,Name\n" + "".join(f"{t},x\n" for t in (1, 1, 2, 3, 144, 145)))
    assert run_matrix.longest_pause_s(path) == 141


def test_every_configuration_changes_only_known_settings() -> None:
    from app.config import Settings

    runs = [run for name, group in run_matrix.experiments().items() for run in group if name != "smoke"]
    assert len({(run.exp, run.name) for run in runs}) == len(runs) >= 11
    for run in runs:
        env = {key.lower(): value for key, value in (run_matrix.BASE_ENV | run.env).items()}
        assert env.keys() <= Settings.model_fields.keys()
        Settings(_env_file=None, **env)
