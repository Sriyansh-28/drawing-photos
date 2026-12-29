from pathlib import Path

import pytest

from scripts.reproduce import fill, tables

HEADER = "photo_type,class,ap50,ap50_low,ap50_high,precision,recall,drop,drop_low,drop_high\n"


def test_missing_results_stay_blank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results/simulated").mkdir(parents=True)
    (tmp_path / "results/simulated/scores_raw.csv").write_text(
        HEADER + "all,mean of scored classes,0.5,0.4,0.6,0.7,0.8,0.25,0.2,0.3\n")
    lines = tables()["measurements"].splitlines()
    assert lines[2] == "| 1. Clean drawing | `__` |  | `__` | `__` |"
    assert lines[3] == ("| 2. Simulated photo as taken | 0.500 (0.400 to 0.600) | "
                        "0.250 (0.200 to 0.300) | 0.700 | 0.800 |")


def test_fill_replaces_only_its_block_and_can_run_twice() -> None:
    text = "a\n<!-- t -->\n<!-- end t -->\nb"
    once = fill(text.replace("-->\n<!-- end", "-->\n\n<!-- end"), {"t": "one"})
    assert once == "a\n<!-- t -->\none\n<!-- end t -->\nb"
    assert fill(once, {"t": "two"}) == once.replace("one", "two")
