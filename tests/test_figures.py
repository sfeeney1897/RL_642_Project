"""Smoke test for pilots/figures.py: the figure and the tables build from the saved
results. Claude Code wrote it on 2026-11-25."""

from __future__ import annotations

from pilots import figures


def test_the_episode_figure_and_tables_build(tmp_path):
    figures._style()
    returns = figures.episode_figure(tmp_path)
    assert (tmp_path / "episode.pdf").is_file()
    assert returns["No charge"] < 0 < returns["Informed reference"]
    figures.tables(tmp_path)
    for name in ("parameters.tex", "baselines.tex", "change_effect.tex"):
        text = (tmp_path / name).read_text()
        assert text.count(r"\begin{tabular}") == 1 and r"\bottomrule" in text
