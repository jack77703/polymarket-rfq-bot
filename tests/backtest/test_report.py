import csv
import re
from dataclasses import replace

import pytest

from rfqbot.backtest.report import build_report
from rfqbot.config import DEFAULT
from rfqbot.sources.generator import generate
from rfqbot.sources.normalize import NORMALIZERS
from rfqbot.store.decisions import DecisionStore
from rfqbot.store.events import EventStore

CFG = replace(DEFAULT, scenario_draws=500, bootstrap_runs=20)

REQUIRED = [
    "RFQs received", "Quoted", "Rejected", "Expired", "Executed", "Quote rate", "Execution rate", "Expected P&amp;L",
    "Realized P&amp;L", "Maximum downswing", "Maximum upswing", "Inventory over time",
    "Correlated exposure over time", "Results by market type", "Results by combo size",
    "Sensitivity to correlation", "How correlations are estimated", "Example quote",
]


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    out = tmp_path_factory.mktemp("report")
    events = EventStore(":memory:", NORMALIZERS)
    generate(events, seed=13, n_rfqs=200, days=3)
    generate(events, seed=14, n_rfqs=60, days=2, source="mock")
    path = build_report(events, DecisionStore(":memory:"), CFG, out)
    return path, path.read_text()


def test_example_names_every_leg_with_its_probability(report):
    example = report[1].split("Example quote")[1]
    table = example.split("Chance of this leg")[1].split("</table>")[0]
    assert len(re.findall(r"\d+\.\d%", table)) >= 2


def test_report_compares_model_edge_with_the_true_odds_of_the_simulation(report):
    assert "true odds" in report[1]


@pytest.mark.parametrize("heading", REQUIRED)
def test_report_has_every_result_the_assignment_asks_for(report, heading):
    assert heading in report[1]


def test_each_source_has_its_own_labeled_section(report):
    sections = re.findall(r'<section id="source-(\w+)"', report[1])
    assert sorted(sections) == ["generated", "mock"]
    assert "Simulated data" in report[1]


def test_every_chart_has_a_csv_with_rows(report):
    path, html = report
    names = re.findall(r'data-csv="([^"]+)"', html)
    assert len(names) >= 8
    for name in names:
        with open(path.parent / name) as f:
            assert len(list(csv.reader(f))) >= 2, name


def test_report_is_one_file_without_outside_links(report):
    assert not re.search(r'(src|href)="https?://', report[1])


def test_report_renders_when_nothing_filled(tmp_path):
    events = EventStore(":memory:", NORMALIZERS)
    generate(events, seed=15, n_rfqs=30, days=2, fill_rate=0.0)
    html = build_report(events, DecisionStore(":memory:"), CFG, tmp_path).read_text()
    assert "No paper fills" in html
