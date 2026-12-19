from rfqbot.sources.generator import generate
from rfqbot.sources.normalize import NORMALIZERS
from rfqbot.store.archive import load_archive, save_archive
from rfqbot.store.events import EventStore


def test_an_archived_log_loads_back_with_the_same_events(tmp_path):
    first = EventStore(":memory:", NORMALIZERS)
    generate(first, seed=3, n_rfqs=20, days=1)
    save_archive(first, tmp_path / "log.jsonl.gz")
    second = load_archive(tmp_path / "log.jsonl.gz", NORMALIZERS)
    assert list(second.stream()) == list(first.stream()) and len(list(first.stream())) > 50
