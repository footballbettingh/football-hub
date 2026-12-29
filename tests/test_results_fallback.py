"""A download that fails must not take a league's season with it.

history.csv is written afresh on every run from whatever the two results
sources return, so what they leave out is gone from the model and from the
ledger's reach. Both read a stand-in for the network here.
"""

import pytest
import requests

from valuebets.sources import football_data_uk as uk, football_data_world as world

MAIN = ("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,MaxCH,MaxCD,MaxCA,AvgCH,AvgCD,AvgCA\n"
        "{div},14/08/2026,Alpha {div},Beta,2,1,2.1,3.5,3.9,2.0,3.4,3.7\n")
EXTRA = ("Country,League,Season,Date,Home,Away,HG,AG,MaxCH,MaxCD,MaxCA,AvgCH,AvgCD,AvgCA\n"
         "Norway,Eliteserien,2026,14/08/2026,{home},Beta,2,1,2.1,3.5,3.9,2.0,3.4,3.7\n")


class _Response:
    def __init__(self, text):
        self.content = text.encode()

    def raise_for_status(self):
        pass


@pytest.fixture
def raw(tmp_path, monkeypatch):
    for source in (uk, world):
        monkeypatch.setattr(source.config, "RAW_DIR", tmp_path)
        monkeypatch.setattr(source.config, "ensure_dirs", lambda: None)
    return tmp_path


def _network(monkeypatch, answer):
    """`answer(url)` returns the body, or raises."""
    monkeypatch.setattr(requests.Session, "get",
                        lambda self, url, **k: _Response(answer(url)))


def _refuse(url):
    raise requests.ConnectionError("reset")


BROKEN = [_refuse, lambda url: "<html>300 Multiple Choices</html>"]


@pytest.mark.parametrize("broken", BROKEN)
def test_the_season_on_disk_stands_in_for_a_failed_download(raw, monkeypatch, broken):
    kept = MAIN.format(div="D1")
    (raw / "fduk_D1_2627.csv").write_text(kept, encoding="utf-8")
    _network(monkeypatch, lambda url: broken(url) if "D1" in url else MAIN.format(div="E0"))

    frame = uk.fetch(["E0", "D1"], [2026], use_cache=False, pause=0)

    assert set(frame["competition"]) == {"PL", "BL1"}
    assert (raw / "fduk_D1_2627.csv").read_text(encoding="utf-8") == kept


@pytest.mark.parametrize("broken", BROKEN)
def test_a_season_never_downloaded_is_still_only_skipped(raw, monkeypatch, broken):
    _network(monkeypatch, lambda url: broken(url) if "D1" in url else MAIN.format(div="E0"))
    frame = uk.fetch(["E0", "D1"], [2026], use_cache=False, pause=0)
    assert set(frame["competition"]) == {"PL"}
    assert not (raw / "fduk_D1_2627.csv").exists()


@pytest.mark.parametrize("broken", BROKEN)
def test_an_extra_country_falls_back_the_same_way(raw, monkeypatch, broken):
    """It used to write the body before parsing it, so an error page replaced
    the good copy it would have needed."""
    kept = EXTRA.format(home="Kept")
    (raw / "fdw_NOR.csv").write_text(kept, encoding="utf-8")
    _network(monkeypatch, broken)
    frame = world.fetch(["NOR"], use_cache=False, pause=0)
    assert list(frame["home_team"]) == ["Kept"]
    assert (raw / "fdw_NOR.csv").read_text(encoding="utf-8") == kept


def test_a_good_download_replaces_the_copy_on_disk(raw, monkeypatch):
    (raw / "fdw_NOR.csv").write_text(EXTRA.format(home="Old"), encoding="utf-8")
    _network(monkeypatch, lambda url: EXTRA.format(home="New"))
    assert list(world.fetch(["NOR"], use_cache=False, pause=0)["home_team"]) == ["New"]
    assert "New" in (raw / "fdw_NOR.csv").read_text(encoding="utf-8")
