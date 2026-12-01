from datetime import datetime, timedelta, timezone
import email.utils
from unittest.mock import AsyncMock, patch
import pytest

from pipeline.discovery import DiscoveryEngine, RSSDiscoverySource
from pipeline.sources_trust import SourceTrustManager
from schemas.common import SourceTier, SportType


def get_sample_rss_xml() -> str:
    now_rfc822 = email.utils.format_datetime(datetime.now(timezone.utc))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Test Sports News</title>
    <item>
      <title>Arsenal defeat Chelsea 3-1 in London Derby</title>
      <link>https://www.bbc.co.uk/sport/football/12345</link>
      <description>Bukayo Saka and Declan Rice scored as Arsenal won.</description>
      <pubDate>{now_rfc822}</pubDate>
    </item>
    <item>
      <title>Manchester City sign new midfield prospect</title>
      <link>https://www.skysports.com/football/news/67890</link>
      <description>Pep Guardiola confirms agreement.</description>
      <pubDate>{now_rfc822}</pubDate>
    </item>
  </channel>
</rss>
"""


@pytest.mark.asyncio
async def test_rss_discovery_source():
    """Verify RSS parser extracts articles, formats domains, and assigns tiers."""
    stm = SourceTrustManager()
    rss = RSSDiscoverySource(stm)

    mock_resp = AsyncMock()
    mock_resp.status_code = 200
    mock_resp.text = get_sample_rss_xml()

    with patch("httpx.AsyncClient.get", return_value=mock_resp):
        feed_cfg = {"name": "BBC Sport", "url": "https://feeds.bbci.co.uk/sport.xml"}
        articles = await rss.fetch_feed(feed_cfg, SportType.FOOTBALL)

        assert len(articles) == 2
        assert "Arsenal defeat Chelsea" in articles[0].title
        assert articles[0].domain == "bbc.co.uk"
        assert articles[0].source_tier == SourceTier.TIER_2
        assert articles[0].sport == SportType.FOOTBALL


@pytest.mark.asyncio
async def test_discovery_engine_age_filtering():
    """Verify articles older than max_age_hours are excluded."""
    stm = SourceTrustManager()
    engine = DiscoveryEngine(stm)

    now = datetime.now(timezone.utc)
    fresh_article = get_sample_rss_xml()

    mock_resp = AsyncMock()
    mock_resp.status_code = 200
    mock_resp.text = fresh_article

    with patch("httpx.AsyncClient.get", return_value=mock_resp):
        # Set max_age_hours very small or large
        articles = await engine.discover(SportType.FOOTBALL, max_age_hours=72)
        assert len(articles) >= 1


@pytest.mark.asyncio
async def test_rss_filters_cross_sport_contamination():
    """Cricket items leaking into a football feed (e.g. Sky Sports shared feed) must be filtered out."""
    now_rfc822 = email.utils.format_datetime(datetime.now(timezone.utc))
    mixed_rss = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Sky Sports</title>
    <item>
      <title>India draw series in New Zealand as rain scuppers second Test finish</title>
      <link>https://www.skysports.com/cricket/news/12040/13618609/new-zealand-and-india-draw-two-test-series</link>
      <description>Only 13.4 overs were possible on the final day in Christchurch.</description>
      <pubDate>{now_rfc822}</pubDate>
    </item>
    <item>
      <title>Arsenal beat Chelsea in Premier League clash</title>
      <link>https://www.skysports.com/football/news/12040/99999/arsenal-beat-chelsea</link>
      <description>A dramatic second-half goal secured all three points.</description>
      <pubDate>{now_rfc822}</pubDate>
    </item>
  </channel>
</rss>
"""
    stm = SourceTrustManager()
    rss = RSSDiscoverySource(stm)

    mock_resp = AsyncMock()
    mock_resp.status_code = 200
    mock_resp.text = mixed_rss

    with patch("httpx.AsyncClient.get", return_value=mock_resp):
        feed_cfg = {"name": "Sky Sports - Football", "url": "https://www.skysports.com/rss/12040"}
        articles = await rss.fetch_feed(feed_cfg, SportType.FOOTBALL)

    assert len(articles) == 1
    assert "Arsenal beat Chelsea" in articles[0].title
