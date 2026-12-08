"""Unit tests for MediaFetcher: Wikimedia Commons, Pexels, and Pixabay retrieval."""
import io
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from PIL import Image
import pytest

from pipeline.media.card_generator import CANVAS_HEIGHT, CANVAS_WIDTH
from pipeline.media.fetcher import MediaFetcher, format_sport_query
from schemas.common import SportType


def _make_dummy_image_bytes(width: int = 400, height: int = 300) -> bytes:
    buf = io.BytesIO()
    with Image.new("RGB", (width, height), (50, 100, 150)) as im:
        im.save(buf, "JPEG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_search_wikimedia_success(tmp_path: Path):
    """Verify Wikimedia Commons search and image download flow."""
    fetcher = MediaFetcher()
    out_file = tmp_path / "wiki_out.jpg"

    dummy_bytes = _make_dummy_image_bytes(800, 600)

    wiki_api_response = {
        "query": {
            "pages": {
                "12345": {
                    "title": "File:Dani Carvajal 2024.jpg",
                    "imageinfo": [
                        {
                            "url": "https://upload.wikimedia.org/dummy.jpg",
                            "mime": "image/jpeg",
                        }
                    ],
                }
            }
        }
    }

    mock_resp_api = MagicMock(status_code=200, json=lambda: wiki_api_response)
    mock_resp_img = MagicMock(status_code=200, content=dummy_bytes)

    with patch("httpx.AsyncClient.get") as mock_get:
        mock_get.side_effect = [mock_resp_api, mock_resp_img]
        result = await fetcher.search_and_download("Dani Carvajal", out_file, SportType.FOOTBALL)

    assert result is not None
    provider, attribution = result
    assert provider == "wikimedia"
    assert "Dani Carvajal 2024.jpg" in attribution
    assert out_file.exists()

    with Image.open(out_file) as im:
        assert im.size == (CANVAS_WIDTH, CANVAS_HEIGHT)


@pytest.mark.asyncio
async def test_search_pexels_success(tmp_path: Path):
    """Verify Pexels search and portrait image download flow."""
    fetcher = MediaFetcher(pexels_api_key="mock_key")
    out_file = tmp_path / "pexels_out.jpg"

    dummy_bytes = _make_dummy_image_bytes(600, 900)

    pexels_api_response = {
        "photos": [
            {
                "id": 101,
                "photographer": "Alex Sports",
                "src": {
                    "portrait": "https://images.pexels.com/dummy_portrait.jpg"
                },
            }
        ]
    }

    mock_resp_api = MagicMock(status_code=200, json=lambda: pexels_api_response)
    mock_resp_img = MagicMock(status_code=200, content=dummy_bytes)

    # Force provider to pexels
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_get.side_effect = [mock_resp_api, mock_resp_img]
        result = await fetcher.search_and_download(
            "football striker celebration",
            out_file,
            SportType.FOOTBALL,
            prefer_provider="pexels",
        )

    assert result is not None
    provider, attribution = result
    assert provider == "pexels"
    assert "Alex Sports" in attribution
    assert out_file.exists()


@pytest.mark.asyncio
async def test_search_all_fail_returns_none(tmp_path: Path):
    """Verify graceful None return when all network providers fail."""
    fetcher = MediaFetcher(pexels_api_key="mock_key", pixabay_api_key="mock_key")
    out_file = tmp_path / "fail_out.jpg"

    mock_err_resp = MagicMock(status_code=500)

    with patch("httpx.AsyncClient.get", return_value=mock_err_resp):
        result = await fetcher.search_and_download("unknown-entity-123", out_file, SportType.F1)

    assert result is None
    assert not out_file.exists()


def test_format_sport_query_avoids_double_tagging():
    assert format_sport_query("KL Rahul cricket", SportType.CRICKET) == "KL Rahul cricket"
    assert format_sport_query("KL Rahul", SportType.CRICKET) == "KL Rahul cricket"
    assert format_sport_query("football goal celebration", SportType.FOOTBALL) == "football goal celebration"
    assert format_sport_query("Max Verstappen", SportType.F1) == "Max Verstappen f1"


@pytest.mark.asyncio
async def test_wikimedia_filters_diagrams_and_respects_exclusions(tmp_path: Path):
    fetcher = MediaFetcher()
    dummy_bytes = _make_dummy_image_bytes(800, 600)

    wiki_response = {
        "query": {
            "pages": {
                "1": {
                    "index": 1,
                    "title": "File:2022 New Zealand Football League System.png",
                    "imageinfo": [{"url": "https://upload.wikimedia.org/diagram.png", "mime": "image/png", "width": 1200, "height": 900}],
                },
                "2": {
                    "index": 2,
                    "title": "File:Small Thumb.jpg",
                    "imageinfo": [{"url": "https://upload.wikimedia.org/small.jpg", "mime": "image/jpeg", "width": 150, "height": 120}],
                },
                "3": {
                    "index": 3,
                    "title": "File:Kane Williamson batting.jpg",
                    "imageinfo": [{"url": "https://upload.wikimedia.org/kane.jpg", "mime": "image/jpeg", "width": 800, "height": 600}],
                },
                "4": {
                    "index": 4,
                    "title": "File:Hagley Oval cricket.jpg",
                    "imageinfo": [{"url": "https://upload.wikimedia.org/hagley.jpg", "mime": "image/jpeg", "width": 900, "height": 600}],
                },
            }
        }
    }

    mock_api = MagicMock(status_code=200, json=lambda: wiki_response)
    mock_img = MagicMock(status_code=200, content=dummy_bytes)

    out1 = tmp_path / "out1.jpg"
    with patch("httpx.AsyncClient.get", side_effect=[mock_api, mock_img]):
        res1 = await fetcher.search_and_download("New Zealand cricket", out1, SportType.CRICKET, prefer_provider="wikimedia")
    assert res1 == ("wikimedia", "Wikimedia Commons // Kane Williamson batting.jpg")

    out2 = tmp_path / "out2.jpg"
    with patch("httpx.AsyncClient.get", side_effect=[mock_api, mock_img]):
        res2 = await fetcher.search_and_download(
            "New Zealand cricket",
            out2,
            SportType.CRICKET,
            prefer_provider="wikimedia",
            exclude_attributions={"Wikimedia Commons // Kane Williamson batting.jpg"},
        )
    assert res2 == ("wikimedia", "Wikimedia Commons // Hagley Oval cricket.jpg")


@pytest.mark.asyncio
async def test_corrupt_image_bytes_do_not_crash_search(tmp_path: Path):
    """Verify truncated/corrupt image payloads are discarded cleanly without raising."""
    fetcher = MediaFetcher(timeout=2.0)
    out_file = tmp_path / "corrupt_out.jpg"

    wiki_api_response = {
        "query": {
            "pages": {
                "123": {
                    "title": "File:Broken Image.jpg",
                    "imageinfo": [{"url": "https://upload.wikimedia.org/broken.jpg", "mime": "image/jpeg"}],
                }
            }
        }
    }
    mock_api = MagicMock(status_code=200, json=lambda: wiki_api_response)
    mock_bad_img = MagicMock(status_code=200, content=b"not-a-valid-jpeg-image")

    with patch("httpx.AsyncClient.get", side_effect=[mock_api, mock_bad_img]):
        res = await fetcher.search_and_download("Broken Test", out_file, SportType.F1, prefer_provider="wikimedia")

    assert res is None
    assert not out_file.exists()
