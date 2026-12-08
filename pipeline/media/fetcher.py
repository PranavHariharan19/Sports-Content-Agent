"""Free media grounding fetcher (Wikimedia Commons, Pexels, Pixabay, Openverse)."""
import os
from pathlib import Path
import re
from typing import Optional, Set, Tuple
import httpx
from PIL import Image

from app.logging_config import get_logger
from pipeline.media.card_generator import MediaCardGenerator
from schemas.common import SportType

logger = get_logger(__name__)

USER_AGENT = "SportsShortsCommandCenter/1.0 (https://github.com/sports-shorts; contact@sportsshorts.local)"

NON_PHOTO_TITLE_TERMS = (
    "diagram", "system", "chart", "graph", "map", "logo", "emblem", "crest",
    "flag", "coat of arms", "coat_of_arms", "jersey", "kit", "icon",
    "satellite", "hierarchy", "bracket", "timeline", "locator", "blank", "outline",
    "puppet", "statue", "wax", "caricature", "sketch", "cartoon",
    "screenshot", "meme", "signature", "autograph", "plaque", "gravestone",
)


def format_sport_query(query: str, sport: SportType) -> str:
    """Append sport context only when not already present in the query."""
    q_lower = query.lower()
    sport_terms = {sport.value}
    if sport == SportType.F1:
        sport_terms.update({"formula 1", "formula one", "racing"})
    elif sport == SportType.FOOTBALL:
        sport_terms.add("soccer")
    if any(re.search(rf"\b{re.escape(term)}\b", q_lower) for term in sport_terms):
        return query
    return f"{query} {sport.value}"


class MediaFetcher:
    """Fetches open-licensed sports media from Wikimedia Commons, Pexels, and Pixabay."""

    def __init__(
        self,
        pexels_api_key: Optional[str] = None,
        pixabay_api_key: Optional[str] = None,
        card_generator: Optional[MediaCardGenerator] = None,
        timeout: float = 5.0,
        allow_share_alike: bool = True,
    ):
        self.pexels_api_key = pexels_api_key or os.getenv("PEXELS_API_KEY")
        self.pixabay_api_key = pixabay_api_key or os.getenv("PIXABAY_API_KEY")
        self.card_generator = card_generator or MediaCardGenerator()
        self.timeout = timeout
        self.allow_share_alike = allow_share_alike
        self.last_asset_rights: Optional[dict] = None

    def _fit_downloaded_image(self, temp_download: Path, output_path: Path) -> bool:
        """Fit downloaded image into 9:16 JPEG cleanly without letting corrupt files crash the stage."""
        try:
            self.card_generator.fit_to_vertical_9_16(temp_download, output_path)
            return True
        except Exception as e:
            logger.warning("Failed to fit downloaded image %s: %s", temp_download, str(e))
            output_path.unlink(missing_ok=True)
            return False
        finally:
            temp_download.unlink(missing_ok=True)

    async def search_and_download(
        self,
        query: str,
        output_path: Path,
        sport: SportType,
        prefer_provider: Optional[str] = None,
        exclude_attributions: Optional[Set[str]] = None,
    ) -> Optional[Tuple[str, str]]:
        """Search across providers, download best image, and format to 1080x1920 9:16 vertical canvas.

        Returns (provider_name, attribution) or None if all network providers fail.
        """
        clean_q = re.sub(r"[^\w\s-]", " ", query).strip()
        if not clean_q:
            return None

        temp_download = output_path.with_suffix(".tmp_download")
        providers = [
            ("wikimedia", lambda: self._search_wikimedia(clean_q, temp_download, exclude_attributions=exclude_attributions)),
            ("pexels", lambda: self._search_pexels(clean_q, temp_download, sport, exclude_attributions=exclude_attributions) if self.pexels_api_key else None),
            ("pixabay", lambda: self._search_pixabay(clean_q, temp_download, sport, exclude_attributions=exclude_attributions) if self.pixabay_api_key else None),
        ]

        for prov_name, search_fn in providers:
            if prefer_provider and prefer_provider != prov_name:
                continue
            coro = search_fn()
            if coro is None:
                continue
            res = await coro
            if res and self._fit_downloaded_image(temp_download, output_path):
                return res

        temp_download.unlink(missing_ok=True)
        return None

    async def _search_wikimedia(
        self,
        query: str,
        dest_path: Path,
        exclude_attributions: Optional[Set[str]] = None,
    ) -> Optional[Tuple[str, str]]:
        """Search Wikimedia Commons API for photographic images matching query."""
        url = "https://commons.wikimedia.org/w/api.php"
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"file:{query}",
            "gsrlimit": 10,
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 1200,
            "format": "json",
        }
        headers = {"User-Agent": USER_AGENT}

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(url, params=params, headers=headers)
                if resp.status_code != 200:
                    return None

                data = resp.json()
                pages = data.get("query", {}).get("pages", {})
                if not pages:
                    return None

                # Build candidates, filtering diagrams/tiny files, preferring JPEG/WebP over PNG,
                # and preserving MediaWiki search relevance order ("index").
                candidates = []
                for page_info in pages.values():
                    imageinfo = page_info.get("imageinfo", [])
                    if not imageinfo:
                        continue
                    info = imageinfo[0]
                    mime = info.get("mime", "").lower()
                    if mime not in ("image/jpeg", "image/png", "image/webp"):
                        continue

                    width = info.get("width")
                    height = info.get("height")
                    if width is not None and height is not None and (width < 400 or height < 300):
                        continue

                    title = page_info.get("title", "").replace("File:", "")
                    title_lower = title.lower()
                    if any(term in title_lower for term in NON_PHOTO_TITLE_TERMS):
                        continue

                    attribution = f"Wikimedia Commons // {title}"
                    if exclude_attributions and attribution in exclude_attributions:
                        continue

                    # Prefer resized 1200px thumburl to avoid downloading 15-25MB raw camera files in serverless
                    img_url = info.get("thumburl") or info.get("url")
                    if not img_url:
                        continue

                    ext = info.get("extmetadata") or {}
                    lic_short = str((ext.get("LicenseShortName") or {}).get("value") or "").strip()
                    lic_up = lic_short.upper()
                    is_nc_nd = "-NC" in lic_up or "NONCOMMERCIAL" in lic_up or "-ND" in lic_up
                    is_sa = "-SA" in lic_up or "SHAREALIKE" in lic_up or "BY-SA" in lic_up
                    if is_nc_nd or (not self.allow_share_alike and is_sa):
                        continue

                    artist_raw = str((ext.get("Artist") or {}).get("value") or "").strip()
                    artist_clean = re.sub(r"<[^>]+>", "", artist_raw).strip()
                    desc_url = str(info.get("descriptionurl") or img_url)
                    if artist_clean:
                        attribution = f"Wikimedia Commons // {title} by {artist_clean} ({lic_short or 'CC'})"

                    mime_rank = 0 if mime in ("image/jpeg", "image/webp") else 1
                    search_idx = page_info.get("index", 9999)
                    candidates.append((mime_rank, search_idx, img_url, title, attribution, lic_short, desc_url))

                candidates.sort(key=lambda c: (c[0], c[1]))

                for _, _, img_url, title, attribution, lic_short, desc_url in candidates[:3]:
                    if await self._download_and_verify(client, img_url, dest_path, headers):
                        self.last_asset_rights = {
                            "provider": "wikimedia",
                            "raw_license": lic_short or "UNKNOWN",
                            "source_url": desc_url,
                            "attribution": attribution,
                        }
                        logger.info("Found Wikimedia Commons image for query '%s': %s (%s)", query, title, lic_short)
                        return "wikimedia", attribution
        except Exception as e:
            logger.debug("Wikimedia search error for '%s': %s", query, str(e))

        return None

    async def _search_pexels(
        self,
        query: str,
        dest_path: Path,
        sport: SportType,
        exclude_attributions: Optional[Set[str]] = None,
    ) -> Optional[Tuple[str, str]]:
        """Search Pexels API for portrait sports action photography."""
        url = "https://api.pexels.com/v1/search"
        search_query = format_sport_query(query, sport)
        params = {
            "query": search_query,
            "per_page": 8,
            "orientation": "portrait",
        }
        headers = {"Authorization": self.pexels_api_key}

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(url, params=params, headers=headers)
                if resp.status_code != 200:
                    return None

                data = resp.json()
                photos = data.get("photos", [])
                for photo in photos:
                    img_url = photo.get("src", {}).get("portrait") or photo.get("src", {}).get("large2x")
                    if not img_url:
                        continue

                    photographer = photo.get("photographer", "Pexels Creator")
                    attribution = f"Photo by {photographer} on Pexels"
                    if exclude_attributions and attribution in exclude_attributions:
                        continue

                    if await self._download_and_verify(client, img_url, dest_path):
                        logger.info("Found Pexels image for query '%s' by %s", search_query, photographer)
                        return "pexels", attribution
        except Exception as e:
            logger.debug("Pexels search error for '%s': %s", query, str(e))

        return None

    async def _search_pixabay(
        self,
        query: str,
        dest_path: Path,
        sport: SportType,
        exclude_attributions: Optional[Set[str]] = None,
    ) -> Optional[Tuple[str, str]]:
        """Search Pixabay API for vertical sports photography."""
        url = "https://pixabay.com/api/"
        search_query = format_sport_query(query, sport)
        params = {
            "key": self.pixabay_api_key,
            "q": search_query,
            "image_type": "photo",
            "orientation": "vertical",
            "per_page": 8,
            "safesearch": "true",
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(url, params=params)
                if resp.status_code != 200:
                    return None

                data = resp.json()
                hits = data.get("hits", [])
                for hit in hits:
                    img_url = hit.get("largeImageURL") or hit.get("webformatURL")
                    if not img_url:
                        continue

                    user = hit.get("user", "Pixabay Artist")
                    attribution = f"Image by {user} on Pixabay"
                    if exclude_attributions and attribution in exclude_attributions:
                        continue

                    if await self._download_and_verify(client, img_url, dest_path):
                        logger.info("Found Pixabay image for query '%s' by %s", search_query, user)
                        return "pixabay", attribution
        except Exception as e:
            logger.debug("Pixabay search error for '%s': %s", query, str(e))

        return None

    async def _download_and_verify(
        self,
        client: httpx.AsyncClient,
        img_url: str,
        dest_path: Path,
        headers: Optional[dict] = None,
    ) -> bool:
        """Download remote image and verify that PIL can decode it without errors."""
        try:
            resp = await client.get(img_url, headers=headers or {}, follow_redirects=True)
            if resp.status_code != 200:
                return False

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with open(dest_path, "wb") as f:
                f.write(resp.content)

            # Validate PIL can open header and fully decode pixels
            with Image.open(dest_path) as im:
                im.verify()
            with Image.open(dest_path) as im_full:
                im_full.load()

            return True
        except Exception as e:
            logger.debug("Download/verify failed for %s: %s", img_url, str(e))
            dest_path.unlink(missing_ok=True)
            return False
