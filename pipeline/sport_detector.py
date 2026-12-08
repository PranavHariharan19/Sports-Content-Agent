"""Lightweight deterministic sport classification and cross-sport contamination guard."""
import re
from typing import Iterable, Optional
from urllib.parse import urlparse

from schemas.common import SportType

# High-confidence URL path/domain signatures
_URL_SPORT_PATTERNS = [
    (
        SportType.CRICKET,
        re.compile(
            r"(?:espncricinfo\.com|cricinfo\.com|cricbuzz\.com|icc-cricket\.com|bcci\.tv"
            r"|/(?:sport/)?cricket(?:/|$|-)|/r/cricket(?:/|$))",
            re.IGNORECASE,
        ),
    ),
    (
        SportType.F1,
        re.compile(
            r"(?:formula1\.com|fia\.com|/(?:sport/)?(?:formula1|formula-1|f1)(?:/|$|-)|/r/formula1(?:/|$))",
            re.IGNORECASE,
        ),
    ),
    (
        SportType.FOOTBALL,
        re.compile(
            r"(?:premierleague\.com|uefa\.com|fifa\.com"
            r"|/(?:sport/)?(?:football|soccer)(?:/|$|-)|/r/soccer(?:/|$))",
            re.IGNORECASE,
        ),
    ),
]

# High-signal vocabulary patterns for text scoring
_TEXT_SPORT_PATTERNS = {
    SportType.CRICKET: re.compile(
        r"\b(?:cricket|cricketer|test match|test series|two-test|three-test|four-test|five-test"
        r"|odi|t20|t20i|ipl|ashes|sheffield shield|innings|overs|wicket|wickets|batsman|batter|bowler"
        r"|stumps|not out|century|fifty|hagley oval|bcci|icc|ecb)\b",
        re.IGNORECASE,
    ),
    SportType.F1: re.compile(
        r"\b(?:formula 1|formula one|f1|grand prix|qualifying|pole position|pit stop|pit lane"
        r"|paddock|safety car|chequered flag|fastest lap|constructors"
        r"|verstappen|leclerc|piastri|fia)\b",
        re.IGNORECASE,
    ),
    SportType.FOOTBALL: re.compile(
        r"\b(?:football|soccer|premier league|champions league|nations league|europa league"
        r"|fa cup|la liga|bundesliga|serie a|ligue 1|world cup|uefa|fifa"
        r"|penalty spot|penalty kick|red card|yellow card|offside|halftime|half-time"
        r"|goalkeeper|striker|midfielder|hat-trick)\b",
        re.IGNORECASE,
    ),
}


def infer_sport_from_signals(
    urls: Iterable[str] = (),
    texts: Iterable[str] = (),
) -> Optional[SportType]:
    """Infer sport from authoritative URL paths/domains and strong text signals.

    Returns None when signals are absent or tied so ambiguous items are not dropped.
    """
    # 1. Explicit URL path / domain matches take highest priority
    url_hits: dict[SportType, int] = {s: 0 for s in SportType}
    for url in urls:
        if not url:
            continue
        parsed = urlparse(url.strip())
        target = f"{parsed.netloc}{parsed.path}"
        for sport, pattern in _URL_SPORT_PATTERNS:
            if pattern.search(target):
                url_hits[sport] += 1

    winning_url_sports = [s for s, count in url_hits.items() if count > 0]
    if len(winning_url_sports) == 1:
        return winning_url_sports[0]
    if len(winning_url_sports) > 1:
        best_url_sport, best_url_count = max(url_hits.items(), key=lambda x: x[1])
        tied = [s for s, count in url_hits.items() if count == best_url_count]
        if len(tied) == 1:
            return best_url_sport

    # 2. Text vocabulary scoring
    combined_text = " ".join(t for t in texts if t)
    if not combined_text.strip():
        return None

    scores: dict[SportType, int] = {}
    for sport, pattern in _TEXT_SPORT_PATTERNS.items():
        matches = pattern.findall(combined_text)
        scores[sport] = len(matches)

    best_sport, best_score = max(scores.items(), key=lambda x: x[1])
    if best_score == 0:
        return None

    # Require clear winner (strictly higher than runners-up)
    runners_up = [count for s, count in scores.items() if s != best_sport]
    if best_score > max(runners_up, default=0):
        return best_sport

    return None


def resolve_effective_sport(
    fallback_sport: SportType,
    urls: Iterable[str] = (),
    texts: Iterable[str] = (),
) -> SportType:
    """Return inferred sport when unambiguous, otherwise fallback_sport."""
    inferred = infer_sport_from_signals(urls=urls, texts=texts)
    return inferred if inferred is not None else fallback_sport
