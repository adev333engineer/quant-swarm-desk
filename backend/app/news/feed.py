from __future__ import annotations

import time
import xml.etree.ElementTree as ET
import httpx

from app.models import NewsHeadline


HIGH_IMPACT_KEYWORDS = [
    "fomc", "fed rate", "cpi", "inflation", "sec lawsuit", "hack",
    "exploit", "emergency", "bankruptcy", "halt", "liquidation cascade",
    "powell", "rate decision", "tariff",
]

MEDIUM_IMPACT_KEYWORDS = [
    "etf", "earnings", "whale", "upgrade", "partnership", "treasury", "payroll",
]

RSS_SOURCES = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
]


class NewsMonitor:
    """Monitors live RSS market headlines or replay-safe calm/event tape."""

    def __init__(self) -> None:
        self.headlines: list[NewsHeadline] = []
        self._last_fetch: float = 0.0

    def classify_headline(self, title: str, timestamp: int) -> NewsHeadline:
        low = title.lower()
        impact = "LOW"
        if any(k in low for k in HIGH_IMPACT_KEYWORDS):
            impact = "HIGH"
        elif any(k in low for k in MEDIUM_IMPACT_KEYWORDS):
            impact = "MEDIUM"

        sentiment = "NEUTRAL"
        if any(w in low for w in ("surge", "rally", "approval", "inflow", "bull", "record high")):
            sentiment = "BULLISH"
        elif any(w in low for w in ("crash", "hack", "lawsuit", "plunge", "ban", "outflow", "drop")):
            sentiment = "BEARISH"

        return NewsHeadline(
            timestamp=timestamp,
            title=title[:140],
            impact=impact,
            sentiment=sentiment,
        )

    async def refresh_live(self) -> list[NewsHeadline]:
        now = time.time()
        if now - self._last_fetch < 90.0 and self.headlines:
            return self.headlines
        self._last_fetch = now
        collected: list[NewsHeadline] = []
        async with httpx.AsyncClient(timeout=5.0) as client:
            for url in RSS_SOURCES:
                try:
                    resp = await client.get(url)
                    if resp.status_code != 200:
                        continue
                    root = ET.fromstring(resp.text)
                    for item in root.findall(".//item")[:5]:
                        title_el = item.find("title")
                        if title_el is not None and title_el.text:
                            collected.append(self.classify_headline(title_el.text.strip(), int(now)))
                except Exception:
                    continue
        if collected:
            self.headlines = collected[:10]
        return self.headlines
