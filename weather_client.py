"""
Client for the National Weather Service API (api.weather.gov).

Harvests unstructured weather data (alerts and narrative forecasts)
and normalizes them into document records for vector embedding and retrieval.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

import requests

logger = logging.getLogger("weather-client")

_BASE_URL = "https://api.weather.gov"
_USER_AGENT = "(WeatherIntelligenceApp/1.0, contact@example.com)"
_DEFAULT_TIMEOUT = 15

# Known location coordinates map (city/state -> (lat, lon, state_code))
CITY_COORDINATES: dict[str, tuple[float, float, str]] = {
    "CHICAGO, IL": (41.8781, -87.6298, "IL"),
    "CHICAGO": (41.8781, -87.6298, "IL"),
    "AUSTIN, TX": (30.2672, -97.7431, "TX"),
    "AUSTIN": (30.2672, -97.7431, "TX"),
    "MIAMI, FL": (25.7617, -80.1918, "FL"),
    "MIAMI": (25.7617, -80.1918, "FL"),
    "SEATTLE, WA": (47.6062, -122.3321, "WA"),
    "SEATTLE": (47.6062, -122.3321, "WA"),
    "NEW YORK, NY": (40.7128, -74.0060, "NY"),
    "NEW YORK": (40.7128, -74.0060, "NY"),
    "LOS ANGELES, CA": (34.0522, -118.2437, "CA"),
    "LOS ANGELES": (34.0522, -118.2437, "CA"),
    "DENVER, CO": (39.7392, -104.9903, "CO"),
    "DENVER": (39.7392, -104.9903, "CO"),
    "DALLAS, TX": (32.7767, -96.7970, "TX"),
    "DALLAS": (32.7767, -96.7970, "TX"),
    "ATLANTA, GA": (33.7490, -84.3880, "GA"),
    "ATLANTA": (33.7490, -84.3880, "GA"),
    "BOSTON, MA": (42.3601, -71.0589, "MA"),
    "BOSTON": (42.3601, -71.0589, "MA"),
    "SAN FRANCISCO, CA": (37.7749, -122.4194, "CA"),
    "SAN FRANCISCO": (37.7749, -122.4194, "CA"),
    "HOUSTON, TX": (29.7604, -95.3698, "TX"),
    "HOUSTON": (29.7604, -95.3698, "TX"),
    "PHOENIX, AZ": (33.4484, -112.0740, "AZ"),
    "PHOENIX": (33.4484, -112.0740, "AZ"),
}


class WeatherClient:
    """Client for fetching unstructured text from the NWS API."""

    def __init__(self, base_url: str = _BASE_URL, timeout: int = _DEFAULT_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": _USER_AGENT,
                "Accept": "application/geo+json, application/json",
            }
        )

    def _get(self, url_or_path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = url_or_path if url_or_path.startswith("http") else f"{self.base_url}{url_or_path}"
        resp = self.session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def resolve_location(self, location_str: str) -> tuple[float, float, str, str]:
        """
        Resolve location string into (lat, lon, location_name, state_code).
        Supports predefined cities or "lat,lon" strings.
        """
        cleaned = location_str.strip().upper()
        if cleaned in CITY_COORDINATES:
            lat, lon, state = CITY_COORDINATES[cleaned]
            return lat, lon, location_str.strip(), state

        # Check if lat,lon format
        match = re.match(r"^([+-]?\d+\.?\d*),\s*([+-]?\d+\.?\d*)$", location_str.strip())
        if match:
            lat, lon = float(match.group(1)), float(match.group(2))
            return lat, lon, f"{lat:.4f},{lon:.4f}", ""

        # Default fallback to Chicago if unknown string
        logger.warning(f"Unknown location string {location_str!r}, defaulting to Chicago, IL")
        return 41.8781, -87.6298, "Chicago, IL", "IL"

    def get_point_metadata(self, lat: float, lon: float) -> dict[str, Any]:
        """Fetch gridpoint metadata from GET /points/{lat},{lon}."""
        return self._get(f"/points/{lat:.4f},{lon:.4f}")

    def get_forecast(self, forecast_url: str) -> list[dict[str, Any]]:
        """Fetch multi-day forecast periods from NWS forecast endpoint."""
        try:
            data = self._get(forecast_url)
            return data.get("properties", {}).get("periods", [])
        except Exception as e:
            logger.error(f"Error fetching forecast from {forecast_url}: {e}")
            return []

    def get_active_alerts(
        self, lat: float | None = None, lon: float | None = None, state: str | None = None
    ) -> list[dict[str, Any]]:
        """Fetch active alerts by point or area/state."""
        params: dict[str, Any] = {}
        if lat is not None and lon is not None:
            params["point"] = f"{lat:.4f},{lon:.4f}"
        elif state:
            params["area"] = state

        try:
            data = self._get("/alerts/active", params=params if params else None)
            return data.get("features", [])
        except Exception as e:
            logger.error(f"Error fetching alerts: {e}")
            return []

    def fetch_weather_documents(
        self, locations: list[str] | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """
        Harvest weather text (alerts + narrative forecasts) for specified locations
        and normalize them into document records.
        """
        target_locations = locations or ["Chicago, IL", "Austin, TX", "Miami, FL", "Seattle, WA"]
        documents: list[dict[str, Any]] = []
        now_iso = datetime.now(timezone.utc).isoformat()

        for loc_str in target_locations:
            if len(documents) >= limit:
                break

            lat, lon, loc_name, state_code = self.resolve_location(loc_str)

            # 1. Fetch Alerts for this point/state
            alerts = self.get_active_alerts(lat=lat, lon=lon, state=state_code)
            for alert in alerts:
                if len(documents) >= limit:
                    break

                props = alert.get("properties", {})
                alert_id = alert.get("id") or props.get("id")
                event = props.get("event") or "Weather Alert"
                headline = props.get("headline") or event

                desc = props.get("description", "").strip()
                inst = props.get("instruction", "").strip()

                parts = []
                if desc:
                    parts.append(desc)
                if inst:
                    parts.append(f"INSTRUCTIONS: {inst}")

                narrative_text = "\n\n".join(parts)
                if not narrative_text:
                    continue

                sent_time = props.get("sent", "")
                raw_key = f"{loc_name}_{event}_{sent_time}"
                hash_key = hashlib.md5(raw_key.encode("utf-8")).hexdigest()
                doc_id = alert_id or f"alert_{hash_key}"
                issued_at = props.get("sent") or props.get("effective") or now_iso

                documents.append(
                    {
                        "id": doc_id,
                        "location": loc_name,
                        "source_type": "alert",
                        "headline": headline,
                        "narrative_text": narrative_text,
                        "issued_at": issued_at,
                        "payload": alert,
                        "synced_at": now_iso,
                    }
                )

            # 2. Fetch Multi-Day Forecast for this point
            try:
                point_meta = self.get_point_metadata(lat, lon)
                forecast_url = point_meta.get("properties", {}).get("forecast")
                if forecast_url:
                    periods = self.get_forecast(forecast_url)
                    for period in periods:
                        if len(documents) >= limit:
                            break

                        detailed_forecast = period.get("detailedForecast", "").strip()
                        if not detailed_forecast:
                            continue

                        period_name = period.get("name", "Forecast Period")
                        short_forecast = period.get("shortForecast", "")
                        headline = f"{period_name}: {short_forecast}" if short_forecast else period_name
                        period_num = period.get("number", 0)

                        raw_key = f"{loc_name}_{period_num}_{period_name}_{detailed_forecast}"
                        hash_key = hashlib.md5(raw_key.encode("utf-8")).hexdigest()
                        doc_id = f"forecast_{hash_key}"

                        documents.append(
                            {
                                "id": doc_id,
                                "location": loc_name,
                                "source_type": "forecast",
                                "headline": headline,
                                "narrative_text": detailed_forecast,
                                "issued_at": now_iso,
                                "payload": period,
                                "synced_at": now_iso,
                            }
                        )
            except Exception as e:
                logger.error(f"Error resolving gridpoint forecast for {loc_str}: {e}")

        # If no alerts/forecasts were found for specific locations (e.g. rate limit or offline),
        # pull general active alerts to guarantee data
        if not documents:
            logger.info("No specific documents fetched; fetching top national active alerts fallback.")
            all_alerts = self.get_active_alerts()
            for alert in all_alerts[:limit]:
                props = alert.get("properties", {})
                alert_id = alert.get("id") or props.get("id")
                event = props.get("event") or "Weather Alert"
                headline = props.get("headline") or event
                area = props.get("areaDesc") or "US National"

                desc = props.get("description", "").strip()
                inst = props.get("instruction", "").strip()
                parts = [p for p in (desc, inst) if p]
                narrative_text = "\n\n".join(parts) if parts else headline

                sent_time = props.get("sent", "")
                raw_key = f"{event}_{sent_time}"
                hash_key = hashlib.md5(raw_key.encode("utf-8")).hexdigest()
                doc_id = alert_id or f"alert_fallback_{hash_key}"

                documents.append(
                    {
                        "id": doc_id,
                        "location": area,
                        "source_type": "alert",
                        "headline": headline,
                        "narrative_text": narrative_text,
                        "issued_at": props.get("sent") or now_iso,
                        "payload": alert,
                        "synced_at": now_iso,
                    }
                )

        return documents[:limit]
