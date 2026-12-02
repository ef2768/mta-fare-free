"""Thin cached client for data.ny.gov (Socrata) downloads into data/raw/."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

BASE_URL = "https://data.ny.gov"


class SocrataDownloadError(RuntimeError):
    """Raised when a source query cannot be downloaded."""


class CachedSocrataClient:
    """HTTP client that persists query payloads under cache_dir (usually RAW_DIR)."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        timeout: float = 120.0,
        retries: int = 3,
    ) -> None:
        headers = {"User-Agent": "mta-fare-free-analysis/1.0"}
        # Optional app token lowers rate limits when rebuilding raw downloads.
        if token := os.getenv("SOCRATA_APP_TOKEN"):
            headers["X-App-Token"] = token
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.retries = retries
        self.client = httpx.Client(
            headers=headers,
            timeout=httpx.Timeout(timeout),
            follow_redirects=True,
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "CachedSocrataClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def metadata(self, dataset_id: str, *, refresh: bool = False) -> dict[str, Any]:
        """Fetch and cache dataset metadata JSON for inventory/docs."""
        cache_path = self.cache_dir / f"{dataset_id}_metadata.json"
        if cache_path.exists() and not refresh:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        payload = self._get_json(f"{BASE_URL}/api/views/{dataset_id}", {})
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    def query(
        self,
        dataset_id: str,
        *,
        params: dict[str, Any],
        cache_name: str,
        refresh: bool = False,
        page_size: int = 50_000,
    ) -> list[dict[str, Any]]:
        """Paginated SoQL download with on-disk cache keyed by params hash."""
        # Cache key = logical name + hash of SoQL params (not page offsets).
        signature = hashlib.sha256(
            json.dumps(params, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        cache_path = self.cache_dir / f"{cache_name}_{signature}.json"
        if cache_path.exists() and not refresh:
            return json.loads(cache_path.read_text(encoding="utf-8"))

        # Page until a short page; writes one combined JSON file at the end.
        rows: list[dict[str, Any]] = []
        offset = 0
        while True:
            page_params = {**params, "$limit": page_size, "$offset": offset}
            page = self._get_json(
                f"{BASE_URL}/resource/{dataset_id}.json", page_params
            )
            if not isinstance(page, list):
                raise SocrataDownloadError(
                    f"Expected row list from {dataset_id}, received {type(page)}"
                )
            rows.extend(page)
            if len(page) < page_size:
                break
            offset += page_size

        cache_path.write_text(json.dumps(rows), encoding="utf-8")
        return rows

    def _get_json(self, url: str, params: dict[str, Any]) -> Any:
        """GET JSON with exponential backoff on transient failures."""
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                response = self.client.get(url, params=params)
                response.raise_for_status()
                return response.json()
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                if attempt + 1 < self.retries:
                    time.sleep(2**attempt)
        raise SocrataDownloadError(f"Download failed for {url}: {last_error}")
