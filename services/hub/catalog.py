"""Hugging Face Hub catalog: official HfApi metadata only, no scraping."""
from __future__ import annotations

import logging
from typing import Any

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError, GatedRepoError

log = logging.getLogger("nis.hub")

GGUF_QUANTS = [
    "F16", "F32", "BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S",
    "Q3_K_M", "Q3_K_S", "Q2_K", "IQ4_XS", "IQ4_NL", "IQ3_XS", "IQ3_S", "IQ2_XS",
    "IQ2_S", "IQ1_S", "MXFP4", "NVFP4",
]


class Catalog:
    def __init__(self, token_getter=None):
        self._token_getter = token_getter or (lambda: None)
        self._api = HfApi()

    def _token(self) -> str | None:
        return self._token_getter()

    def search_models(self, query: str | None = None, limit: int = 30, sort: str = "downloads",
                      gguf_only: bool = True, author: str | None = None,
                      trending: bool = False) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = dict(limit=limit, sort=sort, direction=-1, token=self._token() or False)
        if author:
            kwargs["author"] = author
        if query:
            kwargs["search"] = query
        if gguf_only:
            kwargs["library"] = "gguf"
        try:
            if trending and not query:
                models = list(self._api.list_models(sort="trendingScore", limit=limit,
                                                    token=self._token() or False, **({"library": "gguf"} or {})))
            else:
                try:
                    models = list(self._api.list_models(**kwargs))
                except TypeError:
                    # older/newer hub API without `library` kwarg
                    kwargs.pop("library", None)
                    models = list(self._api.list_models(**kwargs))
        except Exception as e:
            log.warning("HF search failed: %s", e)
            return [{"error": str(e)}]
        out = []
        for m in models:
            out.append({
                "repo_id": m.id,
                "author": m.author,
                "downloads": getattr(m, "downloads", None),
                "likes": getattr(m, "likes", None),
                "last_modified": str(getattr(m, "last_modified", "") or ""),
                "pipeline_tag": getattr(m, "pipeline_tag", None),
                "gated": getattr(m, "gated", None),
                "tags": [t for t in (getattr(m, "tags", None) or [])][:24],
            })
        return out

    def model_detail(self, repo_id: str, revision: str | None = None) -> dict[str, Any]:
        try:
            info = self._api.model_info(repo_id, revision=revision or "main",
                                        files_metadata=True, token=self._token() or False)
        except GatedRepoError:
            return {"error": "gated: access requires accepting terms + token", "gated": True, "repo_id": repo_id}
        except RepositoryNotFoundError:
            return {"error": "repository not found", "repo_id": repo_id}
        except Exception as e:
            return {"error": f"hub request failed: {e}", "repo_id": repo_id}

        siblings = info.siblings or []
        gguf_files, other_files = [], []
        for s in siblings:
            entry = {
                "name": s.rfilename,
                "size": getattr(s, "size", None),
                "lfs_sha256": (getattr(s, "lfs", None) or {}).get("sha256") if getattr(s, "lfs", None) else None,
            }
            if s.rfilename.lower().endswith(".gguf"):
                entry["quant"] = _quant_from_name(s.rfilename)
                entry["is_split"] = "-of-" in s.rfilename
                gguf_files.append(entry)
            elif s.rfilename.lower().endswith(".ninfer"):
                other_files.append({**entry, "kind": "ninfer"})
            elif s.rfilename.lower().endswith((".mmproj",)) or "mmproj" in s.rfilename.lower():
                other_files.append({**entry, "kind": "mmproj"})
            elif s.rfilename.lower().endswith((".json", ".txt", ".md")):
                other_files.append({**entry, "kind": "aux"})
            else:
                other_files.append({**entry, "kind": "file"})
        return {
            "repo_id": info.id,
            "sha": info.sha,
            "gated": bool(getattr(info, "gated", False)),
            "private": bool(getattr(info, "private", False)),
            "gguf_files": gguf_files,
            "other_files": other_files,
            "tags": (getattr(info, "tags", None) or [])[:40],
            "total_gguf_bytes": sum(f["size"] or 0 for f in gguf_files),
        }

    def download_url(self, repo_id: str, filename: str, revision: str = "main") -> str:
        # canonical resolve scheme — stable across hub client versions
        return f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"


def _quant_from_name(name: str) -> str | None:
    up = name.upper()
    for q in GGUF_QUANTS:
        if q in up:
            return q
    return None
