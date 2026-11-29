"""Hugging Face Hub catalog: official HfApi metadata only, no scraping."""
from __future__ import annotations

import logging
import re
from typing import Any

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError, GatedRepoError

log = logging.getLogger("nis.hub")

GGUF_QUANTS = [
    "F16", "F32", "BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S",
    "Q3_K_M", "Q3_K_S", "Q2_K", "IQ4_XS", "IQ4_NL", "IQ3_XS", "IQ3_S", "IQ2_XS",
    "IQ2_S", "IQ1_S", "MXFP4", "NVFP4",
]
REPO_ID = re.compile(r"^(?:[\w.-]+/)?[\w.-]+$")


def valid_repo_id(repo_id: str) -> bool:
    """`owner/name` or `name`: letters, digits, `_`, `-`, `.` only."""
    return bool(repo_id) and len(repo_id) <= 200 and bool(REPO_ID.match(repo_id)) and ".." not in repo_id


def license_from_tags(tags: list[str] | None) -> str | None:
    """The `license:` / `license_name:` tag a repository declares, if any.

    This is the publisher's own claim, not legal advice; the model card governs.
    """
    for tag in tags or []:
        if tag.startswith("license_name:"):
            return tag.split(":", 1)[1]
    for tag in tags or []:
        if tag.startswith("license:"):
            return tag.split(":", 1)[1]
    return None


class Catalog:
    def __init__(self, token_getter=None):
        # token=None lets the hub library use the user's own login (env var or
        # `huggingface-cli login`). token=False would explicitly disable it and
        # make every gated repository unreachable.
        self._token_getter = token_getter or (lambda: None)
        self._api = HfApi()

    def _token(self) -> str | None:
        return self._token_getter()

    def search_models(self, query: str | None = None, limit: int = 30, sort: str = "downloads",
                      gguf_only: bool = True, author: str | None = None,
                      trending: bool = False) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = dict(limit=limit, sort=sort, direction=-1, token=self._token())
        if author:
            kwargs["author"] = author
        if query:
            kwargs["search"] = query
        if gguf_only:
            kwargs["library"] = "gguf"
        try:
            if trending and not query:
                models = list(self._api.list_models(sort="trendingScore", limit=limit,
                                                    token=self._token(), **({"library": "gguf"} or {})))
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
            tags = [t for t in (getattr(m, "tags", None) or [])][:24]
            out.append({
                "repo_id": m.id,
                "author": m.author,
                "downloads": getattr(m, "downloads", None),
                "likes": getattr(m, "likes", None),
                # Search results no longer carry a "last modified" date (huggingface_hub 0.28:
                # last_modified is None), so the table shows when the repository was published.
                "created_at": str(getattr(m, "created_at", "") or ""),
                "last_modified": str(getattr(m, "last_modified", "") or ""),
                "pipeline_tag": getattr(m, "pipeline_tag", None),
                "gated": getattr(m, "gated", None),
                "license": license_from_tags(tags),
                "tags": tags,
            })
        return out

    def model_detail(self, repo_id: str, revision: str | None = None) -> dict[str, Any]:
        if not valid_repo_id(repo_id):
            return {"error": "invalid repository id", "repo_id": repo_id}
        try:
            info = self._api.model_info(repo_id, revision=revision or "main",
                                        files_metadata=True, token=self._token())
        except GatedRepoError:
            return {"error": "gated: access requires accepting terms + a Hugging Face login "
                             "(huggingface-cli login)", "gated": True, "repo_id": repo_id}
        except RepositoryNotFoundError:
            return {"error": "repository not found (or private without a login)", "repo_id": repo_id}
        except Exception as e:
            return {"error": f"hub request failed: {e}", "repo_id": repo_id}

        siblings = info.siblings or []
        gguf_files, other_files = [], []
        for s in siblings:
            lfs = getattr(s, "lfs", None)
            entry = {
                "name": s.rfilename,
                "size": getattr(s, "size", None),
                "lfs_sha256": lfs.get("sha256") if isinstance(lfs, dict) else None,
            }
            name = s.rfilename.lower()
            if name.endswith(".gguf"):
                entry["quant"] = _quant_from_name(s.rfilename)
                entry["is_split"] = "-of-" in s.rfilename
                gguf_files.append(entry)
            elif name.endswith(".ninfer"):
                other_files.append({**entry, "kind": "ninfer"})
            elif name.endswith(".mmproj") or "mmproj" in name:
                other_files.append({**entry, "kind": "mmproj"})
            elif name.endswith((".json", ".txt", ".md")):
                other_files.append({**entry, "kind": "aux"})
            else:
                other_files.append({**entry, "kind": "file"})
        tags = (getattr(info, "tags", None) or [])[:40]
        return {
            "repo_id": info.id,
            "sha": info.sha,
            "gated": bool(getattr(info, "gated", False)),
            "private": bool(getattr(info, "private", False)),
            "gguf_files": gguf_files,
            "other_files": other_files,
            "tags": tags,
            "license": license_from_tags(tags),
            "total_gguf_bytes": sum(f["size"] or 0 for f in gguf_files),
        }

    def download_url(self, repo_id: str, filename: str, revision: str = "main") -> str:
        # canonical resolve scheme — stable across hub client versions
        from urllib.parse import quote
        return f"https://huggingface.co/{repo_id}/resolve/{quote(revision, safe='')}/{quote(filename)}"


def _quant_from_name(name: str) -> str | None:
    up = name.upper()
    for q in GGUF_QUANTS:
        if q in up:
            return q
    return None
