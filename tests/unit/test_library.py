"""Phase: Model Library Manager — CPU-only tests (scanner, zero-copy, dedupe,
availability, persistence, shards, unicode/space paths, loop protection)."""
import os
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from services.control.db import DB
from services.hub.library import ModelLibrary
from test_gguf import _make_minimal_gguf


@pytest.fixture()
def lib(tmp_path):
    db = DB(tmp_path / "lib.sqlite3")
    return ModelLibrary(db), db, tmp_path


def _gguf_with_meta(path: Path, arch="llama", name="TestModel"):
    _make_minimal_gguf(path, {
        "general.architecture": arch,
        f"{arch}.block_count": 4,
        f"{arch}.context_length": 2048,
        f"{arch}.expert_count": 8,
        f"{arch}.expert_used_count": 2,
        "general.name": name,
        "general.size_label": "1B",
    })


def test_register_and_scan_discovers_gguf(lib):
    lib_, db, tmp = lib
    mdir = tmp / "D--AI-Models"; mdir.mkdir()
    _gguf_with_meta(mdir / "model-a.gguf")
    f = lib_.add_folder(str(mdir))
    r = lib_.scan_folder(f["id"])
    assert r["status"] == "done" and r["discovered"] == 1
    rows = db.query("SELECT * FROM model_artifacts")
    assert rows[0]["arch"] == "llama" and rows[0]["is_moe"] == 1
    assert rows[0]["source"] == "discovered"
    assert rows[0]["availability"] == "available"


def test_zero_copy_files_never_modified(lib):
    lib_, db, tmp = lib
    mdir = tmp / "models"; mdir.mkdir()
    p = mdir / "m.gguf"
    _gguf_with_meta(p)
    before = p.read_bytes(), p.stat().st_mtime_ns
    f = lib_.add_folder(str(mdir))
    lib_.scan_folder(f["id"])
    after = p.read_bytes(), p.stat().st_mtime_ns
    assert before == after  # read-only scan


def test_recursive_and_non_recursive(lib):
    lib_, db, tmp = lib
    mdir = tmp / "root"; (mdir / "sub").mkdir(parents=True)
    _gguf_with_meta(mdir / "top.gguf")
    _gguf_with_meta(mdir / "sub" / "nested.gguf")
    f = lib_.add_folder(str(mdir), recursive=True)
    lib_.scan_folder(f["id"])
    assert db.query("SELECT count(*) c FROM model_artifacts")[0]["c"] == 2
    # non-recursive: only top-level
    f2 = lib_.add_folder(str(tmp / "root2") if (tmp / "root2").exists() else str(mdir) + "2", recursive=False) \
        if False else None
    db.exec("UPDATE model_folders SET recursive=0 WHERE id=?", (f["id"],))
    db.exec("DELETE FROM model_artifacts")
    lib_.scan_folder(f["id"])
    assert db.query("SELECT count(*) c FROM model_artifacts")[0]["c"] == 1


def test_unicode_and_space_paths(lib):
    lib_, db, tmp = lib
    mdir = tmp / "Mine Mødels – тест モデル"; mdir.mkdir()
    _gguf_with_meta(mdir / "weird name (1) – 测试.gguf")
    f = lib_.add_folder(str(mdir))
    r = lib_.scan_folder(f["id"])
    assert r["discovered"] == 1
    row = db.query("SELECT local_path FROM model_artifacts")[0]
    assert "тест" in row["local_path"] and "weird name (1)" in row["local_path"]


def test_dedupe_rescan_no_duplicates(lib):
    lib_, db, tmp = lib
    mdir = tmp / "m"; mdir.mkdir()
    _gguf_with_meta(mdir / "a.gguf")
    f = lib_.add_folder(str(mdir))
    lib_.scan_folder(f["id"])
    lib_.scan_folder(f["id"])  # rescan
    assert db.query("SELECT count(*) c FROM model_artifacts")[0]["c"] == 1


def test_shard_grouping_registers_first_shard(lib):
    lib_, db, tmp = lib
    mdir = tmp / "sh"; mdir.mkdir()
    base = "big-0000"
    for i in (1, 2, 3):
        p = mdir / f"{base}-{i:05d}-of-00003.gguf"
        p.write_bytes(b"GGUF" + (3).to_bytes(4, "little") + (0).to_bytes(8, "little") + (0).to_bytes(8, "little"))
    first = mdir / f"{base}-00001-of-00003.gguf"
    _gguf_with_meta(first)  # first shard carries metadata
    f = lib_.add_folder(str(mdir))
    lib_.scan_folder(f["id"])
    rows = db.query("SELECT * FROM model_artifacts")
    assert len(rows) == 1  # grouped as ONE artifact
    assert rows[0]["local_path"].endswith("-00001-of-00003.gguf")
    import json
    assert json.loads(rows[0]["notes"])["shard_count"] == 3


def test_corrupt_metadata_does_not_crash_scan(lib):
    lib_, db, tmp = lib
    mdir = tmp / "x"; mdir.mkdir()
    (mdir / "broken.gguf").write_bytes(b"JUNK" * 16)
    _gguf_with_meta(mdir / "good.gguf")
    f = lib_.add_folder(str(mdir))
    r = lib_.scan_folder(f["id"])
    assert r["discovered"] == 2  # both registered; broken marked metadata-error
    rows = {r2["file_name"]: r2 for r2 in db.query("SELECT * FROM model_artifacts")}
    assert rows["broken.gguf"]["scan_status"] == "metadata-error"
    assert rows["good.gguf"]["scan_status"] == "ok"


def test_availability_missing_then_back(lib):
    lib_, db, tmp = lib
    mdir = tmp / "av"; mdir.mkdir()
    p = mdir / "x.gguf"
    _gguf_with_meta(p)
    f = lib_.add_folder(str(mdir))
    lib_.scan_folder(f["id"])
    p.unlink()
    assert lib_.refresh_availability() == 1
    assert db.query("SELECT availability FROM model_artifacts")[0]["availability"] == "missing"
    p.write_bytes(b"GGUF")  # reappear (content changed — identity is path+hash where needed)
    assert lib_.refresh_availability() == 1
    assert db.query("SELECT availability FROM model_artifacts")[0]["availability"] == "available"


def test_remove_folder_keeps_files_and_records(lib):
    lib_, db, tmp = lib
    mdir = tmp / "rm"; mdir.mkdir()
    p = mdir / "keep.gguf"
    _gguf_with_meta(p)
    f = lib_.add_folder(str(mdir))
    lib_.scan_folder(f["id"])
    out = lib_.remove_folder(f["id"])
    assert p.is_file()  # files never touched
    assert db.query("SELECT count(*) c FROM model_artifacts")[0]["c"] == 1  # records kept
    assert db.query("SELECT count(*) c FROM model_folders")[0]["c"] == 0


def test_persistence_across_restart(tmp_path):
    dbfile = tmp_path / "persist.sqlite3"
    mdir = tmp_path / "pm"; mdir.mkdir()
    _gguf_with_meta(mdir / "p.gguf")
    lib1 = ModelLibrary(DB(dbfile))
    f = lib1.add_folder(str(mdir))
    lib1.scan_folder(f["id"])
    # "restart": brand-new instances on the same DB file
    lib2 = ModelLibrary(DB(dbfile))
    folders = lib2.list_folders()
    assert len(folders) == 1 and folders[0]["path"] == str(mdir.resolve())
    assert lib2.db.query("SELECT count(*) c FROM model_artifacts")[0]["c"] == 1


def test_inaccessible_folder_reported(lib):
    lib_, db, tmp = lib
    f = lib_.add_folder(str(tmp / "does-not-exist-xyz")) if False else None
    with pytest.raises(ValueError):
        lib_.add_folder(str(tmp / "does-not-exist-xyz"))
    # drive-style disappearance after registration:
    mdir = tmp / "gone"; mdir.mkdir()
    _gguf_with_meta(mdir / "y.gguf")
    f = lib_.add_folder(str(mdir))
    shutil.rmtree(mdir)
    r = lib_.scan_folder(f["id"])
    assert r["status"] == "inaccessible"


def test_cancel_scan(tmp_path):
    db = DB(tmp_path / "c.sqlite3")
    lib = ModelLibrary(db)
    mdir = tmp_path / "cx"; mdir.mkdir()
    for i in range(50):
        _gguf_with_meta(mdir / f"f{i}.gguf")
    f = lib.add_folder(str(mdir))
    # deterministic cancel: the progress callback fires per discovered file and
    # requests cancellation after the first — the scan must honor it promptly
    def cb(e):
        lib.cancel_scan(f["id"])
    r = lib.scan_folder(f["id"], progress_cb=cb)
    assert r["status"] == "canceled"


def test_ninfer_artifacts_discovered(lib):
    lib_, db, tmp = lib
    mdir = tmp / "n"; mdir.mkdir()
    (mdir / "Some-Model-NInfer-v3.ninfer").write_bytes(b"\x00" * 64)
    f = lib_.add_folder(str(mdir))
    lib_.scan_folder(f["id"])
    row = db.query("SELECT * FROM model_artifacts")[0]
    assert row["artifact_kind"] == "ninfer"
