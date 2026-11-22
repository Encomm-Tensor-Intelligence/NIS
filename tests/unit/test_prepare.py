"""Phase: automatic model preparation — gating, stem cleaning, honest UNAVAILABLE."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

from services.backends.prepare import prepare_for_backend, _clean_model_stem


class FakeDB:
    def __init__(self):
        self.store = {}
        self.rows = []

    def get_json(self, k):
        return self.store.get(k)

    def set_json(self, k, v):
        self.store[k] = v

    def query(self, sql, params=()):
        if "artifact_kind='ninfer'" in sql:
            return self.rows
        return []


class FakeLibrary:
    def __init__(self, db):
        self.db = db


class FakeCatalog:
    def __init__(self, results):
        self.results = results

    def search_models(self, query=None, limit=8, **kw):
        return self.results


def test_llama_gguf_needs_no_preparation():
    r = prepare_for_backend("models/x.gguf", "llama.cpp", None, FakeLibrary(FakeDB()), None, FakeDB())
    assert r["status"] == "READY" and r["conversion"] == "none-required"


def test_ninfer_prep_finds_registered_ninfer_artifact():
    db = FakeDB()
    db.rows = [{"id": "n1", "file_name": "TestModel-UD-IQ4_XS-NInfer-v3.ninfer",
                "local_path": "D:/m/TestModel.ninfer", "availability": "available"}]
    lib = FakeLibrary(db)
    r = prepare_for_backend("models/TestModel-IQ4_NL.gguf", "ninfer", None, lib, None, db)
    assert r["status"] == "READY" and r["artifact_id"] == "n1"


def test_ninfer_prep_unavailable_is_honest_when_nothing_found():
    db = FakeDB()
    cat = FakeCatalog([{"repo_id": "someone/UnrelatedModel-GGUF"}])
    r = prepare_for_backend("models/ObscureModel-Q2_K.gguf", "ninfer", None, FakeLibrary(db), cat, db)
    assert r["status"] == "UNAVAILABLE"
    assert "no published" in r["reason"] and "converter" in r["reason"]
    assert r["conversion"] == "unavailable-with-evidence"


def test_ninfer_prep_offers_published_download_when_found():
    db = FakeDB()
    cat = FakeCatalog([{"repo_id": "WaveCut/TestModel-NInfer-v3"}])
    r = prepare_for_backend("models/TestModel-IQ4_NL.gguf", "ninfer", None, FakeLibrary(db), cat, db)
    assert r["status"] == "NEEDS_DOWNLOAD"
    assert r["recommended_repo"] == "WaveCut/TestModel-NInfer-v3"
    # result is cached for reuse
    assert db.get_json(f"prep_cache:ninfer:{_clean_model_stem('TestModel-IQ4_NL.gguf')}")


def test_stem_cleaning_strips_quants_and_shards():
    assert _clean_model_stem("Inkling-2-Mini-IQ4_NL.gguf") == "Inkling-2-Mini"
    assert _clean_model_stem("big-00001-of-00003.gguf") == "big"
    assert _clean_model_stem("Model-UD-Q8_0.gguf") == "Model"
    assert _clean_model_stem("Keep-Name.gguf") == "Keep-Name"
