"""Offline control using the upstream gguf-py reader (pip install gguf==0.19.0)."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from gguf import GGUFReader, GGML_QUANT_SIZES
from services.models.gguf import expert_memory_split, read_metadata


def audit(path):
    reader = GGUFReader(path, mode="r")
    fields = reader.fields
    arch = fields["general.architecture"].contents()
    experts = fields[f"{arch}.expert_count"].contents()
    tensors = sorted(reader.tensors, key=lambda t: t.data_offset)
    groups = Counter()
    types = Counter()
    families = Counter()
    cursor = reader.data_offset
    model = read_metadata(path)
    split = expert_memory_split(model)
    for tensor in tensors:
        dims = list(map(int, tensor.shape))
        block, size = GGML_QUANT_SIZES[tensor.tensor_type]
        if dims[0] % block:
            raise ValueError(f"partial quantization block in {tensor.name}")
        payload = math.prod(dims) // block * size
        routed = len(dims) == 3 and dims[2] == experts
        if routed != ("_exps." in tensor.name):
            raise ValueError(f"ambiguous expert axis in {tensor.name}")
        if tensor.data_offset != cursor or tensor.n_bytes != payload:
            raise ValueError(f"offset or byte-size mismatch in {tensor.name}")
        aligned = (payload + reader.alignment - 1) // reader.alignment * reader.alignment
        product = model.tensors[tensor.name]
        if (product.stored_bytes, product.offset, product.dims) != (aligned, cursor - reader.data_offset, dims):
            raise ValueError(f"product metadata differs for {tensor.name}")
        cursor += aligned
        groups["routed" if routed else "other"] += payload
        types[tensor.tensor_type.name] += 1
        if routed:
            families[tensor.name.split(".")[2]] += 1
    if (cursor != path.stat().st_size or len(tensors) != len(model.tensors)
            or (groups["routed"], groups["other"]) != (split["expert_bytes_est"], split["non_expert_bytes_est"])):
        raise ValueError("independent and application totals differ")
    with path.open("rb") as stream:
        header_hash = hashlib.sha256(stream.read(reader.data_offset)).hexdigest()
    return dict(artifact=path.name, reader="gguf-py 0.19.0", architecture=arch, experts=experts,
                used=fields[f"{arch}.expert_used_count"].contents(), tensors=len(tensors),
                by_type=dict(types), routed_families=dict(families), payload_bytes=dict(groups),
                file_bytes=cursor, aligned_header_bytes=reader.data_offset, alignment=reader.alignment,
                aligned_header_sha256=header_hash,
                intertensor_and_tail_padding_bytes=cursor-reader.data_offset-sum(groups.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    print(json.dumps(audit(parser.parse_args().model), indent=2))
