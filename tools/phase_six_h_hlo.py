"""Read the Phase 6G XPlane HLO inventory and join select fusions to GPU timings."""
from collections import defaultdict
import csv
import mmap

from google.protobuf.internal.decoder import _DecodeVarint as varint


def fields(data):
    """Walk the wire fields used by the archived XPlane and HLO protos."""
    pos = 0
    while pos < len(data):
        tag, pos = varint(data, pos)
        wire = tag & 7
        if wire == 0:
            value, pos = varint(data, pos)
        else:
            if wire == 2:
                size, pos = varint(data, pos)
            elif wire in (1, 5):
                size = 8 if wire == 1 else 4
            else:
                raise ValueError(f"Unsupported protobuf wire type {wire}")
            if pos + size > len(data):
                raise ValueError("Truncated field")
            value = data[pos:pos + size]
            pos += size
        yield tag >> 3, value


def modules(data):
    """Extract large HLO modules from the first (metadata) plane of this export."""
    plane = next(v for k, v in fields(data) if k == 1)
    for key, entry in fields(plane):
        if key != 4 or len(entry) < 50_000:
            continue
        metadata = dict(fields(entry))[2]
        name = bytes(dict(fields(metadata))[2]).decode()
        for tag, stat in fields(metadata):
            if tag == 5 and len(stat) > 50_000:
                module = dict(fields(dict(fields(stat))[6]))[1]
                if len(module) >= 100_000:
                    yield name, module


def dimensions(shape):
    """Decode packed dimensions, keeping tuple outputs distinct from scalars."""
    if shape[2] == 13:
        return "tuple"
    data = shape.get(3, b"")
    pos, dims = 0, []
    while pos < len(data):
        dim, pos = varint(data, pos)
        dims.append(dim)
    return "x".join(map(str, dims)) or "scalar"


def stack(frames, index):
    """Follow the HLO stack frame index to the originating Python sites."""
    while index:
        frame = dict(fields(frames[4][index - 1]))
        location = dict(fields(frames[3][frame[1] - 1]))
        yield bytes(frames[2][location[2] - 1]).decode() + ":" + str(location.get(3))
        index = frame.get(2)


def inventory(data, writer):
    """Index select fusions and export static copy shapes including unused paths."""
    index = defaultdict(dict)
    for name, module in modules(data):
        frames = defaultdict(list)
        for tag, value in fields(module):
            if tag == 17:
                for key, item in fields(value):
                    frames[key].append(item)
        for tag, computation in fields(module):
            if tag != 3:
                continue
            for field, instruction in fields(computation):
                if field != 2:
                    continue
                info = dict(fields(instruction))
                op = bytes(info[1]).decode().replace(".", "_")
                if info[2] != b"copy" and not (info[2] == b"fusion" and "select" in op):
                    continue
                shape = dict(fields(info[3]))
                source = dict(fields(info.get(7, b""))).get(15)
                record = shape[2], dimensions(shape), "/".join(stack(frames, source))
                writer.writerow((name, op, *record))
                if info[2] == b"fusion":
                    index[name][op] = record
    return index


def program_id(name):
    """Order candidate modules by compilation ID for the control-first sweep."""
    return int(name.rsplit("(", 1)[1].rstrip(")"))


def join(index, rows, writer):
    """Require full observed name coverage and retain all ambiguous candidates."""
    groups = defaultdict(list)
    for row in rows:
        if row["size"] == "0" and row["stage"] not in ("outside", "unmatched"):
            groups[row["stage"], row["module"]].append(row)
    for (stage, module), ops in groups.items():
        candidates = sorted((name for name, kernels in index.items()
                             if name.startswith(module + "(")
                             and all(row["op"] in kernels for row in ops)), key=program_id)
        if not candidates:
            raise ValueError(f"No complete module match for {stage}")
        for row in ops:
            writer.writerow((stage, row["op"], row["ms"], "|".join(candidates),
                             *index[candidates[0]][row["op"]]))


def export(data, output):
    """Both captures share one worker, whose control XPlane includes all builds."""
    path, = (data / "traces/profile-control").rglob("*.xplane.pb")
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        with (output / "inventory.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow("module op dtype shape stack".split())
            index = inventory(memoryview(buf), writer)
    for case in ("control", "grouped"):
        with (output / f"{case}.csv").open() as source, (output / f"{case}-select.csv").open("w", newline="") as dest:
            writer = csv.writer(dest)
            writer.writerow("stage op ms candidates dtype shape stack".split())
            join(index, csv.DictReader(source), writer)
