#!/usr/bin/env python3
"""Compare packed backend signatures with standalone converter signatures."""
import ctypes as C
import hashlib
from pathlib import Path
import struct
import sys

path = Path(sys.argv[1]).resolve()
lib = C.CDLL(str(path if path.is_file() else path / 'lib/libScorpiDxbcToDxil.dylib'))
convert = lib.ScorpiCreateDxilBinary
convert.argtypes = [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t,
                   C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.c_void_p, C.c_size_t]
lib.ScorpiFreeDxilBinary.argtypes = [C.c_void_p]
words = [0x50, 0, 0x03000862, 0x001010f2, 1, 0x03000065, 0x001020f2, 0,
         0x08000036, 0x001020f2, 0, 0x00004002, 0, 0, 0, 0,
         0x05000036, 0x00102012, 0, 0x0010100a, 1, 0x0100003e]
words[1] = len(words)
code = struct.pack('<%dI' % len(words), *words)

def metadata(version, component=3, flags=0):
    size = 20 if version == 1 else 24
    def entry(register):
        if version == 1:
            return struct.pack('<IIBB2xII', 0, register, 15, 0, component, 0)
        return struct.pack('<6I', 0, register, 15, 0, component, 0)
    return struct.pack('<10I', version, flags, size, 1, 1, 0, 40, 40 + size, 0, 0) + entry(1) + entry(0)

def run(blob, fail=False, shader=code):
    blob = bytes(blob)
    p, n, error = C.c_void_p(), C.c_size_t(), C.create_string_buffer(2048)
    rc = convert(shader, len(shader), blob, len(blob), C.byref(p), C.byref(n), error, len(error))
    if fail:
        assert rc != 0 and not p.value and not n.value, (rc, error.value)
        return
    assert rc == 0 and p.value and n.value, (rc, error.value)
    try:
        return C.string_at(p, n.value)
    finally:
        lib.ScorpiFreeDxilBinary(p)

for component in [1, 2, 3]:
    reference = run(metadata(2, component))
    assert run(metadata(1, component)) == reference
    # Register-linkage is backend policy, not a DXBC conversion flag.
    assert run(metadata(1, component, 16)) == reference
    # Existing DXIL must continue to bypass legacy metadata interpretation.
    assert run(metadata(1, component), shader=reference) == reference
    print('component', component, hashlib.sha256(reference).hexdigest())

for version in [1, 2]:
    good = metadata(version)
    for index, value in [(0, 99), (1, 32), (2, 21), (6, len(good)), (7, 0xffffffff)]:
        bad = bytearray(good)
        struct.pack_into('<I', bad, index * 4, value)
        run(bad, fail=True)
    run(good[:-1], fail=True)
run(metadata(2, flags=16), fail=True)
print('Backend signature ABI compatibility and malformed-input checks passed')
