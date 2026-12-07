#!/usr/bin/env python3
"""Fold finite unsigned counting loops without rewriting other shaders."""
import ctypes as C
from pathlib import Path
import subprocess
import sys
import tempfile

build = Path(sys.argv[1]).resolve()
library = C.CDLL(str(build / 'lib/libScorpiDxbcToDxil.dylib'))
convert = library.ScorpiCreateDxilBinaryFile
convert.argtypes = [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t,
    C.c_char_p, C.c_void_p, C.c_size_t]
convert.restype = C.c_int
lower = library.ScorpiLowerTypedBufferViewsWithSamplingPolicy
lower.argtypes = [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t,
    C.c_uint32, C.c_uint32, C.c_uint32, C.c_void_p, C.c_size_t,
    C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.c_void_p, C.c_size_t]
lower.restype = C.c_int
library.ScorpiFreeDxilBinary.argtypes = [C.c_void_p]
dxc = build / 'bin/dxc'
if not dxc.exists():
    dxc = build / 'bin/dxc-3.7'
scratch = Path('/tmp/scorpi-tmp')
scratch.mkdir(parents=True, exist_ok=True)
fixtures = Path(__file__).resolve().parent / 'fixtures'
assert len(list(fixtures.glob('*.dxbc'))) == 10

with tempfile.TemporaryDirectory(prefix='counted-loops-', dir=scratch) as temporary:
    directory = Path(temporary)
    for fixture in sorted(fixtures.glob('*.dxbc')):
        error = C.create_string_buffer(2048)
        dxil = directory / (fixture.stem + '.dxil')
        code = fixture.read_bytes()
        status = convert(code, len(code), None, 0, str(dxil).encode(), error, len(error))
        assert status == 0 and not error.value, (fixture.stem, status, error.value)
        code = dxil.read_bytes()
        binary, length = C.c_void_p(), C.c_size_t()
        status = lower(code, len(code), None, 0, 0xffffffff, 0,
            1 | 2 | 4 | 8 | 2048, None, 0,
            C.byref(binary), C.byref(length), error, len(error))
        try:
            assert status == 0 and not error.value, (fixture.stem, status, error.value)
            if fixture.stem in {'counter', 'counter_value'}:
                assert binary.value and length.value, 'counting loop was not folded'
                dxil.write_bytes(C.string_at(binary, length.value))
                assembly = subprocess.check_output([str(dxc), '-dumpbin', str(dxil)], text=True)
                assert ' phi ' not in assembly, 'counter recurrence remains'
            else:
                assert not binary.value and not length.value, 'unrelated shader was rewritten'
            print('PASS', fixture.stem)
        finally:
            if binary.value:
                library.ScorpiFreeDxilBinary(binary)
