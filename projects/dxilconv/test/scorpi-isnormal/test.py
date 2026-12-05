#!/usr/bin/env python3
"""Lower IsNormal alone; preserve native IsNaN/IsFinite and ordinary shaders.

Usage: test.py <DXC build> [fixture output directory]
"""
import ctypes as C
from pathlib import Path
import re
import subprocess
import sys
import tempfile

build = Path(sys.argv[1]).resolve()
library = C.CDLL(str(build / 'lib/libScorpiDxbcToDxil.dylib'))
library.ScorpiFreeDxilBinary.argtypes = [C.c_void_p]
lower = library.ScorpiLowerTypedBufferViewsWithOptions
lower.argtypes = [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t,
    C.c_uint32, C.c_uint32, C.c_uint32, C.POINTER(C.c_void_p),
    C.POINTER(C.c_size_t), C.c_void_p, C.c_size_t]
lower.restype = C.c_int
dxc = build / 'bin/dxc'
if not dxc.exists():
    dxc = build / 'bin/dxc-3.7'
output = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
if output:
    output.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory(prefix='scorpi-isnormal-') as temporary:
    directory = Path(temporary)
    for model in ['6_0', '6_6']:
        for operation in ['isnormal', 'isnan', 'isfinite', 'arithmetic']:
            name = model + '-' + operation
            source = directory / (name + '.hlsl')
            expression = 'asuint(asfloat(id.x) + 1)' if operation == 'arithmetic' else operation + '(asfloat(id.x))'
            source.write_text('RWByteAddressBuffer output : register(u0);\n'
                '[numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID) {\n'
                'output.Store(0, ' + expression + ');\n}\n')
            binary = directory / (name + '.dxil')
            subprocess.run([str(dxc), '-T', 'cs_' + model, '-E', 'main',
                '-Fo', str(binary), str(source)], check=True)
            code = binary.read_bytes()
            result, size, error = C.c_void_p(), C.c_size_t(), C.create_string_buffer(1024)
            status = lower(code, len(code), None, 0, 0xffffffff, 0, 0,
                C.byref(result), C.byref(size), error, len(error))
            try:
                assert status == 0 and not error.value, (status, error.value)
                if operation != 'isnormal':
                    assert not result.value and size.value == 0, 'unrelated shader was rewritten'
                else:
                    assert result.value and size.value
                    binary.write_bytes(C.string_at(result, size.value))
                    disassembly = subprocess.check_output([str(dxc), '-dumpbin', str(binary)], text=True)
                    assert not re.search(r'call .*isSpecialFloat.*\(i32 11,', disassembly)
                if output:
                    (output / source.name).write_text(source.read_text())
                    (output / binary.name).write_bytes(binary.read_bytes())
                print('PASS', name)
            finally:
                if result.value:
                    library.ScorpiFreeDxilBinary(result)
