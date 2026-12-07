#!/usr/bin/env python3
"""Keep large DXBC tail-call graphs bounded and preserve the 32-call limit."""
import ctypes as C
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

build = Path(sys.argv[1]).resolve()
here = Path(__file__).resolve().parent
lib = C.CDLL(str(build / 'lib/libScorpiDxbcToDxil.dylib'))
P, N, U = C.c_void_p, C.c_size_t, C.c_uint32
lib.ScorpiCreateDxilBinary.argtypes = [P, N, P, N, C.POINTER(P), C.POINTER(N), P, N]
lib.ScorpiLowerTypedBufferViewsWithOptions.argtypes = [P, N, P, N, U, U, U, C.POINTER(P), C.POINTER(N), P, N]
lib.ScorpiFreeDxilBinary.argtypes = [P]

def invoke(fn, *args):
    p, n, error = P(), N(), C.create_string_buffer(2048)
    status = fn(*args, C.byref(p), C.byref(n), error, len(error))
    assert status == 0, (status, error.value)
    try:
        return C.string_at(p, n.value) if p.value else None
    finally:
        lib.ScorpiFreeDxilBinary(p)

def vertex(depth):
    words = [0x10040, 0, 0x0300005f, 0x001010f2, 0,
             0x04000067, 0x001020f2, 0, 1, 0x02000068, 1,
             0x05000036, 0x001000f2, 0, 0x00004001, 0]
    if depth:
        words += [0x03000004, 0x0010a000, 0]
    else:
        words += [0x05000036, 0x001000f2, 0, 0x00101e46, 0]
    words += [0x05000036, 0x001020f2, 0, 0x00100e46, 0, 0x0100003e]
    for i in range(depth):
        words += [0x0300002c, 0x0010a000, i]
        if i + 1 < depth:
            words += [0x03000004, 0x0010a000, i + 1]
        else:
            words += [0x05000036, 0x001000f2, 0, 0x00101e46, 0]
        words += [0x0100003e]
    words[1] = len(words)
    return struct.pack('<%dI' % len(words), *words)

signature = struct.pack('<22I', 2, 0, 24, 1, 1, 0, 40, 64, 0, 0,
                        0, 0, 15, 0, 3, 0, 1, 0, 15, 0, 3, 0)
scratch = Path('/tmp/scorpi-tmp')
scratch.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix='scorpi-tail-calls-', dir=scratch) as directory:
    tmp = Path(directory)
    subprocess.run(['clang++', '-std=c++17', '-I' + str(here.parents[3] / 'include'),
                    str(here.parent / 'scorpi-geometry-subroutines/assemble.cpp'),
                    '-Wl,-rpath,' + str(build / 'lib'), '-o', str(tmp / 'assemble')], check=True)
    for depth in [0, 1, 4, 32, 33]:
        tokens = vertex(depth)
        binary = invoke(lib.ScorpiCreateDxilBinary, tokens, len(tokens), signature, len(signature))
        path = tmp / 'source.dxil'
        path.write_bytes(binary)
        ir = subprocess.check_output([str(build / 'bin/dxc'), '-dumpbin', str(path)], text=True)
        ir = ir.replace('@dx.label.', '@dx.fb.')
        if depth > 1:
            def branch(match):
                body = match.group()
                call = re.search(r'  call void @dx\.fb\.\d+\(\)', body)
                if not call:
                    return body
                return body.split('{', 1)[0] + '{\nentry:\n  br i1 undef, label %left, label %right\nleft:\n' + call.group() + '\n  ret void\nright:\n' + call.group() + '\n  ret void\n}'
            ir = re.sub(r'^define internal void @dx\.fb\.\d+\(\).*?^}', branch, ir, flags=re.M | re.S)
        # Present already ordered helpers, so the controls cannot pass merely
        # because the separate native helper-ordering repair changed them.
        functions = list(re.finditer(r'^define .*?^}', ir, re.M | re.S))
        order = list(reversed(functions[:-1])) + functions[-1:]
        for old, new in reversed(list(zip(functions, order))):
            ir = ir[:old.start()] + new.group() + ir[old.end():]
        ll = tmp / 'source.ll'
        ll.write_text(ir)
        subprocess.run([str(tmp / 'assemble'), str(build / 'lib/libdxcompiler.dylib'), str(ll), str(path)], check=True)
        source = path.read_bytes()
        result = invoke(lib.ScorpiLowerTypedBufferViewsWithOptions,
                        source, len(source), None, 0, 0x7fff0000, 64, 0)
        if depth < 32:
            assert result is None, 'unrelated or small shader was rewritten'
        else:
            assert result and len(result) < 256 * 1024, 'call tree expanded'
            path.write_bytes(result)
            lowered = subprocess.check_output([str(build / 'bin/dxc'), '-dumpbin', str(path)], text=True)
            assert '@dx.fb.' not in lowered and lowered.count('define ') == 1
            assert ('call float @dx.op.loadInput.f32' in lowered) == (depth == 32), 'incorrect return-stack limit'
            assert invoke(lib.ScorpiLowerTypedBufferViewsWithOptions,
                          result, len(result), None, 0, 0x7fff0000, 64, 0) is None
        if depth == 32:
            def non_tail(match):
                return re.sub(r'(  call void @dx\.fb\.\d+\(\)\n)',
                              r'\1  store float 5.000000e-01, float* @dx.v32.r0\n', match.group())
            altered = re.sub(r'^define internal void @dx\.fb\.0\(\).*?^}', non_tail, ir, flags=re.M | re.S)
            assert altered != ir
            ll.write_text(altered)
            subprocess.run([str(tmp / 'assemble'), str(build / 'lib/libdxcompiler.dylib'), str(ll), str(path)], check=True)
            non_tail_source = path.read_bytes()
            assert invoke(lib.ScorpiLowerTypedBufferViewsWithOptions,
                          non_tail_source, len(non_tail_source), None, 0, 0x7fff0000, 64, 0) is None, 'non-tail work was changed'
            print('PASS non-tail work preserved')
        print('PASS tail-call depth', depth)
