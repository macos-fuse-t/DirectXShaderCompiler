#!/usr/bin/env python3
"""Exercise label/interface helper normalization before geometry capture.

Usage: test.py <DXC build directory>.
"""
import ctypes as C
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

build = Path(sys.argv[1]).resolve()
fixture = Path(__file__).resolve().parent.parent / 'scorpi-stream-output-only'
lib = C.CDLL(str(build / 'lib/libScorpiDxbcToDxil.dylib'))
normalize = lib.ScorpiCreateDxilBinary
normalize.argtypes = [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t,
                      C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.c_void_p, C.c_size_t]
capture = lib.ScorpiCreateGeometryShaderCapture
capture.argtypes = [C.c_void_p, C.c_size_t, C.c_uint32, C.c_int,
                    C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t),
                    C.c_void_p, C.c_size_t]
lib.ScorpiFreeDxilBinary.argtypes = [C.c_void_p]
lower = lib.ScorpiLowerTypedBufferViewsWithOptions
lower.argtypes = [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t,
                  C.c_uint32, C.c_uint32, C.c_uint32,
                  C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.c_void_p, C.c_size_t]


class Binding(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in
                ['resource_class', 'space', 'base_register', 'count',
                 'root_offset', 'table_offset', 'feedback_offset']]


bindings = (Binding * 4)(*(Binding(cls, 0, 0, 32, cls * 8, 0, 256)
                          for cls in range(4)))


def shader(depth):
    data = (fixture / 'geometry.tokens').read_bytes()
    words = list(struct.unpack('<%dI' % (len(data) // 4), data))
    positions = []
    at = 2
    while at < len(words):
        positions.append(at)
        length = (words[at] >> 24) & 127
        assert length
        at += length
    assert at == len(words) and not any(words[i] & 2047 == 44 for i in positions)
    # The captured fixture starts execution with an atomic counter operation.
    first = next(i for i in positions if words[i] & 2047 == 180)
    if depth:
        words[first:first] = [0x03000004, 0x0010a000, 0]
        for n in range(depth):
            words += [0x0300002c, 0x0010a000, n,
                      0x05000036, 0x00100012, 0, 0x00004001, 13]
            if n + 1 < depth:
                words += [0x03000004, 0x0010a000, n + 1]
            words += [0x0100003e]
    words[1] = len(words)
    return struct.pack('<%dI' % len(words), *words)


def binary_call(fn, *args):
    result, size, error = C.c_void_p(), C.c_size_t(), C.create_string_buffer(2048)
    rc = fn(*args, C.byref(result), C.byref(size), error, len(error))
    assert rc == 0, (rc, error.value)
    try:
        return C.string_at(result, size.value)
    finally:
        lib.ScorpiFreeDxilBinary(result)


signature = bytearray((fixture / 'geometry.signatures').read_bytes())
struct.pack_into('<I', signature, 4, 1)  # Explicit stream-output-only signature.


def interface_helpers(code, tmp, mixed):
    original = tmp / 'source.dxil'
    original.write_bytes(code)
    ir = subprocess.check_output([str(build / 'bin/dxc'), '-dumpbin', str(original)], text=True)
    # Model the same register-sharing helpers produced by DXBC interface calls.
    # A mixed chain must share the existing CALL/FCALL return-stack limit.
    if mixed:
        for index in range(0, 33, 2):
            ir = re.sub(r'@dx\.label\.' + str(index) + r'\b', '@dx.fb.' + str(index), ir)
    else:
        ir = ir.replace('@dx.label.', '@dx.fb.')
    assembly, result = tmp / 'interface.ll', tmp / 'interface.dxil'
    assembly.write_text(ir)
    subprocess.run([str(tmp / 'assemble'), str(build / 'lib/libdxcompiler.dylib'),
                    str(assembly), str(result)], check=True)
    return result.read_bytes()


with tempfile.TemporaryDirectory(prefix='scorpi-geometry-subroutines-') as name:
    tmp = Path(name)
    here = Path(__file__).resolve().parent
    subprocess.run(['clang++', '-std=c++17', '-I' + str(here.parents[3] / 'include'),
                    str(here / 'assemble.cpp'), '-Wl,-rpath,' + str(build / 'lib'),
                    '-o', str(tmp / 'assemble')], check=True)
    for depth in [0, 1, 32, 33]:
        code = shader(depth)
        dxil = binary_call(normalize, code, len(code), bytes(signature), len(signature))
        variants = [('label', dxil)]
        if depth:
            variants += [('interface', interface_helpers(dxil, tmp, False)),
                         ('mixed', interface_helpers(dxil, tmp, True))]
        for family, source in variants:
            if family == 'interface':
                # Ordinary conversion must retain native interface calls. Only
                # private capture requires flattening the helper call graph.
                for options in [0, 3]:
                    result, size, error = C.c_void_p(), C.c_size_t(), C.create_string_buffer(2048)
                    rc = lower(source, len(source), bindings, len(bindings),
                               0x7fff0000, 64, options, C.byref(result), C.byref(size), error, len(error))
                    assert rc == 0, (rc, error.value)
                    try:
                        code = C.string_at(result, size.value) if result.value else source
                    finally:
                        lib.ScorpiFreeDxilBinary(result)
                    path = tmp / 'native-interface.dxil'
                    path.write_bytes(code)
                    ir = subprocess.check_output([str(build / 'bin/dxc'), '-dumpbin', str(path)], text=True)
                    assert 'call void @dx.fb.' in ir and 'define internal void @dx.fb.' in ir
                    # MSC crashes on nested native calls if a helper definition
                    # precedes its callee. Keep the calls, in dependency order.
                    helpers = list(re.finditer(
                        r'^define internal void @(dx\.fb\.\d+)\(\).*?^}', ir, re.M | re.S))
                    assert len(helpers) == depth, (depth, len(helpers))
                    positions = {m[1]: m.start() for m in helpers}
                    for helper in helpers:
                        for callee in re.findall(r'call void @(dx\.fb\.\d+)\(', helper.group()):
                            assert positions[callee] < helper.start(), (helper[1], callee)
                    print('PASS native interfaces depth', depth, 'options', options)
            for mode in [1, 2, 3, 4]:
                layout = (C.c_uint32 * 5)()
                result = binary_call(capture, source, len(source), 0x7fff0000, mode, layout)
                path = tmp / 'capture.dxil'
                path.write_bytes(result)
                ir = subprocess.check_output([str(build / 'bin/dxc'), '-dumpbin', str(path)], text=True)
                assert 'dx.label.' not in ir and 'dx.fb.' not in ir
                assert layout[0] > 0 and layout[1] > 0
                print('PASS', family, 'depth', depth, 'capture mode', mode)

    # A shared helper reached through sibling calls must retain the same
    # call-depth semantics after each independently inlined body.
    code = shader(3)
    dxil = binary_call(normalize, code, len(code), bytes(signature), len(signature))
    source = interface_helpers(dxil, tmp, False)
    original = tmp / 'branch-source.dxil'
    original.write_bytes(source)
    ir = subprocess.check_output([str(build / 'bin/dxc'), '-dumpbin', str(original)], text=True)
    for helper in [0, 1, 2]:
        pattern = re.compile(r'^([ \t]*call void @dx\.fb\.' + str(helper) + r'\(\)[^\n]*\n)', re.M)
        assert len(pattern.findall(ir)) == 1
        ir = pattern.sub(lambda match: match.group(1) * 2, ir)
    assembly, source = tmp / 'branches.ll', tmp / 'branches.dxil'
    assembly.write_text(ir)
    subprocess.run([str(tmp / 'assemble'), str(build / 'lib/libdxcompiler.dylib'),
                    str(assembly), str(source)], check=True)
    source = source.read_bytes()
    for mode in [1, 2, 3, 4]:
        layout = (C.c_uint32 * 5)()
        result = binary_call(capture, source, len(source), 0x7fff0000, mode, layout)
        path = tmp / 'capture.dxil'
        path.write_bytes(result)
        ir = subprocess.check_output([str(build / 'bin/dxc'), '-dumpbin', str(path)], text=True)
        assert 'dx.label.' not in ir and 'dx.fb.' not in ir
        assert layout[0] > 0 and layout[1] > 0
        print('PASS sibling interfaces capture mode', mode)
