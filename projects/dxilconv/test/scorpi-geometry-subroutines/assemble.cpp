#include "dxc/dxcapi.h"
#include <cassert>
#include <cstdio>
#include <dlfcn.h>
#include <fstream>
#include <vector>

int main(int argc, char **argv) {
  assert(argc == 4);
  void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!library) { std::fprintf(stderr, "%s\n", dlerror()); return 1; }
  auto create = reinterpret_cast<DxcCreateInstanceProc>(dlsym(library, "DxcCreateInstance"));
  assert(create);
  IDxcLibrary *utils = nullptr;
  IDxcAssembler *assembler = nullptr;
  assert(SUCCEEDED(create(CLSID_DxcLibrary, IID_PPV_ARGS(&utils))));
  assert(SUCCEEDED(create(CLSID_DxcAssembler, IID_PPV_ARGS(&assembler))));
  std::ifstream input(argv[2], std::ios::binary | std::ios::ate);
  assert(input && input.tellg() > 0);
  std::vector<char> data(size_t(input.tellg()));
  input.seekg(0); input.read(data.data(), data.size());
  IDxcBlobEncoding *blob = nullptr;
  assert(SUCCEEDED(utils->CreateBlobWithEncodingOnHeapCopy(data.data(), data.size(), DXC_CP_UTF8, &blob)));
  IDxcOperationResult *result = nullptr;
  assert(SUCCEEDED(assembler->AssembleToContainer(blob, &result)));
  HRESULT status;
  assert(SUCCEEDED(result->GetStatus(&status)));
  if (FAILED(status)) {
    IDxcBlobEncoding *errors = nullptr;
    result->GetErrorBuffer(&errors);
    if (errors) {
      std::fprintf(stderr, "%.*s", int(errors->GetBufferSize()),
          static_cast<const char *>(errors->GetBufferPointer()));
      errors->Release();
    }
  } else {
    IDxcBlob *output = nullptr;
    assert(SUCCEEDED(result->GetResult(&output)));
    std::ofstream file(argv[3], std::ios::binary);
    file.write(static_cast<const char *>(output->GetBufferPointer()), output->GetBufferSize());
    assert(file);
    output->Release();
  }
  result->Release(); blob->Release(); assembler->Release(); utils->Release();
  return FAILED(status) ? 1 : 0;
}
