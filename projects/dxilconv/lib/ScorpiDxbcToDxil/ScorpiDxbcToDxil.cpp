#include "llvm/Support/Debug.h" // Must be included first.

#define SCORPI_DXBC_TO_DXIL_BUILD_DLL
#include "ScorpiDxbcToDxil.h"
#include "ScorpiRasterReplay.h"
#include "ScorpiGeometryCapture.h"
#include "ScorpiTypedBuffers.h"
#include "ScorpiAtomic64.h"
#include "ScorpiWaveOps.h"

// The upstream converter headers use Windows anonymous aggregates and raw
// object copying. Keep their diagnostics local; retain warnings for our code.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#pragma clang diagnostic ignored "-Wnested-anon-types"
#if __has_warning("-Wnontrivial-memcall")
#pragma clang diagnostic ignored "-Wnontrivial-memcall"
#endif
#pragma clang diagnostic ignored "-Wextra-semi"
#endif
#include "DxbcConverterImpl.h"
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#include "dxc/DxilHash/DxilHash.h"
#include "dxc/DxilContainer/DxilContainer.h"
#include "dxc/DxilContainer/DxilContainerAssembler.h"
#include "dxc/Support/dxcapi.impl.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Bitcode/ReaderWriter.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/Support/MemoryBuffer.h"
#include "dxc/DXIL/DxilModule.h"
#include "dxc/DXIL/DxilShaderModel.h"
#include "dxc/DXIL/DxilSignature.h"
#include "dxc/DXIL/DxilSignatureElement.h"
#include "dxc/DXIL/DxilResource.h"
#include "dxc/DXIL/DxilResourceProperties.h"
#include "dxc/DXIL/DxilResourceBinding.h"
#include "dxc/DXIL/DxilOperations.h"
#include "llvm/IR/Verifier.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopPass.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/InitializePasses.h"
#include "llvm/Transforms/Scalar.h"
#include "llvm/Transforms/Utils/UnrollLoop.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void EnsureDxcStaticRuntimeInitialized() {
  static std::once_flag once;
  static std::error_code init_error;
  std::call_once(once, []() {
    init_error = llvm::sys::fs::SetupPerThreadFileSystem();
  });
  if (init_error) {
    throw std::runtime_error("failed to initialize DXC filesystem TLS");
  }
}

void EnsureDxcAllocatorInitialized() {
  static std::once_flag once;
  static HRESULT init_hr = S_OK;
  std::call_once(once, []() { init_hr = DxcInitThreadMalloc(); });
  if (FAILED(init_hr)) {
    throw std::runtime_error("failed to initialize DXC allocator");
  }
}

class DxcMallocScope {
public:
  DxcMallocScope() {
    EnsureDxcAllocatorInitialized();
    if (DxcGetThreadMallocNoRef() == nullptr) {
      DxcSetThreadMallocToDefault();
      installed_ = true;
    }
  }

  ~DxcMallocScope() {
    if (installed_) {
      DxcClearThreadMalloc();
    }
  }

  DxcMallocScope(const DxcMallocScope &) = delete;
  DxcMallocScope &operator=(const DxcMallocScope &) = delete;

private:
  bool installed_ = false;
};

class DxcBlobScope {
public:
  DxcBlobScope() = default;

  ~DxcBlobScope() {
    if (blob_ != nullptr) {
      blob_->Release();
    }
  }

  IDxcBlob **Out() { return &blob_; }
  IDxcBlob *Get() const { return blob_; }

  DxcBlobScope(const DxcBlobScope &) = delete;
  DxcBlobScope &operator=(const DxcBlobScope &) = delete;

private:
  IDxcBlob *blob_ = nullptr;
};

struct SignatureView {
  uint32_t flags = 0;
  const D3D12DDIARG_SIGNATURE_ENTRY_0012 *input = nullptr;
  const D3D12DDIARG_SIGNATURE_ENTRY_0012 *output = nullptr;
  const D3D12DDIARG_SIGNATURE_ENTRY_0012 *patch = nullptr;
  uint32_t input_count = 0;
  uint32_t output_count = 0;
  uint32_t patch_count = 0;
};

struct SignatureStorage {
  uint32_t flags = 0;
  std::vector<D3D12DDIARG_SIGNATURE_ENTRY_0012> input;
  std::vector<D3D12DDIARG_SIGNATURE_ENTRY_0012> output;
  std::vector<D3D12DDIARG_SIGNATURE_ENTRY_0012> patch;

  SignatureView View() const {
    SignatureView view = {};
    view.flags = flags;
    view.input = input.empty() ? nullptr : input.data();
    view.output = output.empty() ? nullptr : output.data();
    view.patch = patch.empty() ? nullptr : patch.data();
    view.input_count = static_cast<uint32_t>(input.size());
    view.output_count = static_cast<uint32_t>(output.size());
    view.patch_count = static_cast<uint32_t>(patch.size());
    return view;
  }
};

void SetError(char *error_message, size_t error_message_size,
              const std::string &message) {
  if (error_message == nullptr || error_message_size == 0) {
    return;
  }

  const size_t copy_size =
      std::min(error_message_size - 1, message.size());
  std::memcpy(error_message, message.data(), copy_size);
  error_message[copy_size] = '\0';
}

const ScorpiShaderSignatureEntry *SignaturePointer(
    const uint8_t *data, size_t data_size, uint32_t offset, uint32_t count,
    uint32_t entry_size) {
  if (count == 0) {
    return nullptr;
  }

  const uint64_t bytes = static_cast<uint64_t>(count) * entry_size;
  if (offset > data_size || bytes > data_size - offset) {
    throw std::runtime_error("signature range exceeds signature dump");
  }
  return reinterpret_cast<const ScorpiShaderSignatureEntry *>(data + offset);
}

std::vector<D3D12DDIARG_SIGNATURE_ENTRY_0012> ConvertWireSignatureEntries(
    const ScorpiShaderSignatureEntry *entries, uint32_t count) {
  std::vector<D3D12DDIARG_SIGNATURE_ENTRY_0012> converted;
  converted.reserve(count);
  for (uint32_t index = 0; index < count; ++index) {
    D3D12DDIARG_SIGNATURE_ENTRY_0012 entry = {};
    entry.SystemValue =
        static_cast<D3D10_SB_NAME>(entries[index].system_value);
    entry.Register = entries[index].register_index;
    entry.Mask = static_cast<BYTE>(entries[index].mask);
    entry.Stream = static_cast<BYTE>(entries[index].stream);
    entry.RegisterComponentType =
        static_cast<D3D10_SB_REGISTER_COMPONENT_TYPE>(
            entries[index].component_type);
    entry.MinPrecision =
        static_cast<D3D11_SB_OPERAND_MIN_PRECISION>(
            entries[index].min_precision);
    converted.emplace_back(entry);
  }
  return converted;
}

SignatureView ParseSignatures(const void *signature_dump,
                              size_t signature_dump_size,
                              SignatureStorage *storage) {
  if (storage == nullptr) {
    throw std::invalid_argument("signature storage is null");
  }
  *storage = {};

  if (signature_dump == nullptr || signature_dump_size == 0) {
    return storage->View();
  }
  if (signature_dump_size < sizeof(ScorpiShaderSignatureMetadata)) {
    throw std::runtime_error("signature dump is missing metadata");
  }

  const auto *data = static_cast<const uint8_t *>(signature_dump);
  const auto *metadata =
      reinterpret_cast<const ScorpiShaderSignatureMetadata *>(data);
  const bool backend_metadata = metadata->version == 1;
  if (!backend_metadata &&
      metadata->version != SCORPI_SHADER_SIGNATURE_METADATA_VERSION) {
    throw std::runtime_error("unsupported signature metadata version");
  }
  // The Windows backend carries the packed DDI layout. Standalone converter
  // clients use the six-DWORD v2 layout; these are distinct internal ABIs.
  static_assert(sizeof(D3D12DDIARG_SIGNATURE_ENTRY_0012) == 20,
                "backend signature entry layout changed");
  const auto entry_size = backend_metadata ? 20u : sizeof(ScorpiShaderSignatureEntry);
  if (metadata->signature_entry_size != entry_size) {
    throw std::runtime_error("signature entry size does not match DXC");
  }

  const uint32_t allowed = SCORPI_SHADER_SIGNATURE_STREAM_OUTPUT_ONLY |
      SCORPI_SHADER_SIGNATURE_RASTERIZED_STREAM | SCORPI_SHADER_SIGNATURE_RASTERIZED_STREAM_MASK |
      (backend_metadata ? SCORPI_SHADER_BACKEND_REGISTER_LINKAGE : 0);
  if ((metadata->flags & ~allowed) ||
      ((metadata->flags & SCORPI_SHADER_SIGNATURE_RASTERIZED_STREAM_MASK) &&
       !(metadata->flags & SCORPI_SHADER_SIGNATURE_RASTERIZED_STREAM)) ||
      ((metadata->flags & SCORPI_SHADER_SIGNATURE_STREAM_OUTPUT_ONLY) &&
       (metadata->flags & SCORPI_SHADER_SIGNATURE_RASTERIZED_STREAM)))
    throw std::runtime_error("unsupported signature metadata flags");
  storage->flags = metadata->flags & ~SCORPI_SHADER_BACKEND_REGISTER_LINKAGE;
  const auto convert_entries = [backend_metadata](const ScorpiShaderSignatureEntry *entries,
                                                uint32_t count) {
    if (!backend_metadata)
      return ConvertWireSignatureEntries(entries, count);
    std::vector<D3D12DDIARG_SIGNATURE_ENTRY_0012> converted(count);
    if (count)
      std::memcpy(converted.data(), entries, count * sizeof(converted[0]));
    return converted;
  };
  storage->input = convert_entries(
      SignaturePointer(data, signature_dump_size, metadata->input_offset,
                       metadata->input_count,
                       metadata->signature_entry_size),
      metadata->input_count);
  storage->output = convert_entries(
      SignaturePointer(data, signature_dump_size, metadata->output_offset,
                       metadata->output_count,
                       metadata->signature_entry_size),
      metadata->output_count);
  storage->patch = convert_entries(
      SignaturePointer(data, signature_dump_size, metadata->patch_offset,
                       metadata->patch_count,
                       metadata->signature_entry_size),
      metadata->patch_count);
  return storage->View();
}

const uint32_t *ValidateShaderTokenStream(const void *shader_code,
                                          size_t shader_code_size) {
  if (shader_code == nullptr || shader_code_size < sizeof(uint32_t) * 2 ||
      (shader_code_size % sizeof(uint32_t)) != 0) {
    throw std::runtime_error("shader code is not a DWORD token stream");
  }

  const auto *token_stream = static_cast<const uint32_t *>(shader_code);
  const uint32_t token_count = token_stream[1];
  if (token_count < 2 || token_count != shader_code_size / sizeof(uint32_t)) {
    throw std::runtime_error("shader token count does not match file size");
  }
  return token_stream;
}

bool IsDxbcContainer(const void *shader_code, size_t shader_code_size) {
  if (shader_code == nullptr ||
      shader_code_size < sizeof(hlsl::DxilContainerHeader) ||
      shader_code_size > std::numeric_limits<uint32_t>::max()) {
    return false;
  }

  const auto *container =
      reinterpret_cast<const hlsl::DxilContainerHeader *>(shader_code);
  return container->HeaderFourCC == hlsl::DFCC_Container &&
         container->ContainerSizeInBytes == shader_code_size;
}

bool IsDxilContainer(const void *shader_code, size_t shader_code_size) {
  const auto *container =
      hlsl::IsDxilContainerLike(shader_code, shader_code_size);
  return container != nullptr &&
         hlsl::IsValidDxilContainer(container, shader_code_size) &&
         hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL) != nullptr;
}

bool IsDxilProgram(const void *shader_code, size_t shader_code_size) {
  if (shader_code == nullptr ||
      shader_code_size < sizeof(hlsl::DxilProgramHeader) ||
      shader_code_size > std::numeric_limits<uint32_t>::max()) {
    return false;
  }

  const auto *program =
      static_cast<const hlsl::DxilProgramHeader *>(shader_code);
  return hlsl::IsValidDxilProgramHeader(
      program, static_cast<uint32_t>(shader_code_size));
}

std::vector<uint8_t> WrapDxilContainer(const std::vector<uint8_t> &program) {
  if (program.size() > std::numeric_limits<uint32_t>::max()) {
    throw std::runtime_error("DXIL program exceeds 32-bit size");
  }

  const uint32_t part_count = 1;
  const size_t part_offset_table_size = sizeof(uint32_t) * part_count;
  const size_t part_offset =
      sizeof(hlsl::DxilContainerHeader) + part_offset_table_size;
  const size_t container_size =
      part_offset + sizeof(hlsl::DxilPartHeader) + program.size();
  if (container_size > std::numeric_limits<uint32_t>::max()) {
    throw std::runtime_error("DXIL container exceeds 32-bit size");
  }

  std::vector<uint8_t> container(container_size);
  auto *header =
      reinterpret_cast<hlsl::DxilContainerHeader *>(container.data());
  hlsl::InitDxilContainer(header, part_count,
                          static_cast<uint32_t>(container_size));

  auto *offset_table = reinterpret_cast<uint32_t *>(header + 1);
  offset_table[0] = static_cast<uint32_t>(part_offset);

  auto *part =
      reinterpret_cast<hlsl::DxilPartHeader *>(container.data() + part_offset);
  part->PartFourCC = hlsl::DFCC_DXIL;
  part->PartSize = static_cast<uint32_t>(program.size());
  std::memcpy(part + 1, program.data(), program.size());
  return container;
}

void WriteFile(const char *path, const void *data, size_t size) {
  std::ofstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("failed to open output file");
  }
  stream.write(static_cast<const char *>(data),
               static_cast<std::streamsize>(size));
  if (!stream) {
    throw std::runtime_error("failed to write output file");
  }
}

std::vector<uint8_t> NormalizeExistingDxil(const void *shader_code,
                                           size_t shader_code_size) {
  if (IsDxilContainer(shader_code, shader_code_size)) {
    return std::vector<uint8_t>(
        static_cast<const uint8_t *>(shader_code),
        static_cast<const uint8_t *>(shader_code) + shader_code_size);
  }

  if (IsDxilProgram(shader_code, shader_code_size)) {
    const auto *program =
        static_cast<const hlsl::DxilProgramHeader *>(shader_code);
    const size_t program_size =
        static_cast<size_t>(program->SizeInUint32) * sizeof(uint32_t);
    return WrapDxilContainer(std::vector<uint8_t>(
        static_cast<const uint8_t *>(shader_code),
        static_cast<const uint8_t *>(shader_code) + program_size));
  }

  return {};
}

std::vector<uint8_t>
ConvertTokenStreamToDxilContainer(const void *shader_code,
                                  size_t shader_code_size,
                                  const void *signature_dump,
                                  size_t signature_dump_size) {
  const uint32_t *token_stream =
      ValidateShaderTokenStream(shader_code, shader_code_size);
  SignatureStorage signature_storage;
  const SignatureView signatures =
      ParseSignatures(signature_dump, signature_dump_size, &signature_storage);

  EnsureDxcStaticRuntimeInitialized();
  DxcMallocScope dxc_malloc;

  hlsl::DxbcConverter converter;
  void *dxil_binary = nullptr;
  uint32_t dxil_size = 0;
  LPWSTR diagnostics = nullptr;
  const wchar_t *options = nullptr;
  std::wstring rasterizedOption;
  if (signatures.flags & SCORPI_SHADER_SIGNATURE_RASTERIZED_STREAM) {
    if ((token_stream[0] >> 16) != 2)
      throw std::runtime_error("rasterized stream signatures require a geometry shader");
    const uint32_t stream = (signatures.flags & SCORPI_SHADER_SIGNATURE_RASTERIZED_STREAM_MASK) >>
        SCORPI_SHADER_SIGNATURE_RASTERIZED_STREAM_SHIFT;
    rasterizedOption = L"-scorpi-rasterized-stream=" + std::to_wstring(stream);
    options = rasterizedOption.c_str();
  }
  if (signatures.flags & SCORPI_SHADER_SIGNATURE_STREAM_OUTPUT_ONLY) {
    if ((token_stream[0] >> 16) != 2)
      throw std::runtime_error("stream-output-only signatures require a geometry shader");
    options = L"-scorpi-stream-output-only";
  }
  const HRESULT status = converter.ConvertInDriverToContainer(
      token_stream, signatures.input, signatures.input_count, signatures.output,
      signatures.output_count, signatures.patch, signatures.patch_count, options,
      &dxil_binary, &dxil_size, &diagnostics);
  if (FAILED(status)) {
    char message[128] = {};
    std::snprintf(message, sizeof(message),
                  "shader token stream conversion failed hr=0x%08x",
                  static_cast<unsigned>(status));
    throw std::runtime_error(message);
  }
  if (dxil_binary == nullptr || dxil_size == 0) {
    throw std::runtime_error(
        "shader token stream conversion succeeded without DXIL container");
  }

  CComHeapPtr<void> dxil_holder(dxil_binary);
  return std::vector<uint8_t>(static_cast<const uint8_t *>(dxil_binary),
                              static_cast<const uint8_t *>(dxil_binary) +
                                  dxil_size);
}

std::vector<uint8_t> ConvertToDxilBinary(const void *shader_code,
                                         size_t shader_code_size,
                                         const void *signature_dump,
                                         size_t signature_dump_size) {
  if (shader_code == nullptr || shader_code_size == 0) {
    throw std::invalid_argument("shader code is empty");
  }

  std::vector<uint8_t> existing =
      NormalizeExistingDxil(shader_code, shader_code_size);
  if (!existing.empty()) {
    return existing;
  }

  if (!IsDxbcContainer(shader_code, shader_code_size)) {
    return ConvertTokenStreamToDxilContainer(
        shader_code, shader_code_size, signature_dump, signature_dump_size);
  }

  EnsureDxcStaticRuntimeInitialized();
  DxcMallocScope dxc_malloc;

  hlsl::DxbcConverter converter;
  void *dxil_binary = nullptr;
  uint32_t dxil_size = 0;
  LPWSTR diagnostics = nullptr;
  const HRESULT status = converter.Convert(
      shader_code, static_cast<uint32_t>(shader_code_size), nullptr,
      &dxil_binary, &dxil_size, &diagnostics);
  if (FAILED(status)) {
    throw std::runtime_error("shader conversion failed");
  }
  if (dxil_binary == nullptr || dxil_size == 0) {
    throw std::runtime_error("conversion succeeded without DXIL blob");
  }

  CComHeapPtr<void> dxil_holder(dxil_binary);
  std::vector<uint8_t> converted(
      static_cast<const uint8_t *>(dxil_binary),
      static_cast<const uint8_t *>(dxil_binary) + dxil_size);
  return converted;
}

int ConvertToDxilFile(const void *shader_code, size_t shader_code_size,
                      const void *signature_dump,
                      size_t signature_dump_size, const char *output_path) {
  if (output_path == nullptr || output_path[0] == '\0') {
    throw std::invalid_argument("output path is empty");
  }

  const std::vector<uint8_t> dxil_container =
      ConvertToDxilBinary(shader_code, shader_code_size, signature_dump,
                          signature_dump_size);
  WriteFile(output_path, dxil_container.data(), dxil_container.size());
  return SCORPI_DXBC_TO_DXIL_OK;
}

} // namespace

extern "C" int ScorpiCreateDxilBinaryFile(
    const void *shader_code, size_t shader_code_size,
    const void *signature_dump, size_t signature_dump_size,
    const char *output_path, char *error_message, size_t error_message_size) {
  SetError(error_message, error_message_size, "");

  try {
    return ConvertToDxilFile(shader_code, shader_code_size, signature_dump,
                             signature_dump_size, output_path);
  } catch (const std::invalid_argument &error) {
    SetError(error_message, error_message_size, error.what());
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  } catch (const std::runtime_error &error) {
    const std::string message = error.what();
    SetError(error_message, error_message_size, message);
    if (message.find("signature") != std::string::npos) {
      return SCORPI_DXBC_TO_DXIL_INVALID_SIGNATURES;
    }
    if (message.find("shader") != std::string::npos ||
        message.find("DXIL") != std::string::npos) {
      return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    }
    if (message.find("conversion") != std::string::npos) {
      return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
    }
    if (message.find("output") != std::string::npos ||
        message.find("file") != std::string::npos) {
      return SCORPI_DXBC_TO_DXIL_IO_FAILED;
    }
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  } catch (...) {
    SetError(error_message, error_message_size, "unexpected exception");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiCreateDxilBinary(
    const void *shader_code, size_t shader_code_size,
    const void *signature_dump, size_t signature_dump_size, void **dxil_binary,
    size_t *dxil_binary_size, char *error_message, size_t error_message_size) {
  SetError(error_message, error_message_size, "");
  if (dxil_binary == nullptr || dxil_binary_size == nullptr) {
    SetError(error_message, error_message_size, "output pointer is null");
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  }
  *dxil_binary = nullptr;
  *dxil_binary_size = 0;

  try {
    const std::vector<uint8_t> dxil_container =
        ConvertToDxilBinary(shader_code, shader_code_size, signature_dump,
                            signature_dump_size);
    if (dxil_container.empty()) {
      SetError(error_message, error_message_size, "DXIL container is empty");
      return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    }

    void *buffer = std::malloc(dxil_container.size());
    if (buffer == nullptr) {
      SetError(error_message, error_message_size, "failed to allocate output");
      return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
    }
    std::memcpy(buffer, dxil_container.data(), dxil_container.size());
    *dxil_binary = buffer;
    *dxil_binary_size = dxil_container.size();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::invalid_argument &error) {
    SetError(error_message, error_message_size, error.what());
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  } catch (const std::runtime_error &error) {
    const std::string message = error.what();
    SetError(error_message, error_message_size, message);
    if (message.find("signature") != std::string::npos) {
      return SCORPI_DXBC_TO_DXIL_INVALID_SIGNATURES;
    }
    if (message.find("shader") != std::string::npos ||
        message.find("DXIL") != std::string::npos) {
      return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    }
    if (message.find("conversion") != std::string::npos) {
      return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
    }
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  } catch (...) {
    SetError(error_message, error_message_size, "unexpected exception");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" void ScorpiFreeDxilBinary(void *dxil_binary) {
  std::free(dxil_binary);
}

// Metal has no shader clock. The SM5 debug cycle counter's value is
// implementation-defined, so it reads as zero.
static bool LowerDebugCycleCounter(llvm::Module &module) {
  using namespace llvm;
  std::vector<Function *> declarations;
  for (auto &f : module)
    if (f.isDeclaration() && f.getName().startswith("dx.op.cycleCounterLegacy"))
      declarations.push_back(&f);
  for (auto *f : declarations) {
    auto *zero = Constant::getNullValue(f->getReturnType());
    for (auto it = f->user_begin(); it != f->user_end();) {
      auto *call = dyn_cast<CallInst>(*it++);
      if (!call) throw std::runtime_error("unexpected cycle counter use");
      call->replaceAllUsesWith(zero);
      call->eraseFromParent();
    }
    f->eraseFromParent();
  }
  return !declarations.empty();
}

extern "C" int ScorpiStripShaderDebugInfo(const void *code, size_t size,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!binary || !binary_size) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  try {
    using namespace llvm;
    using namespace hlsl;
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const DxilContainerHeader *>(normalized.data());
    auto *program = GetDxilProgramHeader(container, DFCC_DXIL);
    if (!program) throw std::runtime_error("missing DXIL program");
    LLVMContext context;
    auto source = MemoryBuffer::getMemBuffer(StringRef(GetDxilBitcodeData(program),
        GetDxilBitcodeSize(program)), "strip-debug", false);
    auto parsed = parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid DXIL bitcode");
    const bool counter = LowerDebugCycleCounter(**parsed);
    const bool debug = StripDebugInfo(**parsed);
    if (!counter && !debug) return SCORPI_DXBC_TO_DXIL_OK;
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm) throw std::runtime_error("missing DXIL module");
    if (debug) dm->StripDebugRelatedCode();
    CComPtr<AbstractMemoryStream> bitcode, output;
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); WriteBitcodeToFile(parsed.get().get(), stream); }
    SerializeDxilContainerForModule(dm, bitcode, nullptr, output, StringRef(), SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("debug-stripped output allocation failed");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset = uint32_t(offsetof(DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + hashOffset,
        header->ContainerSizeInBytes - hashOffset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what());
    return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "unexpected debug stripping failure");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

// Microsoft's DXBC-to-DXIL converter (D3D11on12) declares every DXBC input
// and output register as its own one-row signature element, and keeps an
// indexed register range (dcl_indexRange) as a dynamic row of one element in
// the range. DXBC indexes registers, so that row reaches the registers of the
// elements after the element (or before it, for a negative row). DXIL bounds
// a row to its element, and Metal Shader Converter reads and writes only the
// element. Each dynamic row of a one-row element becomes a switch over the
// signature registers that hold the accessed component. Elements with several
// rows are DXIL arrays and keep their dynamic rows.
static bool LowerDynamicRegisterRows(hlsl::DxilModule &dm) {
  using namespace llvm;
  using namespace hlsl;
  struct Access { CallInst *call; DxilSignature *signature; };
  std::vector<Access> accesses;
  for (auto &f : *dm.GetModule()) {
    if (!f.isDeclaration() || !f.getName().startswith("dx.op.")) continue;
    for (auto *user : f.users()) {
      auto *call = dyn_cast<CallInst>(user);
      if (!call || call->getNumArgOperands() < 4) continue;
      auto *opcode = dyn_cast<ConstantInt>(call->getArgOperand(0));
      if (!opcode) continue;
      DxilSignature *signature = nullptr;
      switch (DXIL::OpCode(opcode->getZExtValue())) {
      case DXIL::OpCode::LoadInput: signature = &dm.GetInputSignature(); break;
      case DXIL::OpCode::StoreOutput:
      case DXIL::OpCode::LoadOutputControlPoint: signature = &dm.GetOutputSignature(); break;
      case DXIL::OpCode::LoadPatchConstant:
      case DXIL::OpCode::StorePatchConstant: signature = &dm.GetPatchConstOrPrimSignature(); break;
      default: continue;
      }
      if (isa<Constant>(call->getArgOperand(2))) continue;
      auto *id = dyn_cast<ConstantInt>(call->getArgOperand(1));
      if (!id || id->getZExtValue() >= signature->GetElements().size())
        throw std::runtime_error("dynamic signature row with an invalid element");
      if (signature->GetElement(unsigned(id->getZExtValue())).GetRows() == 1)
        accesses.push_back({call, signature});
    }
  }
  for (const auto &access : accesses) {
    auto *call = access.call;
    const auto &signature = *access.signature;
    const auto &base = signature.GetElement(unsigned(cast<ConstantInt>(call->getArgOperand(1))->getZExtValue()));
    auto *column = dyn_cast<ConstantInt>(call->getArgOperand(3));
    if (!base.IsAllocated() || !column)
      throw std::runtime_error("dynamic signature row of an unallocated element");
    const unsigned component = base.GetStartCol() + unsigned(column->getZExtValue());
    const auto opcode = DXIL::OpCode(cast<ConstantInt>(call->getArgOperand(0))->getZExtValue());
    const bool store = call->getType()->isVoidTy();
    Type *type = store ? call->getArgOperand(4)->getType() : call->getType();
    if (!type->isIntegerTy(32) && !type->isFloatTy())
      throw std::runtime_error("dynamic signature row of a non-32-bit component");
    LLVMContext &context = call->getContext();
    IRBuilder<> at(call);
    auto *reg = at.CreateAdd(call->getArgOperand(2), at.getInt32(uint32_t(base.GetStartRow())));
    BasicBlock *head = call->getParent();
    BasicBlock *tail = head->splitBasicBlock(call, "dynamic.row.end");
    head->getTerminator()->eraseFromParent();
    auto *cases = SwitchInst::Create(reg, tail, 0, head);
    // A register outside every element reads as zero and drops its write.
    PHINode *value = store ? nullptr : PHINode::Create(type, 0, "dynamic.row", call);
    if (value) value->addIncoming(Constant::getNullValue(type), head);
    std::set<int> registers;
    for (const auto &element : signature.GetElements()) {
      if (!element->IsAllocated() || element->GetCompType().GetSizeInBits() != 32 ||
          component < element->GetStartCol() ||
          component >= element->GetStartCol() + element->GetCols())
        continue;
      if (opcode == DXIL::OpCode::StoreOutput && dm.GetShaderModel()->IsGS() &&
          element->GetOutputStream() != base.GetOutputStream())
        continue;
      Type *elementType = element->GetCompType().IsFloatTy() ? Type::getFloatTy(context) :
          Type::getInt32Ty(context);
      Function *op = dm.GetOP()->GetOpFunc(opcode, elementType);
      for (unsigned row = 0; row < element->GetRows(); ++row) {
        const int index = element->GetStartRow() + int(row);
        if (!registers.insert(index).second)
          throw std::runtime_error("signature elements share a register component");
        auto *block = BasicBlock::Create(context, "dynamic.row.case", head->getParent(), tail);
        IRBuilder<> b(block);
        SmallVector<Value *, 6> args(call->arg_operands().begin(), call->arg_operands().end());
        args[1] = b.getInt32(element->GetID());
        args[2] = b.getInt32(row);
        args[3] = b.getInt8(uint8_t(component - element->GetStartCol()));
        if (store) args[4] = b.CreateBitCast(args[4], elementType);
        auto *result = b.CreateCall(op, args);
        result->setDebugLoc(call->getDebugLoc());
        if (value) value->addIncoming(b.CreateBitCast(result, type), block);
        b.CreateBr(tail);
        cases->addCase(b.getInt32(uint32_t(index)), block);
      }
    }
    if (value) call->replaceAllUsesWith(value);
    call->eraseFromParent();
  }
  return !accesses.empty();
}

extern "C" int ScorpiLowerDynamicRegisterRows(const void *code, size_t size,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!binary || !binary_size) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  try {
    using namespace llvm;
    using namespace hlsl;
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const DxilContainerHeader *>(normalized.data());
    if (!IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid dynamic-row shader container");
    auto *program = GetDxilProgramHeader(container, DFCC_DXIL);
    if (!program) throw std::runtime_error("missing dynamic-row DXIL program");
    LLVMContext context;
    auto source = MemoryBuffer::getMemBuffer(StringRef(GetDxilBitcodeData(program),
        GetDxilBitcodeSize(program)), "dynamic-row", false);
    auto parsed = parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid dynamic-row DXIL bitcode");
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm) throw std::runtime_error("missing dynamic-row DXIL module");
    if (dm->GetShaderModel()->IsCS() || !LowerDynamicRegisterRows(*dm))
      return SCORPI_DXBC_TO_DXIL_OK;
    if (verifyModule(*parsed.get())) throw std::runtime_error("invalid dynamic-row lowering IR");
    dm->GetSerializedViewIdState().clear();
    DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    CComPtr<AbstractMemoryStream> bitcode, output;
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); WriteBitcodeToFile(parsed.get().get(), stream); }
    SerializeDxilContainerForModule(dm, bitcode, nullptr, output, StringRef(), SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("dynamic-row output allocation failed");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset = uint32_t(offsetof(DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + hashOffset,
        header->ContainerSizeInBytes - hashOffset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what()); return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "unexpected dynamic-row lowering failure"); return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiLowerViewId(const void *code, size_t size, uint32_t view_id,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!binary || !binary_size || view_id >= 4) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  try {
    using namespace llvm;
    using namespace hlsl;
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const DxilContainerHeader *>(normalized.data());
    if (!IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid view-ID shader container");
    // SFI0 records SV_ViewID use; skip the bitcode parse for every other shader.
    if (const auto *features = GetDxilPartByType(container, DFCC_FeatureInfo))
      if (features->PartSize >= sizeof(DxilShaderFeatureInfo) &&
          !(reinterpret_cast<const DxilShaderFeatureInfo *>(GetDxilPartData(features))->FeatureFlags &
              DXIL::ShaderFeatureInfo_ViewID))
        return SCORPI_DXBC_TO_DXIL_OK;
    auto *program = GetDxilProgramHeader(container, DFCC_DXIL);
    if (!program) throw std::runtime_error("missing view-ID DXIL program");
    LLVMContext context;
    auto source = MemoryBuffer::getMemBuffer(StringRef(GetDxilBitcodeData(program),
        GetDxilBitcodeSize(program)), "view-id", false);
    auto parsed = parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid view-ID DXIL bitcode");
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm) throw std::runtime_error("missing view-ID DXIL module");
    std::vector<Function *> declarations;
    for (auto &f : *parsed.get())
      if (f.isDeclaration() && f.getName().startswith("dx.op.viewID")) declarations.push_back(&f);
    if (declarations.empty()) return SCORPI_DXBC_TO_DXIL_OK;
    for (auto *f : declarations) {
      for (auto it = f->user_begin(); it != f->user_end();) {
        auto *call = dyn_cast<CallInst>(*it++);
        if (!call || call->getType() != Type::getInt32Ty(context))
          throw std::runtime_error("unexpected SV_ViewID use");
        call->replaceAllUsesWith(ConstantInt::get(call->getType(), view_id));
        call->eraseFromParent();
      }
      f->eraseFromParent();
    }
    if (verifyModule(*parsed.get())) throw std::runtime_error("invalid view-ID lowering IR");
    // The shader no longer reads SV_ViewID: drop the flag and the per-view
    // output dependency tables that only describe that input.
    dm->m_ShaderFlags.SetViewID(false);
    dm->GetSerializedViewIdState().clear();
    DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    CComPtr<AbstractMemoryStream> bitcode, output;
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); WriteBitcodeToFile(parsed.get().get(), stream); }
    SerializeDxilContainerForModule(dm, bitcode, nullptr, output, StringRef(), SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("view-ID output allocation failed");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset = uint32_t(offsetof(DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + hashOffset,
        header->ContainerSizeInBytes - hashOffset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what()); return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "unexpected view-ID lowering failure"); return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiApplyViewInstanceLocation(const void *code, size_t size,
    uint32_t render_target_array_index, uint32_t viewport_array_index,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!binary || !binary_size || viewport_array_index >= 16 || render_target_array_index >= 2048)
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  try {
    using namespace llvm;
    using namespace hlsl;
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const DxilContainerHeader *>(normalized.data());
    if (!IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid view-instance shader container");
    auto *program = GetDxilProgramHeader(container, DFCC_DXIL);
    if (!program) throw std::runtime_error("missing view-instance DXIL program");
    LLVMContext context;
    auto source = MemoryBuffer::getMemBuffer(StringRef(GetDxilBitcodeData(program),
        GetDxilBitcodeSize(program)), "view-instance", false);
    auto parsed = parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid view-instance DXIL bitcode");
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm) throw std::runtime_error("missing view-instance DXIL module");
    const auto *model = dm->GetShaderModel();
    if (!model->IsVS() && !model->IsDS() && !model->IsGS())
      throw std::runtime_error("view-instance locations require a vertex, domain or geometry shader");
    Function *entry = dm->GetEntryFunction();
    if (!entry) throw std::runtime_error("missing view-instance entry point");
    Type *i32 = Type::getInt32Ty(context);
    auto *store = dm->GetOP()->GetOpFunc(DXIL::OpCode::StoreOutput, i32);
    auto &signature = dm->GetOutputSignature();
    // Stores of new outputs precede every vertex emission (GS) or return.
    std::vector<Instruction *> points;
    for (auto &block : *entry) for (auto &inst : block) {
      if (isa<ReturnInst>(inst) && !model->IsGS()) points.push_back(&inst);
      if (auto *call = dyn_cast<CallInst>(&inst)) {
        auto *op = call->getNumArgOperands() ? dyn_cast<ConstantInt>(call->getArgOperand(0)) : nullptr;
        if (model->IsGS() && op && call->getCalledFunction() &&
            call->getCalledFunction()->getName().startswith("dx.op.") &&
            (op->getZExtValue() == unsigned(DXIL::OpCode::EmitStream) ||
             op->getZExtValue() == unsigned(DXIL::OpCode::EmitThenCutStream))) points.push_back(call);
      }
    }
    const struct { DXIL::SemanticKind kind; const char *name; uint32_t value; } locations[] = {
      {DXIL::SemanticKind::RenderTargetArrayIndex, "SV_RenderTargetArrayIndex", render_target_array_index},
      {DXIL::SemanticKind::ViewPortArrayIndex, "SV_ViewportArrayIndex", viewport_array_index},
    };
    // Every view writes both indices, zero included: all views of one
    // pipeline share an output interface. A Metal render encoder that
    // switches between mesh pipelines with and without these outputs can
    // drop the later draw's primitives (D3D12 ViewInstancing conformance).
    for (const auto &location : locations) {
      const DxilSignatureElement *existing = nullptr;
      for (const auto &e : signature.GetElements()) if (e->GetKind() == location.kind) existing = e.get();
      if (existing && !location.value) continue;
      if (existing) {
        // The location offsets the shader's own index (32-bit wrapping add).
        for (auto &block : *entry) for (auto &inst : block) {
          auto *call = dyn_cast<CallInst>(&inst);
          auto *op = call && call->getNumArgOperands() ? dyn_cast<ConstantInt>(call->getArgOperand(0)) : nullptr;
          auto *id = op && op->getZExtValue() == unsigned(DXIL::OpCode::StoreOutput) ?
              dyn_cast<ConstantInt>(call->getArgOperand(1)) : nullptr;
          if (!id || id->getZExtValue() != existing->GetID()) continue;
          if (!call->getArgOperand(4)->getType()->isIntegerTy(32))
            throw std::runtime_error("unexpected view-instance index type");
          IRBuilder<> at(call);
          call->setArgOperand(4, at.CreateAdd(call->getArgOperand(4), at.getInt32(location.value)));
        }
        continue;
      }
      unsigned row = 0;
      for (const auto &e : signature.GetElements())
        if (e->GetStartRow() >= 0) row = std::max(row, unsigned(e->GetStartRow()) + e->GetRows());
      if (row >= 32) throw std::runtime_error("no output row for view-instance location");
      auto element = signature.CreateElement();
      element->Initialize(location.name, CompType::getU32(),
          InterpolationMode(InterpolationMode::Kind::Constant), 1, 1, int(row), 0,
          DxilSignatureElement::kUndefinedID, std::vector<unsigned>{0});
      element->SetKind(location.kind);
      element->SetUsageMask(1);
      if (model->IsGS()) element->SetOutputStream(0);
      const unsigned id = signature.AppendElement(std::move(element));
      for (auto *point : points) {
        IRBuilder<> at(point);
        at.CreateCall(store, {at.getInt32(unsigned(DXIL::OpCode::StoreOutput)), at.getInt32(id),
            at.getInt32(0), at.getInt8(0), at.getInt32(location.value)});
      }
    }
    if (!model->IsGS()) dm->m_ShaderFlags.SetViewportAndRTArrayIndex(true);
    if (verifyModule(*parsed.get())) throw std::runtime_error("invalid view-instance location IR");
    dm->GetSerializedViewIdState().clear();
    DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    CComPtr<AbstractMemoryStream> bitcode, output;
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); WriteBitcodeToFile(parsed.get().get(), stream); }
    SerializeDxilContainerForModule(dm, bitcode, nullptr, output, StringRef(), SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("view-instance output allocation failed");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset = uint32_t(offsetof(DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + hashOffset,
        header->ContainerSizeInBytes - hashOffset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what()); return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "unexpected view-instance location failure"); return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiCreateSignedRenderTargetShader(const void *code, size_t size,
    uint32_t signed_targets, void **binary, size_t *binary_size,
    char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!binary || !binary_size || (signed_targets & ~255u))
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  if (!signed_targets) return SCORPI_DXBC_TO_DXIL_OK;
  try {
    using namespace llvm;
    using namespace hlsl;
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const DxilContainerHeader *>(normalized.data());
    if (!IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid signed-target shader container");
    auto *program = GetDxilProgramHeader(container, DFCC_DXIL);
    if (!program) throw std::runtime_error("missing signed-target DXIL program");
    LLVMContext context;
    auto source = MemoryBuffer::getMemBuffer(StringRef(GetDxilBitcodeData(program),
        GetDxilBitcodeSize(program)), "signed-targets", false);
    auto parsed = parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid signed-target DXIL bitcode");
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm || !dm->GetShaderModel()->IsPS()) throw std::runtime_error("signed targets require a pixel shader");
    auto selected = [&](const DxilSignatureElement &e, unsigned row) {
      return e.GetKind() == DXIL::SemanticKind::Target &&
          row < e.GetSemanticIndexVec().size() && e.GetSemanticIndexVec()[row] < 8 &&
          (signed_targets & (1u << e.GetSemanticIndexVec()[row]));
    };
    bool changed = false;
    for (const auto &e : dm->GetOutputSignature().GetElements())
      for (unsigned row = 0; row < e->GetRows(); ++row)
        changed |= selected(*e, row) && !(e->GetCompType() == CompType::getI32());
    if (!changed) return SCORPI_DXBC_TO_DXIL_OK;

    DxilSignature original(dm->GetOutputSignature());
    auto &signature = dm->GetOutputSignature(); signature.ClearElements();
    struct Group { unsigned first, count, id; bool signed_type; };
    std::vector<std::vector<Group>> groups(original.GetElements().size());
    for (const auto &e : original.GetElements()) {
      if (e->GetID() >= groups.size()) throw std::runtime_error("invalid output signature ID");
      for (unsigned first = 0; first < e->GetRows();) {
        const auto type = selected(*e, first) ? CompType::getI32() : e->GetCompType();
        unsigned end = first + 1;
        while (end < e->GetRows() &&
            (selected(*e, end) ? CompType::getI32() : e->GetCompType()) == type) ++end;
        auto copy = signature.CreateElement();
        const auto &indices = e->GetSemanticIndexVec();
        if (end > indices.size()) throw std::runtime_error("invalid output semantic rows");
        std::vector<unsigned> subset(indices.begin() + first, indices.begin() + end);
        copy->Initialize(e->GetName(), type, *e->GetInterpolationMode(), end-first,
            e->GetCols(), e->GetStartRow()+int(first), e->GetStartCol(),
            DxilSignatureElement::kUndefinedID, subset);
        copy->SetKind(e->GetKind()); copy->SetUsageMask(e->GetUsageMask());
        groups[e->GetID()].push_back({first,end-first,signature.AppendElement(std::move(copy)),type==CompType::getI32()});
        first = end;
      }
    }
    std::vector<CallInst *> stores;
    for (auto &f : *parsed.get()) for (auto &block : f) for (auto &inst : block)
      if (auto *call = dyn_cast<CallInst>(&inst)) {
        auto *fn = call->getCalledFunction();
        auto *op = call->getNumArgOperands() ? dyn_cast<ConstantInt>(call->getArgOperand(0)) : nullptr;
        if (fn && fn->getName().startswith("dx.op.storeOutput.") && op &&
            op->getZExtValue() == unsigned(DXIL::OpCode::StoreOutput)) stores.push_back(call);
      }
    for (auto *call : stores) {
      auto *id = dyn_cast<ConstantInt>(call->getArgOperand(1));
      if (!id || id->getZExtValue() >= groups.size()) throw std::runtime_error("invalid output store ID");
      const auto &ranges = groups[id->getZExtValue()];
      auto emit = [&](IRBuilder<> &at, const Group &g, Value *row) {
        Value *value = call->getArgOperand(4);
        if (g.signed_type && !value->getType()->isIntegerTy(32)) {
          if (!value->getType()->isFloatTy()) throw std::runtime_error("signed RTV exports require 32-bit registers");
          value = at.CreateBitCast(value, at.getInt32Ty());
        }
        auto *store = at.CreateCall(dm->GetOP()->GetOpFunc(DXIL::OpCode::StoreOutput,value->getType()),
            {call->getArgOperand(0),at.getInt32(g.id),at.CreateSub(row,at.getInt32(g.first)),call->getArgOperand(3),value});
        store->setDebugLoc(call->getDebugLoc());
      };
      auto *row = call->getArgOperand(2);
      if (auto *constant = dyn_cast<ConstantInt>(row)) {
        bool found = false;
        for (const auto &g : ranges) if (constant->getZExtValue() >= g.first &&
            constant->getZExtValue()-g.first < g.count) { IRBuilder<> at(call); emit(at,g,row); found=true; break; }
        if (!found) throw std::runtime_error("invalid output store row");
      } else if (ranges.size() == 1) { IRBuilder<> at(call); emit(at,ranges[0],row); }
      else {
        // A dynamically indexed output array may span different RTV types.
        // Preserve the selected row and issue exactly one typed store.
        auto *before=call->getParent(), *after=before->splitBasicBlock(call,"rt.continue");
        before->getTerminator()->eraseFromParent();
        auto *branch=SwitchInst::Create(row,after,original.GetElement(id->getZExtValue()).GetRows(),before);
        for (const auto &g : ranges) {
          auto *block=BasicBlock::Create(context,"rt.store",before->getParent(),after);
          IRBuilder<> at(block); emit(at,g,row); at.CreateBr(after);
          for (unsigned i=0;i<g.count;++i) branch->addCase(at.getInt32(g.first+i),block);
        }
      }
      call->eraseFromParent();
    }
    if (verifyModule(*parsed.get())) throw std::runtime_error("invalid signed-target lowering IR");
    dm->GetSerializedViewIdState().clear();
    DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    CComPtr<AbstractMemoryStream> bitcode, output;
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); WriteBitcodeToFile(parsed.get().get(), stream); }
    SerializeDxilContainerForModule(dm, bitcode, nullptr, output, StringRef(), SerializeDxilFlags::None);
    auto *result=std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("signed-target output allocation failed");
    std::memcpy(result,output->GetPtr(),output->GetPtrSize());
    auto *header=static_cast<DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset=uint32_t(offsetof(DxilContainerHeader,Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result)+hashOffset,
        header->ContainerSizeInBytes-hashOffset,header->Hash.Digest);
    *binary=result; *binary_size=output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error,error_size,exception.what()); return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error,error_size,"unexpected signed-target conversion failure");return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiInspectOutputCoverage(const void *code, size_t size,
    const void *metadata, size_t metadata_size, int *writes_coverage) {
  if (!code || !size || !writes_coverage)
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *writes_coverage = 0;
  try {
    DxcMallocScope malloc_scope;
    auto binary = ConvertToDxilBinary(code, size, metadata, metadata_size);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(binary.data());
    if (!hlsl::IsValidDxilContainer(container, binary.size()))
      return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    const auto *part = hlsl::GetDxilPartByType(container, hlsl::DFCC_OutputSignature);
    if (!part) {
      // The D3D12 DDI can supply the program without container signature
      // parts. Its DXIL metadata still declares the original PS outputs.
      const auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
      if (!program) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
      llvm::LLVMContext context;
      auto source = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
          hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)),
          "output-coverage", false);
      auto parsed = llvm::parseBitcodeFile(source->getMemBufferRef(), context);
      if (!parsed) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
      auto *module = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
      if (!module) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
      for (const auto &element : module->GetOutputSignature().GetElements())
        if (element->GetKind() == hlsl::DXIL::SemanticKind::Coverage) {
          *writes_coverage = 1;
          break;
        }
      return SCORPI_DXBC_TO_DXIL_OK;
    }
    if (part->PartSize < sizeof(hlsl::DxilProgramSignature))
      return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    hlsl::DxilProgramSignature signature;
    const auto *data = hlsl::GetDxilPartData(part);
    std::memcpy(&signature, data, sizeof(signature));
    if (signature.ParamOffset < sizeof(signature) || signature.ParamOffset > part->PartSize ||
        signature.ParamCount > (part->PartSize - signature.ParamOffset) /
            sizeof(hlsl::DxilProgramSignatureElement))
      return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    for (uint32_t i = 0; i < signature.ParamCount; ++i) {
      hlsl::DxilProgramSignatureElement element;
      std::memcpy(&element, data + signature.ParamOffset + i * sizeof(element), sizeof(element));
      if (element.SystemValue == hlsl::DxilProgramSigSemantic::Coverage) {
        *writes_coverage = 1;
        break;
      }
    }
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (...) { return SCORPI_DXBC_TO_DXIL_INVALID_SHADER; }
}

namespace {
uint32_t InspectDxbcRasterizer(const void *code, size_t size) {
  // Inspect declarations/opcodes with the converter's own token parser. Do not
  // convert every D3D11 shader into DXIL merely to choose its variant key.
  const auto *tokens = ValidateShaderTokenStream(code, size);
  D3D10ShaderBinary::CShaderCodeParser parser(tokens);
  D3D10ShaderBinary::CInstruction instruction;
  uint32_t requirements = 0;
  while (!parser.EndOfShader()) {
    const auto offset = parser.CurrentTokenOffset();
    const auto opcode = DECODE_D3D10_SB_OPCODE_TYPE(tokens[offset]);
    uint32_t length = DECODE_D3D10_SB_TOKENIZED_INSTRUCTION_LENGTH(tokens[offset]);
    if (opcode == D3D10_SB_OPCODE_CUSTOMDATA ||
        ((opcode == D3D11_SB_OPCODE_DCL_INTERFACE ||
          opcode == D3D11_SB_OPCODE_DCL_FUNCTION_TABLE) &&
         DECODE_IS_D3D10_SB_OPCODE_EXTENDED(tokens[offset]))) {
      if (tokens[1] - offset < 2) throw std::runtime_error("truncated DXBC instruction");
      length = tokens[offset + 1];
    }
    if (!length || length > tokens[1] - offset)
      throw std::runtime_error("invalid DXBC instruction length");
    switch (opcode) {
    case D3D10_SB_OPCODE_DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY: {
      const auto topology=DECODE_D3D10_SB_GS_OUTPUT_PRIMITIVE_TOPOLOGY(tokens[offset]);
      if(topology==D3D10_SB_PRIMITIVE_TOPOLOGY_TRIANGLELIST ||
          topology==D3D10_SB_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP)
        requirements|=SCORPI_RASTERIZER_OUTPUT_TRIANGLES;
      break;
    }
    case D3D11_SB_OPCODE_DCL_TESS_OUTPUT_PRIMITIVE: {
      const auto primitive=DECODE_D3D11_SB_TESS_OUTPUT_PRIMITIVE(tokens[offset]);
      if(primitive==D3D11_SB_TESSELLATOR_OUTPUT_TRIANGLE_CW ||
          primitive==D3D11_SB_TESSELLATOR_OUTPUT_TRIANGLE_CCW)
        requirements|=SCORPI_RASTERIZER_OUTPUT_TRIANGLES;
      break;
    }
    case D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_TYPED:
    case D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_RAW:
    case D3D11_SB_OPCODE_DCL_UNORDERED_ACCESS_VIEW_STRUCTURED:
      if (tokens[offset] & D3D11_SB_RASTERIZER_ORDERED_ACCESS)
        requirements |= SCORPI_RASTERIZER_ORDERED_VIEWS;
      break;
    case D3D10_1_SB_OPCODE_SAMPLE_INFO:
    case D3D10_1_SB_OPCODE_SAMPLE_POS:
    case D3D10_SB_OPCODE_DCL_INPUT:
    case D3D10_SB_OPCODE_DCL_INPUT_PS:
    case D3D10_SB_OPCODE_DCL_INPUT_PS_SIV:
    case D3D10_SB_OPCODE_DCL_INPUT_PS_SGV:
    case D3D10_SB_OPCODE_DCL_OUTPUT:
      if (length < 2) throw std::runtime_error("truncated DXBC rasterizer operand");
      parser.ParseInstruction(&instruction);
      if (parser.CurrentTokenOffset() != offset + length)
        throw std::runtime_error("invalid DXBC rasterizer instruction");
      if (opcode == D3D10_SB_OPCODE_DCL_OUTPUT) {
        const auto type=instruction.m_Operands[0].OperandType();
        if(type==D3D10_SB_OPERAND_TYPE_OUTPUT_DEPTH || type==D3D11_SB_OPERAND_TYPE_OUTPUT_DEPTH_LESS_EQUAL ||
            type==D3D11_SB_OPERAND_TYPE_OUTPUT_DEPTH_GREATER_EQUAL) requirements|=SCORPI_RASTERIZER_OUTPUT_DEPTH;
      } else if (opcode == D3D10_1_SB_OPCODE_SAMPLE_INFO) {
        if (instruction.m_Operands[1].OperandType() == D3D10_SB_OPERAND_TYPE_RASTERIZER)
          requirements |= SCORPI_RASTERIZER_SAMPLE_COUNT;
      } else if (opcode == D3D10_1_SB_OPCODE_SAMPLE_POS) {
        if (instruction.m_Operands[1].OperandType() == D3D10_SB_OPERAND_TYPE_RASTERIZER)
          requirements |= SCORPI_RASTERIZER_SAMPLE_POSITION;
      } else {
        if (instruction.m_Operands[0].OperandType() == D3D11_SB_OPERAND_TYPE_INPUT_COVERAGE_MASK)
          requirements |= SCORPI_RASTERIZER_INPUT_COVERAGE;
        if (opcode == D3D10_SB_OPCODE_DCL_INPUT_PS || opcode == D3D10_SB_OPCODE_DCL_INPUT_PS_SIV) {
          const auto mode = DECODE_D3D10_SB_INPUT_INTERPOLATION_MODE(tokens[offset]);
          if (mode == D3D10_SB_INTERPOLATION_LINEAR_CENTROID ||
              mode == D3D10_SB_INTERPOLATION_LINEAR_NOPERSPECTIVE_CENTROID)
            requirements |= SCORPI_RASTERIZER_CENTROID;
        }
      }
      break;
    case D3D11_SB_OPCODE_EVAL_CENTROID:
      requirements |= SCORPI_RASTERIZER_CENTROID;
      break;
    default: break;
    }
    parser.SetCurrentTokenOffset(offset + length);
  }
  return requirements;
}

std::vector<llvm::CallInst *> RasterizerSampleCountCalls(llvm::Module &module) {
  std::vector<llvm::CallInst *> calls;
  for (auto &function : module) {
    if (!function.getName().startswith("dx.op.renderTargetGetSampleCount"))
      continue;
    for (auto *user : function.users()) {
      auto *call = llvm::dyn_cast<llvm::CallInst>(user);
      auto *opcode = call && call->getNumArgOperands() == 1
          ? llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0)) : nullptr;
      if (!call || call->getCalledFunction() != &function || !opcode ||
          opcode->getZExtValue() != unsigned(hlsl::DXIL::OpCode::RenderTargetGetSampleCount) ||
          !call->getType()->isIntegerTy(32))
        throw std::runtime_error("invalid rasterizer sample-count instruction");
      calls.push_back(call);
    }
  }
  return calls;
}

std::vector<llvm::CallInst *> RasterizerSamplePositionCalls(llvm::Module &module) {
  std::vector<llvm::CallInst *> calls;
  for (auto &function : module) {
    if (!function.getName().startswith("dx.op.renderTargetGetSamplePosition"))
      continue;
    for (auto *user : function.users()) {
      auto *call = llvm::dyn_cast<llvm::CallInst>(user);
      auto *opcode = call && call->getNumArgOperands() == 2
          ? llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0)) : nullptr;
      if (!call || call->getCalledFunction() != &function || !opcode ||
          opcode->getZExtValue() != unsigned(hlsl::DXIL::OpCode::RenderTargetGetSamplePosition) ||
          !call->getType()->isStructTy() || call->getType()->getStructNumElements() != 2)
        throw std::runtime_error("invalid rasterizer sample-position instruction");
      calls.push_back(call);
    }
  }
  return calls;
}

// D3D's standard sample position, in pixels about the center, of sample
// `index` in a pattern of `count` samples: (0, 0) outside the pattern.
// Metal's default positions equal these patterns.
llvm::Value *StandardSamplePosition(llvm::IRBuilder<> &at, llvm::Value *count,
    llvm::Value *index, unsigned axis) {
  // Sixteenths of a pixel about its center.
  static const int8_t two[2][2] = {{4, 4}, {-4, -4}};
  static const int8_t four[4][2] = {{-2, -6}, {6, -2}, {-6, 2}, {2, 6}};
  static const int8_t eight[8][2] = {{1, -3}, {-1, 3}, {5, 1}, {-3, -5},
      {-5, 5}, {-7, -1}, {3, 7}, {7, -7}};
  static const int8_t sixteen[16][2] = {{1, 1}, {-1, -3}, {-3, 2}, {4, -1},
      {-5, -2}, {2, 5}, {5, 3}, {3, -5}, {-2, 6}, {0, -7}, {-4, -6}, {-6, 4},
      {-8, 0}, {7, -4}, {6, 7}, {-7, -8}};
  static const struct { uint32_t count; const int8_t (*positions)[2]; } patterns[] = {
      {2, two}, {4, four}, {8, eight}, {16, sixteen}};
  llvm::Value *offset = at.getInt32(0);
  for (const auto &pattern : patterns) {
    auto *selected = at.CreateICmpEQ(count, at.getInt32(pattern.count));
    for (uint32_t i = 0; i < pattern.count; ++i)
      offset = at.CreateSelect(at.CreateAnd(selected, at.CreateICmpEQ(index, at.getInt32(i))),
          at.getInt32(uint32_t(int32_t(pattern.positions[i][axis]))), offset);
  }
  return at.CreateFMul(at.CreateSIToFP(offset, at.getFloatTy()),
      llvm::ConstantFP::get(at.getFloatTy(), 1.0 / 16));
}

// Replace a sample-position result, read only through extractvalue, by its axes.
void ReplaceSamplePosition(llvm::CallInst *call, llvm::Value *const axes[2]) {
  for (auto user = call->user_begin(); user != call->user_end();) {
    auto *extract = llvm::dyn_cast<llvm::ExtractValueInst>(*user++);
    if (!extract || extract->getNumIndices() != 1 || *extract->idx_begin() > 1)
      throw std::runtime_error("unexpected sample-position use");
    extract->replaceAllUsesWith(axes[*extract->idx_begin()]);
    extract->eraseFromParent();
  }
  call->eraseFromParent();
}

// MSC has no RenderTargetGetSamplePosition. Fold the render target's pattern:
// D3D's standard positions or the pixel center.
void LowerRasterizerSamplePositions(const std::vector<llvm::CallInst *> &calls,
    uint32_t samples, bool center) {
  for (auto *call : calls) {
    llvm::IRBuilder<> at(call);
    // Every sample of a center pattern reads (0, 0), as no pattern does.
    auto *count = at.getInt32(center ? 0 : samples);
    llvm::Value *axes[2];
    for (unsigned axis = 0; axis < 2; ++axis)
      axes[axis] = StandardSamplePosition(at, count, call->getArgOperand(1), axis);
    ReplaceSamplePosition(call, axes);
  }
}

bool LowerPixelRasterizer(hlsl::DxilModule &dm, uint32_t samples,
    uint32_t forced_samples, uint32_t sample_mask, bool &native_centroid) {
  using namespace llvm;
  using namespace hlsl;
  if (!dm.GetShaderModel()->IsPS()) return false;
  const uint32_t all = samples == 32 ? UINT32_MAX : (1u << samples) - 1;
  // Native centroid already handles the full-mask case. Forced rasterization
  // also ignores the output sample mask when choosing its centroid location.
  const bool correct_centroid = !forced_samples && samples > 1 && (sample_mask & all) != all;
  std::vector<unsigned> centroid_ids;
  for (const auto &element : dm.GetInputSignature().GetElements())
    if (element->GetInterpolationMode()->IsAnyCentroid())
      centroid_ids.push_back(element->GetID());
  struct Work { CallInst *call; bool coverage; bool load; };
  std::vector<Work> work;
  for (auto &function : *dm.GetModule()) for (auto &block : function) for (auto &inst : block) {
    auto *call = dyn_cast<CallInst>(&inst);
    if (!call || !call->getCalledFunction() || !call->getNumArgOperands() ||
        !call->getCalledFunction()->getName().startswith("dx.op.")) continue;
    auto *opcode = dyn_cast<ConstantInt>(call->getArgOperand(0));
    if (!opcode) continue;
    const auto op = static_cast<DXIL::OpCode>(opcode->getZExtValue());
    bool centroid = op == DXIL::OpCode::EvalCentroid;
    if (op == DXIL::OpCode::LoadInput && call->getNumArgOperands() >= 4)
      if (auto *id = dyn_cast<ConstantInt>(call->getArgOperand(1)))
        centroid = std::find(centroid_ids.begin(), centroid_ids.end(), id->getZExtValue()) != centroid_ids.end();
    const bool coverage = op == DXIL::OpCode::Coverage && forced_samples == 1;
    if ((centroid && correct_centroid) || coverage)
      work.push_back({call, coverage, op == DXIL::OpCode::LoadInput});
  }
  bool changed = false;
  auto *ops = dm.GetOP();
  for (const auto &item : work) {
    auto *call = item.call;
    IRBuilder<> at(call);
    if (item.coverage) {
      // Coincident native samples broadcast a single forced rasterizer sample.
      // D3D input coverage still contains exactly one logical coverage bit.
      auto *raw = at.CreateCall(call->getCalledFunction(), {call->getArgOperand(0)});
      auto *logical = at.CreateZExt(at.CreateICmpNE(raw, at.getInt32(0)), at.getInt32Ty());
      call->replaceAllUsesWith(logical);
      call->eraseFromParent();
      changed = true;
      continue;
    }
    // MSC masks dx.op.coverage before exposing it to the shader. Preserve
    // native masking/discard behavior and select the centroid later in AIR,
    // where the unmasked sample-mask input remains available. An explicit
    // evaluation makes an ordinary centroid input a native interpolant.
    native_centroid = true;
    if (item.load) {
      auto *value = at.CreateCall(ops->GetOpFunc(DXIL::OpCode::EvalCentroid, call->getType()),
          {at.getInt32(unsigned(DXIL::OpCode::EvalCentroid)), call->getArgOperand(1),
           call->getArgOperand(2), call->getArgOperand(3)});
      call->replaceAllUsesWith(value);
      call->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}
}

extern "C" int ScorpiInspectRasterizerRequirements(const void *code, size_t size,
    const void *metadata, size_t metadata_size, uint32_t *requirements) {
  if (!code || !size || !requirements || (!metadata && metadata_size))
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *requirements = 0;
  try {
    DxcMallocScope malloc_scope;
    const hlsl::DxilProgramHeader *program = nullptr;
    if (const auto *container = hlsl::IsDxilContainerLike(code, size)) {
      if (!hlsl::IsValidDxilContainer(container, size))
        return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
      program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
      if (!program) {
        auto *part = hlsl::GetDxilPartByType(container,
            static_cast<hlsl::DxilFourCC>(hlsl::DXBC_GenericShaderEx));
        if (!part) part = hlsl::GetDxilPartByType(container,
            static_cast<hlsl::DxilFourCC>(hlsl::DXBC_GenericShader));
        if (!part) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
        *requirements = InspectDxbcRasterizer(hlsl::GetDxilPartData(part), part->PartSize);
        return SCORPI_DXBC_TO_DXIL_OK;
      }
    } else if (IsDxilProgram(code, size)) {
      program = static_cast<const hlsl::DxilProgramHeader *>(code);
    } else {
      *requirements = InspectDxbcRasterizer(code, size);
      return SCORPI_DXBC_TO_DXIL_OK;
    }
    llvm::LLVMContext context;
    auto source = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)),
        "sample-count-inspection", false);
    // Load signatures/symbols, not instruction bodies, for ordinary DXIL.
    auto parsed = llvm::getLazyBitcodeModule(std::move(source), context);
    if (!parsed) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    bool declared = false;
    for (auto &function : *parsed.get())
      declared |= function.getName().startswith("dx.op.renderTargetGetSampleCount") ||
          function.getName().startswith("dx.op.renderTargetGetSamplePosition") ||
          function.getName().startswith("dx.op.evalCentroid.") ||
          function.getName().startswith("dx.op.coverage.");
    const auto kind=hlsl::GetVersionShaderType(program->ProgramVersion);
    const bool pixel = kind==hlsl::DXIL::ShaderKind::Pixel;
    const bool topology = kind==hlsl::DXIL::ShaderKind::Geometry ||
        kind==hlsl::DXIL::ShaderKind::Hull || kind==hlsl::DXIL::ShaderKind::Mesh;
    if (!declared && !pixel && !topology) return SCORPI_DXBC_TO_DXIL_OK;
    auto &module = *parsed.get();
    auto *bindless_annotations = pixel && module.getFunction("dx.op.createHandleFromHeap")
        ? module.getFunction("dx.op.annotateHandle") : nullptr;
    if ((declared || bindless_annotations) && module.materializeAllPermanently())
      return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    if (declared && !RasterizerSampleCountCalls(module).empty())
      *requirements |= SCORPI_RASTERIZER_SAMPLE_COUNT;
    if (declared && !RasterizerSamplePositionCalls(module).empty())
      *requirements |= SCORPI_RASTERIZER_SAMPLE_POSITION;
    // Heap-indexed ROVs carry their ordering flag on the handle annotation.
    // They need not have an entry in the shader's UAV declaration table.
    if (bindless_annotations) {
      for (auto *user : bindless_annotations->users()) {
        const auto *call = llvm::dyn_cast<llvm::CallInst>(user);
        if (!call || call->getNumArgOperands() != 3) continue;
        const auto *properties = llvm::dyn_cast<llvm::Constant>(call->getArgOperand(2));
        const auto *flags = properties
            ? llvm::dyn_cast_or_null<llvm::ConstantInt>(properties->getAggregateElement(0u)) : nullptr;
        if (!flags || flags->getBitWidth() != 32) continue;
        hlsl::DxilResourceProperties resource;
        resource.RawDword0 = static_cast<uint32_t>(flags->getZExtValue());
        if (resource.Basic.IsUAV && resource.Basic.IsROV) {
          *requirements |= SCORPI_RASTERIZER_ORDERED_VIEWS;
          break;
        }
      }
    }
    if (topology) {
      hlsl::DxilMDHelper helper(&module,
          std::unique_ptr<hlsl::DxilExtraPropertyHelper>(new hlsl::DxilExtraPropertyHelper(&module)));
      const auto *entries=helper.GetDxilEntryPoints();
      if(!entries || entries->getNumOperands()!=1) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
      llvm::Function *entry=nullptr;std::string name;
      const llvm::MDOperand *signatures=nullptr,*resources=nullptr,*properties=nullptr;
      helper.GetDxilEntryPoint(entries->getOperand(0),entry,name,signatures,resources,properties);
      auto *values=properties?llvm::dyn_cast_or_null<llvm::MDNode>(properties->get()):nullptr;
      if(values) for(unsigned i=0;i+1<values->getNumOperands();i+=2) {
        const auto tag=helper.ConstMDToUint32(values->getOperand(i));
        auto *state=llvm::dyn_cast_or_null<llvm::MDNode>(values->getOperand(i+1));
        unsigned index=0;
        if(kind==hlsl::DXIL::ShaderKind::Geometry && tag==hlsl::DxilMDHelper::kDxilGSStateTag)
          index=hlsl::DxilMDHelper::kDxilGSStateOutputStreamTopology;
        else if(kind==hlsl::DXIL::ShaderKind::Hull && tag==hlsl::DxilMDHelper::kDxilHSStateTag)
          index=hlsl::DxilMDHelper::kDxilHSStateTessellatorOutputPrimitive;
        else if(kind==hlsl::DXIL::ShaderKind::Mesh && tag==hlsl::DxilMDHelper::kDxilMSStateTag)
          index=hlsl::DxilMDHelper::kDxilMSStateOutputTopology;
        else continue;
        if(!state || state->getNumOperands()<=index) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
        const auto output=helper.ConstMDToUint32(state->getOperand(index));
        const bool triangles=kind==hlsl::DXIL::ShaderKind::Geometry ?
            output==unsigned(hlsl::DXIL::PrimitiveTopology::TriangleList) || output==unsigned(hlsl::DXIL::PrimitiveTopology::TriangleStrip) :
            kind==hlsl::DXIL::ShaderKind::Hull ? output==unsigned(hlsl::DXIL::TessellatorOutputPrimitive::TriangleCW) ||
                output==unsigned(hlsl::DXIL::TessellatorOutputPrimitive::TriangleCCW) :
            output==unsigned(hlsl::DXIL::MeshOutputTopology::Triangle);
        if(triangles) *requirements|=SCORPI_RASTERIZER_OUTPUT_TRIANGLES;
      }
    }
    if (pixel) {
      // Read the ROV flag and pixel entry signature without decoding unrelated
      // resource properties, which can be missing from DDI shader metadata.
      hlsl::DxilMDHelper helper(parsed.get().get(),
          std::unique_ptr<hlsl::DxilExtraPropertyHelper>(new hlsl::DxilExtraPropertyHelper(parsed.get().get())));
      const auto *entries = helper.GetDxilEntryPoints();
      if (!entries || entries->getNumOperands() != 1)
        return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
      llvm::Function *entry = nullptr; std::string name;
      const llvm::MDOperand *signatures = nullptr, *resources = nullptr, *properties = nullptr;
      helper.GetDxilEntryPoint(entries->getOperand(0), entry, name, signatures, resources, properties);
      if (resources && resources->get()) {
        const llvm::MDTuple *srvs = nullptr, *uavs = nullptr, *cbuffers = nullptr, *samplers = nullptr;
        helper.GetDxilResources(*resources, srvs, uavs, cbuffers, samplers);
        if (uavs) {
          for (const auto &operand : uavs->operands()) {
            const auto *uav = llvm::dyn_cast_or_null<llvm::MDTuple>(operand.get());
            if (uav && uav->getNumOperands() == hlsl::DxilMDHelper::kDxilUAVNumFields &&
                helper.ConstMDToBool(uav->getOperand(hlsl::DxilMDHelper::kDxilUAVRasterizerOrderedView))) {
              *requirements |= SCORPI_RASTERIZER_ORDERED_VIEWS;
              break;
            }
          }
        }
      }
      hlsl::DxilEntrySignature signature(hlsl::DXIL::ShaderKind::Pixel, true);
      helper.LoadDxilSignatures(*signatures, signature);
      for(const auto &element:signature.OutputSignature.GetElements()) {
        const auto kind=element->GetKind();
        if(kind==hlsl::DXIL::SemanticKind::Depth || kind==hlsl::DXIL::SemanticKind::DepthLessEqual ||
            kind==hlsl::DXIL::SemanticKind::DepthGreaterEqual) *requirements|=SCORPI_RASTERIZER_OUTPUT_DEPTH;
      }
      for (const auto &element : signature.InputSignature.GetElements())
        if (element->GetInterpolationMode()->IsAnyCentroid())
          *requirements |= SCORPI_RASTERIZER_CENTROID;
      for (auto &function : *parsed.get()) {
        if (function.use_empty()) continue;
        if (function.getName().startswith("dx.op.evalCentroid."))
          *requirements |= SCORPI_RASTERIZER_CENTROID;
        if (function.getName().startswith("dx.op.coverage."))
          *requirements |= SCORPI_RASTERIZER_INPUT_COVERAGE;
      }
    }
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (...) { return SCORPI_DXBC_TO_DXIL_INVALID_SHADER; }
}

extern "C" int ScorpiSpecializeRasterizerShader(const void *code, size_t size,
    uint32_t samples, uint32_t forced_samples, uint32_t sample_mask,
    uint32_t flags, void **binary, size_t *binary_size, uint32_t *requirements,
    char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!code || !size || !binary || !binary_size)
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  if (requirements) *requirements = 0;
  if (!samples || samples > 32 || (samples & (samples - 1)))
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  try {
    using namespace llvm;
    using namespace hlsl;
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const DxilContainerHeader *>(normalized.data());
    if (!IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid sample-count shader container");
    auto *program = GetDxilProgramHeader(container, DFCC_DXIL);
    if (!program) throw std::runtime_error("missing sample-count DXIL program");
    LLVMContext context;
    auto source = MemoryBuffer::getMemBuffer(StringRef(GetDxilBitcodeData(program),
        GetDxilBitcodeSize(program)), "sample-count-specialization", false);
    auto parsed = parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid sample-count bitcode");
    auto calls = RasterizerSampleCountCalls(*parsed.get());
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm) throw std::runtime_error("missing sample-count DXIL module");
    for (auto *call : calls) {
      call->replaceAllUsesWith(ConstantInt::get(call->getType(), samples));
      call->eraseFromParent();
    }
    const auto positions = RasterizerSamplePositionCalls(*parsed.get());
    LowerRasterizerSamplePositions(positions, samples,
        (flags & SCORPI_RASTERIZER_CENTER_SAMPLES) != 0);
    bool native_centroid = false;
    const bool pixel_changed = LowerPixelRasterizer(*dm, samples, forced_samples, sample_mask, native_centroid);
    if (requirements && native_centroid) *requirements |= SCORPI_RASTERIZER_CENTROID;
    if (calls.empty() && positions.empty() && !pixel_changed) return SCORPI_DXBC_TO_DXIL_OK;
    for (auto function = parsed.get()->begin(); function != parsed.get()->end();) {
      auto &candidate = *function++;
      if (candidate.isDeclaration() && candidate.getName().startswith("dx.op.") &&
          candidate.use_empty()) {
        dm->RemoveFunction(&candidate);
        candidate.eraseFromParent();
      }
    }
    if (verifyModule(*parsed.get())) throw std::runtime_error("invalid sample-count specialization IR");
    dm->CollectShaderFlagsForModule();
    dm->GetSerializedViewIdState().clear();
    DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    CComPtr<AbstractMemoryStream> bitcode, output;
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); WriteBitcodeToFile(parsed.get().get(), stream); }
    SerializeDxilContainerForModule(dm, bitcode, nullptr, output, StringRef(), SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("sample-count output allocation failed");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<DxilContainerHeader *>(result);
    constexpr uint32_t offset = uint32_t(offsetof(DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + offset,
        header->ContainerSizeInBytes - offset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what()); return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "unexpected sample-count specialization failure");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiCreateAlphaToCoverageShader(const void *code, size_t size,
    uint32_t samples, void **binary, size_t *binary_size,
    char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!binary || !binary_size) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  try {
    using namespace llvm;
    using namespace hlsl;
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const DxilContainerHeader *>(normalized.data());
    if (!IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid alpha-to-coverage shader container");
    auto *program = GetDxilProgramHeader(container, DFCC_DXIL);
    if (!program) throw std::runtime_error("missing alpha-to-coverage DXIL program");
    LLVMContext context;
    auto source = MemoryBuffer::getMemBuffer(StringRef(GetDxilBitcodeData(program),
        GetDxilBitcodeSize(program)), "alpha-to-coverage", false);
    auto parsed = parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid alpha-to-coverage bitcode");
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    bool changed = false;
    std::string why;
    if (!dm || !scorpi::LowerAlphaToCoverage(*dm, samples, why, changed))
      throw std::runtime_error(why.empty() ? "invalid alpha-to-coverage lowering" : why);
    if (!changed) return SCORPI_DXBC_TO_DXIL_OK;
    dm->GetSerializedViewIdState().clear();
    DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    CComPtr<AbstractMemoryStream> bitcode, output;
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); WriteBitcodeToFile(parsed.get().get(), stream); }
    SerializeDxilContainerForModule(dm, bitcode, nullptr, output, StringRef(), SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("alpha-to-coverage output allocation failed");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<DxilContainerHeader *>(result);
    constexpr uint32_t offset = uint32_t(offsetof(DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + offset,
        header->ContainerSizeInBytes - offset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what()); return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "unexpected alpha-to-coverage conversion failure");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

template <typename Lower>
static int CreateFramebufferFetchShader(const void *code, size_t size,
    void **binary, size_t *binary_size, char *error, size_t error_size, Lower lower) {
  SetError(error, error_size, "");
  if (!code || !size || !binary || !binary_size) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  try {
    using namespace llvm;
    using namespace hlsl;
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const DxilContainerHeader *>(normalized.data());
    if (!IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid framebuffer-fetch shader container");
    auto *program = GetDxilProgramHeader(container, DFCC_DXIL);
    if (!program) throw std::runtime_error("missing framebuffer-fetch DXIL program");
    LLVMContext context;
    auto source = MemoryBuffer::getMemBuffer(StringRef(GetDxilBitcodeData(program),
        GetDxilBitcodeSize(program)), "framebuffer-fetch", false);
    auto parsed = parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid framebuffer-fetch bitcode");
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    std::string why;
    if (!dm || !lower(*dm, why))
      throw std::runtime_error(why.empty() ? "invalid framebuffer-fetch lowering" : why);
    if (verifyModule(*parsed.get())) throw std::runtime_error("invalid framebuffer-fetch IR");
    dm->GetSerializedViewIdState().clear();
    DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    CComPtr<AbstractMemoryStream> bitcode, output;
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); WriteBitcodeToFile(parsed.get().get(), stream); }
    SerializeDxilContainerForModule(dm, bitcode, nullptr, output, StringRef(), SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("framebuffer-fetch output allocation failed");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<DxilContainerHeader *>(result);
    constexpr uint32_t offset = uint32_t(offsetof(DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + offset,
        header->ContainerSizeInBytes - offset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what()); return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "unexpected framebuffer-fetch conversion failure");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiCreatePackedBlendShader(const void *code, size_t size,
    uint32_t register_space, const ScorpiPackedBlendTarget *targets, size_t target_count,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  if (!targets || !target_count) {
    SetError(error, error_size, "missing packed blend targets");
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  }
  return CreateFramebufferFetchShader(code, size, binary, binary_size, error, error_size,
      [&](hlsl::DxilModule &module, std::string &message) {
        return scorpi::LowerPackedBlending(module, register_space, targets, target_count, message);
      });
}

extern "C" int ScorpiCreateLogicOpShader(const void *code, size_t size,
    uint32_t register_space, uint32_t operation, const uint8_t component_bits[8][4],
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  if (!component_bits || register_space == UINT32_MAX) {
    SetError(error, error_size, "missing logic-op targets or framebuffer space");
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  }
  return CreateFramebufferFetchShader(code, size, binary, binary_size, error, error_size,
      [&](hlsl::DxilModule &module, std::string &message) {
        return scorpi::LowerLogicOp(module, register_space, operation, component_bits, message);
      });
}

static bool RemoveIgnoredEarlyDepthOutputs(hlsl::DxilModule &dm);
static int CreateRasterReplayShader(
    const void *code, size_t size, uint32_t register_space,
    uint32_t sample_count, uint32_t sample_mask, void **binary,
    size_t *binary_size, char *error_message, size_t error_message_size, bool vertex, bool generated = false, bool geometry_link = false, bool attachments = false, uint32_t sample_options = 0, uint32_t *requirements = nullptr, bool pixel_draw_ids = false, bool capture_vertex = false) {
  SetError(error_message, error_message_size, "");
  if (!binary || !binary_size) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr;
  *binary_size = 0;
  try {
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(normalized.data());
    if (!hlsl::IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid replay shader container");
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) throw std::runtime_error("replay shader has no DXIL program");
    llvm::LLVMContext context;
    auto buffer = llvm::MemoryBuffer::getMemBuffer(
        llvm::StringRef(hlsl::GetDxilBitcodeData(program),
                        hlsl::GetDxilBitcodeSize(program)), "raster-replay", false);
    auto parsed = llvm::parseBitcodeFile(buffer->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid replay shader bitcode");
    auto *dxil = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    std::string error;
    // Split 8x with a partial OM mask applies it by per-sample discard, which
    // Metal's early tests, stencil operations and visibility counters precede:
    // run with late tests (ignored depth exports removed). Depth, stencil and
    // occlusion follow the mask exactly; UAV effects then also run for
    // samples the depth test rejects.
    if (dxil && !vertex && !geometry_link && !pixel_draw_ids && attachments && sample_count == 8 &&
        (sample_mask & 0xffu) != 0xffu && dxil->m_ShaderFlags.GetForceEarlyDepthStencil()) {
      RemoveIgnoredEarlyDepthOutputs(*dxil);
      dxil->m_ShaderFlags.SetForceEarlyDepthStencil(false);
      dxil->GetDxilFunctionProps(dxil->GetEntryFunction()).ShaderProps.PS.EarlyDepthStencil = false;
    }
    if (!dxil || !(geometry_link ? scorpi::LowerGeometryPrimitiveId(*dxil, error)
        : (vertex || pixel_draw_ids) ? scorpi::PrepareRasterReplayDrawIds(*dxil, register_space, error)
        : scorpi::PrepareRasterReplayPixelShader(*dxil, register_space, sample_count, sample_mask, error, generated, attachments, (sample_options & SCORPI_MSAA8_ALPHA_TO_COVERAGE) != 0, requirements,
                (sample_options & SCORPI_MSAA8_CONSERVATIVE_COVERAGE) != 0)))
      throw std::runtime_error(error.empty() ? "missing DXIL module" : error);
    dxil->SetValidatorVersion(1, 8);
    if (capture_vertex) scorpi::DemoteCaptureRouting(dxil->GetOutputSignature());
    if (dxil->GetShaderModel()->IsPS()) {
      scorpi::DemoteCullDistance(dxil->GetInputSignature());
      scorpi::DemoteClipDistance(dxil->GetInputSignature());
    }
    // The replay transforms change signatures. Serialized ViewID state still
    // describes the source signature and cannot be reused for the new PSV.
    dxil->GetSerializedViewIdState().clear();
    hlsl::DxilModule::ClearDxilMetadata(*parsed.get());
    dxil->EmitDxilMetadata();
    CComPtr<hlsl::AbstractMemoryStream> bitcode, output;
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    {
      raw_stream_ostream stream(bitcode.p);
      llvm::WriteBitcodeToFile(parsed.get().get(), stream);
    }
    hlsl::SerializeDxilContainerForModule(dxil, bitcode, nullptr, output,
        llvm::StringRef(), hlsl::SerializeDxilFlags::None);
    void *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("failed to allocate replay shader");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<hlsl::DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset =
        static_cast<uint32_t>(offsetof(hlsl::DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + hashOffset,
        header->ContainerSizeInBytes - hashOffset, header->Hash.Digest);
    *binary = result;
    *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &e) {
    SetError(error_message, error_message_size, e.what());
    return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error_message, error_message_size, "unexpected raster replay conversion failure");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiCreateRasterReplayPixelShader(
    const void *code, size_t size, uint32_t space, uint32_t samples,
    uint32_t mask, void **binary, size_t *binary_size, char *error, size_t error_size) {
  return CreateRasterReplayShader(code, size, space, samples, mask, binary,
      binary_size, error, error_size, false);
}

extern "C" int ScorpiInspectDepthRequirements(const void *code, size_t size, uint32_t *requirements) {
  if (!code || !size || !requirements) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *requirements = 0;
  try {
    using namespace hlsl;
    DxcMallocScope scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *program = GetDxilProgramHeader(reinterpret_cast<const DxilContainerHeader *>(normalized.data()), DFCC_DXIL);
    if (!program) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    llvm::LLVMContext context;
    auto buffer = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(GetDxilBitcodeData(program), GetDxilBitcodeSize(program)), "depth", false);
    auto parsed = llvm::parseBitcodeFile(buffer->getMemBufferRef(), context);
    if (!parsed) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm || !dm->GetShaderModel()->IsPS()) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    if (dm->m_ShaderFlags.GetForceEarlyDepthStencil()) *requirements |= SCORPI_DEPTH_EARLY;
    if (ScorpiHasTypedUavStores(*dm)) *requirements |= SCORPI_DEPTH_TEXTURE_STORES;
    for (const auto &e : dm->GetOutputSignature().GetElements()) {
      if (e->IsAnyDepth()) *requirements |= SCORPI_DEPTH_OUTPUT;
      if (e->GetKind() == DXIL::SemanticKind::StencilRef) *requirements |= SCORPI_STENCIL_OUTPUT;
    }
    for (const auto &e : dm->GetInputSignature().GetElements())
      if (e->GetInterpolationMode()->IsAnySample()) *requirements |= SCORPI_DEPTH_SAMPLE_FREQUENCY;
    for (const auto &f : *parsed.get()) for (const auto &block : f) for (const auto &i : block)
      if (auto *call = llvm::dyn_cast<llvm::CallInst>(&i))
        if (call->getCalledFunction() && call->getCalledFunction()->getName().startswith("dx.op.sampleIndex"))
          *requirements |= SCORPI_DEPTH_SAMPLE_FREQUENCY;
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (...) { return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED; }
}

extern "C" int ScorpiInspectPixelEffects(const void *code, size_t size, uint32_t *flags,
    char *reason, size_t reason_size) {
  SetError(reason, reason_size, "");
  if (!code || !size || !flags) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *flags = 0;
  try {
    using namespace hlsl;
    DxcMallocScope scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *program = GetDxilProgramHeader(reinterpret_cast<const DxilContainerHeader *>(normalized.data()), DFCC_DXIL);
    if (!program) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    llvm::LLVMContext context;
    auto buffer = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(GetDxilBitcodeData(program), GetDxilBitcodeSize(program)), "pixel-effects", false);
    auto parsed = llvm::parseBitcodeFile(buffer->getMemBufferRef(), context);
    if (!parsed) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm || !dm->GetShaderModel()->IsPS()) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    std::string why;
    *flags = scorpi::AnalyzePixelEffects(*dm, nullptr, &why);
    SetError(reason, reason_size, why.c_str());
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (...) { return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED; }
}

static bool RemoveIgnoredEarlyDepthOutputs(hlsl::DxilModule &dm);
extern "C" int ScorpiElectPixelEffects(const void *code, size_t size, uint32_t output_mask,
    uint32_t options, void **binary, size_t *binary_size, char *error, size_t error_size) {
  SetError(error, error_size, "");
  const uint32_t triangleSamples = (options & SCORPI_ELECT_TRIANGLE_SAMPLES_MASK) >> SCORPI_ELECT_TRIANGLE_SAMPLES_SHIFT;
  if (!code || !size || !binary || !binary_size ||
      (options & ~uint32_t(SCORPI_ELECT_MULTISAMPLED | SCORPI_ELECT_PRE_PS_COVERAGE | SCORPI_ELECT_CONSERVATIVE |
                           SCORPI_ELECT_TRIANGLE_SAMPLES_MASK | SCORPI_ELECT_COVERAGE_MASK)) ||
      ((options & SCORPI_ELECT_CONSERVATIVE) && !triangleSamples) ||
      (!(options & SCORPI_ELECT_CONSERVATIVE) && (options & SCORPI_ELECT_COVERAGE_MASK)) ||
      (triangleSamples && triangleSamples != 2 && triangleSamples != 4 && triangleSamples != 8))
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  try {
    using namespace llvm;
    using namespace hlsl;
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const DxilContainerHeader *>(normalized.data());
    if (!IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid pixel-effects shader container");
    auto *program = GetDxilProgramHeader(container, DFCC_DXIL);
    if (!program) throw std::runtime_error("missing pixel-effects DXIL program");
    LLVMContext context;
    auto source = MemoryBuffer::getMemBuffer(StringRef(GetDxilBitcodeData(program),
        GetDxilBitcodeSize(program)), "pixel-effects", false);
    auto parsed = parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid pixel-effects bitcode");
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm || !dm->GetShaderModel()->IsPS()) throw std::runtime_error("pixel effects require a pixel shader");
    bool changed = false;
    std::string why;
    // Before the election: its own output-mask discards stay.
    bool preTest = false;
    if (options & SCORPI_ELECT_PRE_PS_COVERAGE) {
      scorpi::PreservePixelDiscardWrites(*dm);
      std::vector<CallInst *> discards;
      for (auto &block : *dm->GetEntryFunction())
        for (auto &instruction : block)
          if (auto *call = dyn_cast<CallInst>(&instruction))
            if (hlsl::OP::IsDxilOpFuncCallInst(call, DXIL::OpCode::Discard)) discards.push_back(call);
      for (auto *call : discards) call->eraseFromParent();
      preTest = !discards.empty();
      if (dm->m_ShaderFlags.GetForceEarlyDepthStencil()) {
        dm->m_ShaderFlags.SetForceEarlyDepthStencil(false);
        dm->GetDxilFunctionProps(dm->GetEntryFunction()).ShaderProps.PS.EarlyDepthStencil = false;
        preTest = true;
      }
    }
    if (!scorpi::ElectPixelEffects(*dm, output_mask, triangleSamples, why, changed,
            (options & SCORPI_ELECT_CONSERVATIVE) != 0, options >> SCORPI_ELECT_COVERAGE_SHIFT))
      throw std::runtime_error(why.empty() ? "pixel effects cannot be elected" : why);
    changed |= preTest;
    // A partial OM mask applied by per-sample discard needs late tests (see
    // CreateRasterReplayShader): masked samples then skip depth, stencil and
    // occlusion exactly.
    if (output_mask != UINT32_MAX && dm->m_ShaderFlags.GetForceEarlyDepthStencil()) {
      RemoveIgnoredEarlyDepthOutputs(*dm);
      dm->m_ShaderFlags.SetForceEarlyDepthStencil(false);
      dm->GetDxilFunctionProps(dm->GetEntryFunction()).ShaderProps.PS.EarlyDepthStencil = false;
      changed = true;
    }
    if ((options & SCORPI_ELECT_MULTISAMPLED) && dm->m_ShaderFlags.GetForceEarlyDepthStencil() &&
        ScorpiHasTypedUavStores(*dm)) {
      RemoveIgnoredEarlyDepthOutputs(*dm);
      dm->m_ShaderFlags.SetForceEarlyDepthStencil(false);
      dm->GetDxilFunctionProps(dm->GetEntryFunction()).ShaderProps.PS.EarlyDepthStencil = false;
      changed = true;
    }
    if (!changed) return SCORPI_DXBC_TO_DXIL_OK;
    dm->GetSerializedViewIdState().clear();
    DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    CComPtr<AbstractMemoryStream> bitcode, output;
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); WriteBitcodeToFile(parsed.get().get(), stream); }
    SerializeDxilContainerForModule(dm, bitcode, nullptr, output, StringRef(), SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("pixel-effects output allocation failed");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<DxilContainerHeader *>(result);
    constexpr uint32_t offset = uint32_t(offsetof(DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + offset,
        header->ContainerSizeInBytes - offset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what()); return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "unexpected pixel-effects conversion failure");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiCreateForcedSpanPixelShader(const void *code, size_t size, uint32_t samples,
    uint32_t sample_mask, uint32_t options, void **binary, size_t *binary_size,
    uint32_t *requirements, char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!code || !size || !binary || !binary_size ||
      (options & ~uint32_t(SCORPI_FORCED_SPAN_DEPTH_CLIP | SCORPI_FORCED_SPAN_ALPHA_TO_COVERAGE |
                           SCORPI_FORCED_SPAN_DISABLED | SCORPI_FORCED_SPAN_COUNT)))
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  if (requirements) *requirements = 0;
  try {
    using namespace llvm;
    using namespace hlsl;
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const DxilContainerHeader *>(normalized.data());
    if (!IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid forced span shader container");
    auto *program = GetDxilProgramHeader(container, DFCC_DXIL);
    if (!program) throw std::runtime_error("missing forced span DXIL program");
    LLVMContext context;
    auto source = MemoryBuffer::getMemBuffer(StringRef(GetDxilBitcodeData(program),
        GetDxilBitcodeSize(program)), "forced-span", false);
    auto parsed = parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid forced span bitcode");
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    std::string why;
    if (!dm || !scorpi::PrepareForcedSpanPixelShader(*dm, samples, sample_mask, options, requirements, why))
      throw std::runtime_error(why.empty() ? "forced span requires a pixel shader" : why);
    dm->SetValidatorVersion(1, 8);
    dm->GetSerializedViewIdState().clear();
    DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    CComPtr<AbstractMemoryStream> bitcode, output;
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); WriteBitcodeToFile(parsed.get().get(), stream); }
    SerializeDxilContainerForModule(dm, bitcode, nullptr, output, StringRef(), SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("forced span output allocation failed");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<DxilContainerHeader *>(result);
    constexpr uint32_t offset = uint32_t(offsetof(DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + offset,
        header->ContainerSizeInBytes - offset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what()); return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "unexpected forced span conversion failure");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiCreateRasterReplayCaptureVertexShader(
    const void *code, size_t size, uint32_t space, void **binary,
    size_t *binary_size, char *error, size_t error_size) {
  return CreateRasterReplayShader(code,size,space,0,0,binary,binary_size,error,error_size,
      true,false,false,false,false,nullptr,false,true);
}

extern "C" int ScorpiCreateRasterReplayVertexShader(
    const void *code, size_t size, uint32_t space, void **binary,
    size_t *binary_size, char *error, size_t error_size) {
  return CreateRasterReplayShader(code, size, space, 0, 0, binary,
      binary_size, error, error_size, true);
}

extern "C" int ScorpiCreateRasterReplayPixelDrawIds(
    const void *code, size_t size, uint32_t space, void **binary,
    size_t *binary_size, char *error, size_t error_size) {
  return CreateRasterReplayShader(code, size, space, 0, 0, binary,
      binary_size, error, error_size, false, false, false, false, false, nullptr, true);
}

extern "C" int ScorpiCreateMsaa8PixelShader(
    const void *code, size_t size, uint32_t space, uint32_t mask, int generated,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  return CreateRasterReplayShader(code, size, space, 8, mask, binary,
      binary_size, error, error_size, false, generated != 0, false, true);
}

extern "C" int ScorpiCreateMsaa8PixelShaderEx(
    const void *code, size_t size, uint32_t space, uint32_t mask, int generated,
    uint32_t options, void **binary, size_t *binary_size, char *error, size_t error_size) {
  return ScorpiCreateMsaa8PixelShaderVariant(code, size, space, mask, generated,
      options, binary, binary_size, error, error_size, nullptr);
}

extern "C" int ScorpiCreateMsaa8PixelShaderVariant(
    const void *code, size_t size, uint32_t space, uint32_t mask, int generated,
    uint32_t options, void **binary, size_t *binary_size, char *error, size_t error_size, uint32_t *requirements) {
  if (requirements) *requirements = SCORPI_MSAA8_REPLAY_COVERAGE;
  if (options & ~(SCORPI_MSAA8_ALPHA_TO_COVERAGE | SCORPI_MSAA8_CONSERVATIVE_COVERAGE))
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  return CreateRasterReplayShader(code, size, space, 8, mask, binary,
      binary_size, error, error_size, false, generated != 0, false, true,
      options, requirements);
}

extern "C" int ScorpiCreateGeneratedRasterReplayPixelShader(
    const void *code, size_t size, uint32_t space, uint32_t samples,
    uint32_t mask, void **binary, size_t *binary_size, char *error, size_t error_size) {
  return CreateRasterReplayShader(code, size, space, samples, mask, binary,
      binary_size, error, error_size, false, true);
}

extern "C" int ScorpiLowerGeometryPrimitiveId(
    const void *code, size_t size, void **binary, size_t *binary_size, char *error, size_t error_size) {
  return CreateRasterReplayShader(code, size, 0, 0, 0, binary,
      binary_size, error, error_size, false, false, true);
}
namespace {
bool DynamicMeshOutput(const llvm::Instruction &instruction) {
  const auto *call = llvm::dyn_cast<llvm::CallInst>(&instruction);
  if (!call || !call->getCalledFunction() || call->getNumArgOperands() != 6) return false;
  const auto name = call->getCalledFunction()->getName();
  return (name.startswith("dx.op.storeVertexOutput.") || name.startswith("dx.op.storePrimitiveOutput.")) &&
      !llvm::isa<llvm::ConstantInt>(call->getArgOperand(2));
}

bool HasDynamicMeshOutputs(const llvm::Module &module) {
  for (const auto &function : module) for (const auto &block : function)
    for (const auto &instruction : block) if (DynamicMeshOutput(instruction)) return true;
  return false;
}

class MeshOutputUnroll final : public llvm::LoopPass {
public:
  static char ID;
  MeshOutputUnroll() : LoopPass(ID) {}
  bool runOnLoop(llvm::Loop *loop, llvm::LPPassManager &manager) override {
    bool needed = false;
    size_t instructions = 0;
    for (const auto *block : loop->getBlocks()) for (const auto &instruction : *block) {
      needed |= DynamicMeshOutput(instruction);
      ++instructions;
    }
    if (!needed) return false;
    auto &evolution = getAnalysis<llvm::ScalarEvolution>();
    const unsigned trips = evolution.getSmallConstantTripCount(loop);
    // Bound compiler/code-size growth. Unresolved rows are rejected before MSC.
    if (!trips || instructions > 4096 / trips) return false;
    auto &loops = getAnalysis<llvm::LoopInfoWrapperPass>().getLoopInfo();
    auto &assumptions = getAnalysis<llvm::AssumptionCacheTracker>().getAssumptionCache(*loop->getHeader()->getParent());
    return llvm::UnrollLoop(loop, trips, trips, false, false, 1,
        &loops, this, &manager, &assumptions);
  }
  void getAnalysisUsage(llvm::AnalysisUsage &usage) const override {
    usage.addRequired<llvm::LoopInfoWrapperPass>();
    usage.addRequired<llvm::ScalarEvolution>();
    usage.addRequired<llvm::AssumptionCacheTracker>();
    usage.addRequired<llvm::DominatorTreeWrapperPass>();
    usage.addRequiredID(llvm::LoopSimplifyID);
    usage.addRequiredID(llvm::LCSSAID);
    usage.addPreserved<llvm::LoopInfoWrapperPass>();
    usage.addPreserved<llvm::ScalarEvolution>();
    usage.addPreserved<llvm::DominatorTreeWrapperPass>();
    usage.addPreservedID(llvm::LoopSimplifyID);
    usage.addPreservedID(llvm::LCSSAID);
  }
};
char MeshOutputUnroll::ID;

bool HasMeshCullDistances(const hlsl::DxilModule &dm) {
  if (!dm.GetShaderModel()->IsMS()) return false;
  for (const auto &element : dm.GetOutputSignature().GetElements())
    if (element->GetKind() == hlsl::DXIL::SemanticKind::CullDistance) return true;
  return false;
}

// Metal mesh pipelines have no cull distances (MSC drops them). A primitive
// is culled when one cull-distance component is negative at all of its
// vertices: SV_CullPrimitive, computed once all outputs are final. Only mesh
// shaders that write SV_CullDistance are rewritten.
void LowerMeshCullDistances(hlsl::DxilModule &dm) {
  using namespace llvm;
  using hlsl::DXIL::OpCode;
  struct CullElement { unsigned id, cols, first; };
  std::vector<CullElement> culls;
  unsigned components = 0;
  for (const auto &element : dm.GetOutputSignature().GetElements()) {
    if (element->GetKind() != hlsl::DXIL::SemanticKind::CullDistance) continue;
    culls.push_back({element->GetID(), element->GetCols(), components});
    components += element->GetRows() * element->GetCols();
  }
  if (culls.empty()) return;
  if (components > 32) throw std::runtime_error("too many mesh cull distances");
  Function *entry = dm.GetEntryFunction();
  Module &module = *dm.GetModule();
  LLVMContext &context = module.getContext();
  Type *i32 = Type::getInt32Ty(context);
  const unsigned vertices = dm.GetMaxOutputVertices(), primitives = dm.GetMaxOutputPrimitives();
  const unsigned corners = dm.GetMeshOutputTopology() == hlsl::DXIL::MeshOutputTopology::Line ? 2 : 3;
  const unsigned threads = dm.GetNumThreads(0) * dm.GetNumThreads(1) * dm.GetNumThreads(2);
  if (!entry || !vertices || !primitives || !threads) throw std::runtime_error("invalid mesh cull shader");
  // Each array has one trailing slot that absorbs out-of-range writes.
  const auto shared = [&](unsigned count, const char *name) {
    auto *type = ArrayType::get(i32, count + 1);
    return new GlobalVariable(module, type, false, GlobalValue::InternalLinkage, UndefValue::get(type), name,
        nullptr, GlobalVariable::NotThreadLocal, hlsl::DXIL::kTGSMAddrSpace);
  };
  auto *negative = shared(vertices, "scorpi.mesh.cull.negative");
  auto *indices = shared(primitives * corners, "scorpi.mesh.cull.indices");
  auto *count = shared(0, "scorpi.mesh.cull.count");
  const auto slot = [&](IRBuilder<> &b, GlobalVariable *array, Value *index, unsigned size) {
    auto *bounded = b.CreateSelect(b.CreateICmpULT(index, b.getInt32(size)), index, b.getInt32(size));
    return b.CreateGEP(array, {b.getInt32(0), bounded});
  };

  auto &primitiveSignature = dm.GetPatchConstOrPrimSignature();
  unsigned cullPrimitive = UINT_MAX;
  for (const auto &element : primitiveSignature.GetElements())
    if (element->GetKind() == hlsl::DXIL::SemanticKind::CullPrimitive) cullPrimitive = element->GetID();
  GlobalVariable *applicationCull = nullptr;
  if (cullPrimitive != UINT_MAX) {
    applicationCull = shared(primitives, "scorpi.mesh.cull.application");
  } else {
    auto element = primitiveSignature.CreateElement();
    element->Initialize("SV_CullPrimitive", hlsl::CompType::getI1(), hlsl::DXIL::InterpolationMode::Constant, 1, 1);
    element->AppendSemanticIndex(0);
    element->SetKind(hlsl::DXIL::SemanticKind::CullPrimitive);
    element->SetUsageMask(1);
    cullPrimitive = primitiveSignature.AppendElement(std::move(element));
  }

  std::vector<CallInst *> calls;
  for (auto &block : *entry) for (auto &instruction : block)
    if (auto *call = dyn_cast<CallInst>(&instruction))
      if (hlsl::OP::IsDxilOpFuncCallInst(call)) calls.push_back(call);
  for (auto *call : calls) {
    const auto opcode = hlsl::OP::GetDxilOpFuncCallInst(call);
    IRBuilder<> b(call);
    if (opcode == OpCode::StoreVertexOutput) {
      const auto id = cast<ConstantInt>(call->getArgOperand(1))->getZExtValue();
      const auto found = std::find_if(culls.begin(), culls.end(), [&](const CullElement &e) { return e.id == id; });
      if (found == culls.end()) continue;
      Value *component = b.CreateAdd(b.CreateMul(call->getArgOperand(2), b.getInt32(found->cols)),
          b.CreateZExt(call->getArgOperand(3), i32));
      Value *bit = b.CreateShl(b.getInt32(1), b.CreateAdd(component, b.getInt32(found->first)));
      Value *value = call->getArgOperand(4);
      Value *below = value->getType()->isFloatingPointTy() ?
          b.CreateFCmpOLT(value, ConstantFP::get(value->getType(), 0)) :
          b.CreateICmpSLT(value, ConstantInt::get(value->getType(), 0));
      Value *target = slot(b, negative, call->getArgOperand(5), vertices);
      b.CreateAtomicRMW(AtomicRMWInst::And, target, b.CreateNot(bit), SequentiallyConsistent);
      b.CreateAtomicRMW(AtomicRMWInst::Or, target, b.CreateSelect(below, bit, b.getInt32(0)), SequentiallyConsistent);
    } else if (opcode == OpCode::EmitIndices) {
      Value *primitive = call->getArgOperand(1);
      Value *inRange = b.CreateICmpULT(primitive, b.getInt32(primitives));
      for (unsigned corner = 0; corner < corners; ++corner) {
        Value *index = b.CreateAdd(b.CreateMul(primitive, b.getInt32(corners)), b.getInt32(corner));
        index = b.CreateSelect(inRange, index, b.getInt32(primitives * corners));
        b.CreateStore(call->getArgOperand(2 + corner), b.CreateGEP(indices, {b.getInt32(0), index}));
      }
    } else if (opcode == OpCode::SetMeshOutputCounts) {
      b.CreateStore(call->getArgOperand(2), b.CreateGEP(count, {b.getInt32(0), b.getInt32(0)}));
    } else if (opcode == OpCode::StorePrimitiveOutput && applicationCull &&
               cast<ConstantInt>(call->getArgOperand(1))->getZExtValue() == cullPrimitive) {
      Value *value = call->getArgOperand(4);
      value = value->getType() == i32 ? value : b.CreateZExtOrTrunc(value, i32);
      b.CreateStore(value, slot(b, applicationCull, call->getArgOperand(5), primitives));
      call->eraseFromParent();
    }
  }

  // All outputs are final at exit: synchronize, then cull each primitive.
  std::vector<ReturnInst *> returns;
  for (auto &block : *entry) if (auto *ret = dyn_cast<ReturnInst>(block.getTerminator())) returns.push_back(ret);
  auto *finish = BasicBlock::Create(context, "scorpi.mesh.cull", entry);
  for (auto *ret : returns) { BranchInst::Create(finish, ret); ret->eraseFromParent(); }
  auto *op = dm.GetOP();
  IRBuilder<> b(finish);
  b.CreateCall(op->GetOpFunc(OpCode::Barrier, Type::getVoidTy(context)),
      {b.getInt32(unsigned(OpCode::Barrier)), b.getInt32(9)}); // SyncThreadGroup | TGSMFence
  Value *thread = b.CreateCall(op->GetOpFunc(OpCode::FlattenedThreadIdInGroup, i32),
      {b.getInt32(unsigned(OpCode::FlattenedThreadIdInGroup))});
  Value *total = b.CreateLoad(b.CreateGEP(count, {b.getInt32(0), b.getInt32(0)}));
  total = b.CreateSelect(b.CreateICmpULT(total, b.getInt32(primitives)), total, b.getInt32(primitives));
  auto *header = BasicBlock::Create(context, "scorpi.mesh.cull.loop", entry);
  auto *body = BasicBlock::Create(context, "scorpi.mesh.cull.body", entry);
  auto *done = BasicBlock::Create(context, "scorpi.mesh.cull.done", entry);
  b.CreateBr(header);
  b.SetInsertPoint(header);
  auto *primitive = b.CreatePHI(i32, 2);
  primitive->addIncoming(thread, finish);
  b.CreateCondBr(b.CreateICmpULT(primitive, total), body, done);
  b.SetInsertPoint(body);
  Value *culled = b.getInt32(~0u);
  for (unsigned corner = 0; corner < corners; ++corner) {
    Value *vertex = b.CreateLoad(b.CreateGEP(indices, {b.getInt32(0),
        b.CreateAdd(b.CreateMul(primitive, b.getInt32(corners)), b.getInt32(corner))}));
    culled = b.CreateAnd(culled, b.CreateLoad(slot(b, negative, vertex, vertices)));
  }
  culled = b.CreateZExt(b.CreateICmpNE(culled, b.getInt32(0)), i32);
  if (applicationCull)
    culled = b.CreateOr(culled, b.CreateZExt(b.CreateICmpNE(b.CreateLoad(
        b.CreateGEP(applicationCull, {b.getInt32(0), primitive})), b.getInt32(0)), i32));
  b.CreateCall(op->GetOpFunc(OpCode::StorePrimitiveOutput, i32),
      {b.getInt32(unsigned(OpCode::StorePrimitiveOutput)), b.getInt32(cullPrimitive), b.getInt32(0),
       b.getInt8(0), culled, primitive});
  primitive->addIncoming(b.CreateAdd(primitive, b.getInt32(threads)), body);
  b.CreateBr(header);
  b.SetInsertPoint(done);
  b.CreateRetVoid();
  dm.GetSerializedViewIdState().clear();
  dm.CollectShaderFlagsForModule();
}
}

extern "C" int ScorpiInspectMeshOutputRows(const void *code, size_t size, int *required) {
  if (!required) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *required = 0;
  try {
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(normalized.data());
    if (!hlsl::IsValidDxilContainer(container, normalized.size())) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    llvm::LLVMContext context;
    auto source = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)), "mesh-output-inspect", false);
    auto parsed = llvm::parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    auto *dm = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    // Mesh shaders need a rewrite for dynamic output rows or cull distances.
    *required = dm->GetShaderModel()->IsMS() &&
        (HasDynamicMeshOutputs(*parsed.get()) || HasMeshCullDistances(*dm));
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (...) { return SCORPI_DXBC_TO_DXIL_INVALID_SHADER; }
}

extern "C" int ScorpiInspectEntryPoint(const void *code, size_t size, uint32_t *shader_kind,
                                       char *name, size_t name_size) {
  if (!shader_kind || !name || !name_size) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *shader_kind = 0;
  name[0] = '\0';
  try {
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(normalized.data());
    if (!hlsl::IsValidDxilContainer(container, normalized.size())) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    llvm::LLVMContext context;
    auto source = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)), "entry-point-inspect", false);
    auto parsed = llvm::parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    auto *dm = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm || !dm->GetShaderModel()) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    *shader_kind = static_cast<uint32_t>(dm->GetShaderModel()->GetKind());
    if (dm->GetShaderModel()->IsLib()) return SCORPI_DXBC_TO_DXIL_OK;
    const std::string &entry = dm->GetEntryFunctionName();
    if (entry.size() >= name_size) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
    std::memcpy(name, entry.c_str(), entry.size() + 1);
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (...) { return SCORPI_DXBC_TO_DXIL_INVALID_SHADER; }
}

static int InspectShaderLinkage(
    const void *code, size_t size, const void *metadata, size_t metadata_size,
    ScorpiShaderLinkageElement **elements, size_t *count,
    char *error, size_t error_size, bool includeSystem) {
  SetError(error, error_size, "");
  if (!code || !size || !elements || !count)
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *elements = nullptr; *count = 0;
  try {
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, metadata, metadata_size);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(normalized.data());
    if (!hlsl::IsValidDxilContainer(container, normalized.size())) throw std::runtime_error("invalid linkage container");
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) throw std::runtime_error("missing linkage program");
    llvm::LLVMContext context;
    auto source = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)), "rasterizer-linkage", false);
    auto parsed = llvm::getLazyBitcodeModule(std::move(source), context);
    if (!parsed) throw std::runtime_error("invalid linkage bitcode");
    // Resource metadata and instruction bodies are unrelated to the interface.
    hlsl::DxilMDHelper helper(parsed.get().get(),
        std::unique_ptr<hlsl::DxilExtraPropertyHelper>(new hlsl::DxilExtraPropertyHelper(parsed.get().get())));
    const auto *entries = helper.GetDxilEntryPoints();
    if (!entries || entries->getNumOperands() != 1) throw std::runtime_error("expected one linkage entry");
    llvm::Function *entry = nullptr; std::string name;
    const llvm::MDOperand *signatures = nullptr, *resources = nullptr, *properties = nullptr;
    helper.GetDxilEntryPoint(entries->getOperand(0), entry, name, signatures, resources, properties);
    hlsl::ShaderFlags flags;
    if (properties) if (auto *node = llvm::dyn_cast_or_null<llvm::MDNode>(properties->get()))
      for (unsigned i = 0; i + 1 < node->getNumOperands(); i += 2) {
        auto *tag = llvm::mdconst::dyn_extract<llvm::ConstantInt>(node->getOperand(i));
        auto *value = llvm::mdconst::dyn_extract<llvm::ConstantInt>(node->getOperand(i+1));
        if (tag && value && tag->getZExtValue() == hlsl::DxilMDHelper::kDxilShaderFlagsTag)
          flags.SetShaderFlagsRaw(value->getZExtValue());
      }
    const auto kind = hlsl::GetVersionShaderType(program->ProgramVersion);
    hlsl::DxilEntrySignature signature(kind, !flags.GetUseNativeLowPrecision());
    helper.LoadDxilSignatures(*signatures, signature);
    std::vector<ScorpiShaderLinkageElement> linkage;
    std::vector<std::string> names;
    auto reflect = [&](const hlsl::DxilSignature &sig, bool output) {
      for (const auto &element : sig.GetElements()) {
        if (element->GetOutputStream() || (!includeSystem &&
            element->GetKind() != hlsl::DXIL::SemanticKind::Arbitrary)) continue;
        auto type = element->GetCompType();
        if (flags.GetLowPrecisionPresent() && !flags.GetUseNativeLowPrecision() &&
            (type == hlsl::CompType::getF16() || type == hlsl::CompType::getI16()))
          type = type.GetBaseCompType();
        uint32_t selected = type == hlsl::CompType::getF32() ? 3 :
            type == hlsl::CompType::getI32() ? 2 : type == hlsl::CompType::getU32() ? 1 : 0;
        const bool flat = !output && kind == hlsl::DXIL::ShaderKind::Pixel && selected == 3 &&
            element->GetInterpolationMode()->IsConstant();
        if (flat) selected = 1;
        if (!selected) continue;
        for (unsigned row = 0; row < element->GetRows(); ++row) {
          int reg = element->GetStartRow() + int(row);
          if (reg < 0 || reg >= 32) continue;
          names.emplace_back(element->GetName());
          linkage.push_back({nullptr, element->GetSemanticIndexVec().at(row), uint32_t(reg),
              uint32_t(element->GetStartCol()), element->GetCols(), selected, uint32_t(output) |
              (element->GetKind() != hlsl::DXIL::SemanticKind::Arbitrary ? 2u : 0u), uint32_t(flat)});
        }
      }
    };
    reflect(signature.InputSignature, false);
    reflect(signature.OutputSignature, true);
    if (linkage.empty()) return SCORPI_DXBC_TO_DXIL_OK;
    size_t bytes = linkage.size() * sizeof(ScorpiShaderLinkageElement);
    for (const auto &name : names) bytes += name.size() + 1;
    auto *result = static_cast<ScorpiShaderLinkageElement *>(std::malloc(bytes));
    if (!result) throw std::runtime_error("linkage allocation failed");
    std::memcpy(result, linkage.data(), linkage.size() * sizeof(*result));
    char *name_cursor = reinterpret_cast<char *>(result + linkage.size());
    for (size_t i = 0; i < names.size(); ++i) {
      result[i].semantic_name = name_cursor;
      std::memcpy(name_cursor, names[i].c_str(), names[i].size() + 1);
      name_cursor += names[i].size() + 1;
    }
    *elements = result; *count = linkage.size();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &e) {
    SetError(error, error_size, e.what());
    return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
  } catch (...) {
    SetError(error, error_size, "unexpected linkage inspection exception");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiInspectShaderLinkage(const void *code, size_t size,
    const void *metadata, size_t metadata_size,
    ScorpiShaderLinkageElement **elements, size_t *count,
    char *error, size_t error_size) {
  return InspectShaderLinkage(code, size, metadata, metadata_size, elements, count, error, error_size, false);
}

extern "C" int ScorpiInspectRegisterLinkage(const void *code, size_t size,
    const void *metadata, size_t metadata_size,
    ScorpiShaderLinkageElement **elements, size_t *count,
    char *error, size_t error_size) {
  return InspectShaderLinkage(code, size, metadata, metadata_size, elements, count, error, error_size, true);
}

extern "C" int ScorpiLinkRegisterInputs(
    const void *code, size_t size, const ScorpiShaderLinkageElement *upstream,
    size_t upstream_count, void **binary, size_t *binary_size,
    char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!code || !size || !binary || !binary_size || (!upstream && upstream_count))
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  try {
    using namespace llvm;
    using namespace hlsl;
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const DxilContainerHeader *>(normalized.data());
    if (!IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid register-linkage container");
    auto *program = GetDxilProgramHeader(container, DFCC_DXIL);
    if (!program) throw std::runtime_error("missing register-linkage program");
    LLVMContext context;
    auto source = MemoryBuffer::getMemBuffer(StringRef(
        GetDxilBitcodeData(program), GetDxilBitcodeSize(program)), "register-linkage", false);
    auto parsed = parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid register-linkage bitcode");
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm || !(dm->GetShaderModel()->IsPS() || dm->GetShaderModel()->IsGS()))
      throw std::runtime_error("register input linkage requires a pixel or geometry shader");
    ScorpiWidenMinimumPrecisionIO(*dm);
    std::vector<std::unique_ptr<DxilSignatureElement>> original;
    for (const auto &e : dm->GetInputSignature().GetElements())
      original.emplace_back(new DxilSignatureElement(*e));
    auto oldElement = [&](unsigned id) -> const DxilSignatureElement & {
      for (const auto &e : original) if (e->GetID() == id) return *e;
      throw std::runtime_error("invalid register-linkage input ID");
    };
    struct Group {
      std::string name;
      CompType type;
      InterpolationMode interpolation;
      unsigned reg, col, cols, id;
      DXIL::SemanticKind kind;
      std::vector<unsigned> indices;
    };
    std::vector<ScorpiShaderLinkageElement> layout;
    for (size_t i = 0; i < upstream_count; ++i) {
      const auto &e = upstream[i];
      if (!e.semantic_name || !(e.output & 1u) || e.register_index >= 32 ||
          e.first_component >= 4 || !e.component_count ||
          e.component_count > 4 - e.first_component ||
          e.component_type < 1 || e.component_type > 3)
        throw std::runtime_error("invalid upstream register layout");
      layout.push_back(e);
    }
    std::vector<Group> groups;
    const bool geometry = dm->GetShaderModel()->IsGS();
    for (const auto &out : layout) {
      const bool system = (out.output & 2u) != 0;
      if (system && !geometry) continue;
      CompType type = CompType::getInvalid();
      InterpolationMode interpolation(DXIL::InterpolationMode::Undefined);
      for (const auto &in : original) {
        if (in->GetKind() != DXIL::SemanticKind::Arbitrary || !in->IsAllocated() ||
            out.register_index < unsigned(in->GetStartRow()) ||
            out.register_index >= unsigned(in->GetStartRow()) + in->GetRows() ||
            out.first_component >= unsigned(in->GetStartCol()) + in->GetCols() ||
            unsigned(in->GetStartCol()) >= out.first_component + out.component_count)
          continue;
        if (in->GetCompType().GetSizeInBits() != 32)
          throw std::runtime_error("register input linkage requires 32-bit components");
        if (type.IsInvalid()) {
          type = in->GetCompType(); interpolation = *in->GetInterpolationMode();
        } else if (!(type == in->GetCompType()) ||
                   interpolation.GetKind() != in->GetInterpolationMode()->GetKind()) {
          throw std::runtime_error("mixed types or interpolation within upstream input element");
        }
      }
      if (geometry && (system || type.IsInvalid())) {
        type = out.component_type == 1 ? CompType::getU32() :
            out.component_type == 2 ? CompType::getI32() :
            out.component_type == 3 ? CompType::getF32() : CompType::getInvalid();
      }
      if (type.IsInvalid()) continue;
      const auto kind = system ? Semantic::GetByName(out.semantic_name)->GetKind() : DXIL::SemanticKind::Arbitrary;
      if (!groups.empty()) {
        auto &last = groups.back();
        if (last.name == out.semantic_name && last.type == type && last.kind == kind &&
            last.interpolation.GetKind() == interpolation.GetKind() &&
            last.reg + last.indices.size() == out.register_index &&
            last.col == out.first_component && last.cols == out.component_count) {
          last.indices.push_back(out.semantic_index);
          continue;
        }
      }
      groups.push_back({out.semantic_name, type, interpolation, out.register_index,
                        out.first_component, out.component_count, 0, kind, {out.semantic_index}});
    }
    auto &signature = dm->GetInputSignature();
    signature.ClearElements();
    unsigned occupied[32] = {};
    for (const auto &g : groups)
      for (unsigned row = 0; row < g.indices.size(); ++row) {
        const unsigned mask = ((1u << g.cols) - 1) << g.col;
        if (occupied[g.reg + row] & mask)
          throw std::runtime_error("overlapping upstream input elements");
        occupied[g.reg + row] |= mask;
      }
    std::map<unsigned, unsigned> systemIDs;
    for (const auto &e : original) if (e->GetKind() != DXIL::SemanticKind::Arbitrary) {
      if (geometry && e->IsAllocated() && std::any_of(groups.begin(), groups.end(), [&](const Group &g) {
            return g.kind == e->GetKind() && g.name == e->GetName();
          })) continue;
      std::unique_ptr<DxilSignatureElement> copy(new DxilSignatureElement(*e));
      // System values are linked by their system semantic. The consumer may
      // originally have packed them in a register now used by an upstream
      // arbitrary element; choose free internal input storage in that case.
      if (copy->IsAllocated()) {
        bool allocated = false;
        for (unsigned row = 0; row + copy->GetRows() <= 32 && !allocated; ++row)
          for (unsigned col = 0; col + copy->GetCols() <= 4 && !allocated; ++col) {
            unsigned mask = ((1u << copy->GetCols()) - 1) << col;
            bool free = true;
            for (unsigned r = 0; r < copy->GetRows(); ++r)
              free &= !(occupied[row + r] & mask);
            if (!free) continue;
            copy->SetStartRow(row); copy->SetStartCol(col);
            for (unsigned r = 0; r < copy->GetRows(); ++r) occupied[row + r] |= mask;
            allocated = true;
          }
        if (!allocated) throw std::runtime_error("linked system inputs exceed signature storage");
      }
      systemIDs[e->GetID()] = signature.AppendElement(std::move(copy));
    }
    for (auto &g : groups) {
      auto e = signature.CreateElement();
      e->Initialize(g.name, g.type, g.interpolation, g.indices.size(), g.cols,
                    g.reg, g.col, DxilSignatureElement::kUndefinedID, g.indices);
      e->SetKind(g.kind);
      e->SetUsageMask((1u << g.cols) - 1);
      g.id = signature.AppendElement(std::move(e));
    }
    struct Location { unsigned id, row, col; bool valid; };
    auto locate = [&](unsigned reg, unsigned col) -> Location {
      for (const auto &g : groups)
        if (reg >= g.reg && reg < g.reg + g.indices.size() &&
            col >= g.col && col < g.col + g.cols)
          return {g.id, reg - g.reg, col - g.col, true};
      return {0, 0, 0, false};
    };
    std::vector<CallInst *> loads;
    for (auto &f : *parsed.get()) for (auto &block : f) for (auto &inst : block)
      if (auto *call = dyn_cast<CallInst>(&inst))
        if (call->getCalledFunction() && call->getCalledFunction()->getName().startswith("dx.op.loadInput."))
          loads.push_back(call);
    for (auto *old : loads) {
      auto *id = dyn_cast<ConstantInt>(old->getArgOperand(1));
      auto *column = dyn_cast<ConstantInt>(old->getArgOperand(3));
      if (!id || !column) throw std::runtime_error("nonconstant register-linkage ID or column");
      const auto &in = oldElement(id->getZExtValue());
      if (in.GetKind() != DXIL::SemanticKind::Arbitrary && systemIDs.count(in.GetID())) {
        old->setArgOperand(1, ConstantInt::get(old->getArgOperand(1)->getType(), systemIDs.at(in.GetID())));
        continue;
      }
      if (column->getZExtValue() >= in.GetCols())
        throw std::runtime_error("register-linkage column outside signature");
      IRBuilder<> at(old);
      auto *i32 = at.getInt32Ty();
      const unsigned col = unsigned(in.GetStartCol()) + column->getZExtValue();
      auto read = [&](Location location, Value *row) -> Value * {
        if (!location.valid) return UndefValue::get(old->getType());
        auto *type = signature.GetElement(location.id).GetCompType().IsFloatTy() ?
            at.getFloatTy() : static_cast<Type *>(i32);
        auto *call = at.CreateCall(dm->GetOP()->GetOpFunc(DXIL::OpCode::LoadInput, type),
            {old->getArgOperand(0), at.getInt32(location.id), row,
             at.getInt8(location.col), old->getArgOperand(4)});
        call->setDebugLoc(old->getDebugLoc());
        return call->getType() == old->getType() ? static_cast<Value *>(call) :
            at.CreateBitCast(call, old->getType());
      };
      Value *value = nullptr;
      auto *oldRow = old->getArgOperand(2);
      if (auto *row = dyn_cast<ConstantInt>(oldRow)) {
        auto location = locate(unsigned(in.GetStartRow()) + row->getZExtValue(), col);
        if (in.GetKind() != DXIL::SemanticKind::Arbitrary) {
          location = {0, 0, 0, false};
          if (row->getZExtValue() < in.GetSemanticIndexVec().size())
            for (const auto &g : groups) {
              if (g.kind != in.GetKind() || g.name != in.GetName()) continue;
              const auto index = in.GetSemanticIndexVec()[row->getZExtValue()];
              const auto found = std::find(g.indices.begin(), g.indices.end(), index);
              if (found != g.indices.end() && col >= g.col && col < g.col + g.cols)
                location = {g.id, unsigned(found - g.indices.begin()), col - g.col, true};
            }
        }
        value = read(location, at.getInt32(location.row));
      } else {
        // Preserve dynamic array access directly when the linked rows still
        // form one rectangle. Only irregular layouts require selection.
        auto first = locate(in.GetStartRow(), col);
        bool rectangular = first.valid;
        for (unsigned row = 1; row < in.GetRows() && rectangular; ++row) {
          auto next = locate(unsigned(in.GetStartRow()) + row, col);
          rectangular = next.valid && next.id == first.id &&
              next.col == first.col && next.row == first.row + row;
        }
        if (rectangular) {
          auto *row = first.row ? at.CreateAdd(oldRow, at.getInt32(first.row)) : oldRow;
          auto &e = signature.GetElement(first.id);
          e.SetDynIdxCompMask(e.GetDynIdxCompMask() | (1u << first.col));
          value = read(first, row);
        } else {
          std::function<Value *(unsigned, unsigned)> select = [&](unsigned begin, unsigned end) -> Value * {
            if (end - begin == 1) {
              auto location = locate(unsigned(in.GetStartRow()) + begin, col);
              return read(location, at.getInt32(location.row));
            }
            unsigned mid = begin + (end - begin) / 2;
            auto *left = select(begin, mid); auto *right = select(mid, end);
            return at.CreateSelect(at.CreateICmpULT(oldRow, at.getInt32(mid)), left, right);
          };
          if (!in.GetRows()) throw std::runtime_error("empty register input array");
          value = select(0, in.GetRows());
        }
      }
      old->replaceAllUsesWith(value); old->eraseFromParent();
    }
    if (verifyModule(*parsed.get())) throw std::runtime_error("invalid register-linkage IR");
    dm->GetSerializedViewIdState().clear();
    DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    CComPtr<AbstractMemoryStream> bitcode, output;
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); WriteBitcodeToFile(parsed.get().get(), stream); }
    SerializeDxilContainerForModule(dm, bitcode, nullptr, output,
        StringRef(), SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("register-linkage allocation failed");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset = uint32_t(offsetof(DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + hashOffset,
        header->ContainerSizeInBytes - hashOffset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &e) {
    SetError(error, error_size, e.what()); return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "unexpected register-linkage exception");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiRetypePackedUintVertexInputs(
    const void *code, size_t size, uint32_t register_mask,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!code || !size || !binary || !binary_size)
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  if (!register_mask) return SCORPI_DXBC_TO_DXIL_OK;
  try {
    using namespace llvm;
    using namespace hlsl;
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const DxilContainerHeader *>(normalized.data());
    if (!IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid packed vertex input container");
    auto *program = GetDxilProgramHeader(container, DFCC_DXIL);
    if (!program) throw std::runtime_error("missing packed vertex input program");
    LLVMContext context;
    auto source = MemoryBuffer::getMemBuffer(StringRef(
        GetDxilBitcodeData(program), GetDxilBitcodeSize(program)), "packed-input", false);
    auto parsed = parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid packed vertex input bitcode");
    auto *dm = DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm || !dm->GetShaderModel()->IsVS())
      throw std::runtime_error("packed vertex inputs require a vertex shader");
    std::set<unsigned> changed;
    for (auto &e : dm->GetInputSignature().GetElements()) {
      if (!e->IsAllocated() || e->GetKind() != DXIL::SemanticKind::Arbitrary ||
          !(e->GetCompType() == CompType::getF32())) continue;
      bool selected = false, unselected = false;
      for (unsigned row = 0; row < e->GetRows(); ++row) {
        const unsigned reg = unsigned(e->GetStartRow()) + row;
        if (reg < 32 && (register_mask & (uint32_t(1) << reg))) selected = true;
        else unselected = true;
      }
      if (!selected) continue;
      if (unselected) throw std::runtime_error("mixed packed vertex input array formats");
      e->SetCompType(CompType::getU32());
      changed.insert(e->GetID());
    }
    if (changed.empty()) return SCORPI_DXBC_TO_DXIL_OK;
    std::vector<CallInst *> loads;
    for (auto &f : *parsed.get()) for (auto &block : f) for (auto &inst : block)
      if (auto *call = dyn_cast<CallInst>(&inst))
        if (call->getCalledFunction() &&
            call->getCalledFunction()->getName().startswith("dx.op.loadInput."))
          loads.push_back(call);
    for (auto *call : loads) {
      auto *id = dyn_cast<ConstantInt>(call->getArgOperand(1));
      if (!id) throw std::runtime_error("dynamic packed vertex input ID");
      if (!changed.count(unsigned(id->getZExtValue()))) continue;
      if (!call->getType()->isFloatTy())
        throw std::runtime_error("packed vertex input load type disagrees with signature");
      IRBuilder<> at(call);
      auto *load = at.CreateCall(dm->GetOP()->GetOpFunc(DXIL::OpCode::LoadInput,
          Type::getInt32Ty(context)), {call->getArgOperand(0), call->getArgOperand(1),
          call->getArgOperand(2), call->getArgOperand(3), call->getArgOperand(4)});
      load->setDebugLoc(call->getDebugLoc());
      call->replaceAllUsesWith(at.CreateBitCast(load, call->getType()));
      call->eraseFromParent();
    }
    if (verifyModule(*parsed.get())) throw std::runtime_error("invalid packed vertex input IR");
    dm->GetSerializedViewIdState().clear();
    DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    CComPtr<AbstractMemoryStream> bitcode, output;
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); WriteBitcodeToFile(parsed.get().get(), stream); }
    SerializeDxilContainerForModule(dm, bitcode, nullptr, output,
        StringRef(), SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("packed vertex input allocation failed");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset = uint32_t(offsetof(DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + hashOffset,
        header->ContainerSizeInBytes - hashOffset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &e) {
    SetError(error, error_size, e.what()); return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "unexpected packed vertex input exception");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiRetypeShaderOutputs(
    const void *code, size_t size, const uint16_t component_types[32],
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!component_types || !binary || !binary_size)
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  try {
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(normalized.data());
    if (!hlsl::IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid output-linkage container");
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) throw std::runtime_error("missing output-linkage program");
    llvm::LLVMContext context;
    auto source = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)), "output-linkage", false);
    auto parsed = llvm::parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid output-linkage bitcode");
    auto *dm = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm || !(dm->GetShaderModel()->IsVS() || dm->GetShaderModel()->IsDS() ||
                 dm->GetShaderModel()->IsGS()))
      throw std::runtime_error("output linkage requires a rasterizer producer");
    const bool widened = ScorpiWidenMinimumPrecisionIO(*dm);
    std::map<unsigned, llvm::Type *> types;
    for (auto &element : dm->GetOutputSignature().GetElements()) {
      // System values and non-rasterized streams retain their ABI.
      if (element->GetKind() != hlsl::DXIL::SemanticKind::Arbitrary ||
          element->GetOutputStream() != 0) continue;
      unsigned selected = 0;
      for (unsigned row = 0; row < element->GetRows(); ++row) {
        const int reg = element->GetStartRow() + int(row);
        if (reg < 0 || reg >= 32) continue;
        for (unsigned col = element->GetStartCol();
             col < element->GetStartCol() + element->GetCols(); ++col) {
          const unsigned type = (component_types[reg] >> (4 * col)) & 15;
          if (!type) continue;
          if (type > 3 || (selected && selected != type))
            throw std::runtime_error("mixed component types within one linkage element");
          selected = type;
        }
      }
      if (!selected) continue;
      const auto type = selected == 1 ? hlsl::CompType::getU32() :
          selected == 2 ? hlsl::CompType::getI32() : hlsl::CompType::getF32();
      if (element->GetCompType() == type) continue;
      if (element->GetCompType().GetSizeInBits() != 32)
        throw std::runtime_error("output linkage requires 32-bit components");
      // D3D11.3 7.8.1: instructions interpret untyped 32-bit registers.
      // Match Metal's typed interface while preserving those register bits.
      element->SetCompType(type);
      types[element->GetID()] = selected == 3 ? llvm::Type::getFloatTy(context) :
          llvm::Type::getInt32Ty(context);
    }
    if (types.empty() && !widened) return SCORPI_DXBC_TO_DXIL_OK;
    std::vector<llvm::CallInst *> stores;
    for (auto &f : *parsed.get()) for (auto &block : f) for (auto &inst : block)
      if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst))
        if (call->getCalledFunction() &&
            call->getCalledFunction()->getName().startswith("dx.op.storeOutput."))
          stores.push_back(call);
    for (auto *call : stores) {
      auto *id = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1));
      if (!id) throw std::runtime_error("dynamic output linkage ID");
      auto type = types.find(unsigned(id->getZExtValue()));
      if (type == types.end()) continue;
      llvm::IRBuilder<> at(call);
      auto *value = call->getArgOperand(4);
      if (!value->getType()->isIntegerTy(32) && !value->getType()->isFloatTy())
        throw std::runtime_error("unsupported output linkage store type");
      auto *store = at.CreateCall(dm->GetOP()->GetOpFunc(hlsl::DXIL::OpCode::StoreOutput, type->second),
          {call->getArgOperand(0), call->getArgOperand(1), call->getArgOperand(2),
           call->getArgOperand(3), at.CreateBitCast(value, type->second)});
      store->setDebugLoc(call->getDebugLoc()); call->eraseFromParent();
    }
    if (llvm::verifyModule(*parsed.get())) throw std::runtime_error("invalid output linkage IR");
    dm->GetSerializedViewIdState().clear();
    hlsl::DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    CComPtr<hlsl::AbstractMemoryStream> bitcode, output;
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); llvm::WriteBitcodeToFile(parsed.get().get(), stream); }
    hlsl::SerializeDxilContainerForModule(dm, bitcode, nullptr, output,
        llvm::StringRef(), hlsl::SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("output linkage allocation failed");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<hlsl::DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset = uint32_t(offsetof(hlsl::DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + hashOffset,
        header->ContainerSizeInBytes - hashOffset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what());
    return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "unexpected output linkage exception");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiUnrollMeshOutputLoops(
    const void *code, size_t size, void **binary, size_t *binary_size,
    char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!binary || !binary_size) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  try {
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(normalized.data());
    if (!hlsl::IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid mesh shader container");
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) throw std::runtime_error("missing mesh shader program");
    llvm::LLVMContext context;
    auto source = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)), "mesh-output-loops", false);
    auto parsed = llvm::parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid mesh shader bitcode");
    auto *dm = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm) throw std::runtime_error("missing mesh shader module");
    if (!dm->GetShaderModel()->IsMS()) return SCORPI_DXBC_TO_DXIL_OK;
    const bool cullDistances = HasMeshCullDistances(*dm);
    if (!HasDynamicMeshOutputs(*parsed.get()) && !cullDistances) return SCORPI_DXBC_TO_DXIL_OK;
    if (HasDynamicMeshOutputs(*parsed.get())) {
      auto &registry = *llvm::PassRegistry::getPassRegistry();
      llvm::initializeCore(registry);
      llvm::initializeAnalysis(registry);
      llvm::initializeTransformUtils(registry);
      llvm::initializeScalarOpts(registry);
      llvm::legacy::PassManager passes;
      passes.add(new MeshOutputUnroll());
      passes.run(*parsed.get());
      if (HasDynamicMeshOutputs(*parsed.get())) throw std::runtime_error("mesh output row cannot be resolved at compile time");
    }
    if (cullDistances) {
      LowerMeshCullDistances(*dm);
      hlsl::DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    }
    if (llvm::verifyModule(*parsed.get())) throw std::runtime_error("invalid mesh output rewrite IR");
    CComPtr<hlsl::AbstractMemoryStream> bitcode, output;
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); llvm::WriteBitcodeToFile(parsed.get().get(), stream); }
    hlsl::SerializeDxilContainerForModule(dm, bitcode, nullptr, output,
        llvm::StringRef(), hlsl::SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("failed to allocate unrolled mesh shader");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<hlsl::DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset = static_cast<uint32_t>(offsetof(hlsl::DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + hashOffset,
        header->ContainerSizeInBytes - hashOffset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what());
    return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  }
}

namespace {
using TextureKind = hlsl::DXIL::ResourceKind;

uint32_t SingleSampleTextureRequirement(const hlsl::DxilResource &resource) {
  if (resource.GetRangeSize() != 1 || resource.GetSampleCount() > 1) return 0;
  switch (resource.GetKind()) {
  case TextureKind::Texture2DMS:
  case TextureKind::Texture2DMSArray:
    return SCORPI_SAMPLING_SINGLE_SAMPLE_TEXTURE;
  default: return 0;
  }
}

hlsl::DxilResource *GetFixedSrv(hlsl::DxilModule &dm, llvm::CallInst &handle) {
  using namespace llvm;
  using namespace hlsl;
  if (handle.getNumArgOperands() < 4) return nullptr;
  const auto *op = dyn_cast<ConstantInt>(handle.getArgOperand(0));
  if (!op) return nullptr;
  if (op->equalsInt(unsigned(DXIL::OpCode::CreateHandle))) {
    const auto *cls = dyn_cast<ConstantInt>(handle.getArgOperand(1));
    const auto *id = dyn_cast<ConstantInt>(handle.getArgOperand(2));
    if (!cls || !id || !cls->equalsInt(unsigned(DXIL::ResourceClass::SRV))) return nullptr;
    for (const auto &resource : dm.GetSRVs())
      if (id->equalsInt(resource->GetID())) return resource.get();
  } else if (op->equalsInt(unsigned(DXIL::OpCode::CreateHandleFromBinding))) {
    const auto *binding = dyn_cast<Constant>(handle.getArgOperand(1));
    if (!binding) return nullptr;
    const auto props = resource_helper::loadBindingFromConstant(*binding);
    if (props.resourceClass != unsigned(DXIL::ResourceClass::SRV) ||
        props.rangeLowerBound != props.rangeUpperBound) return nullptr;
    for (const auto &resource : dm.GetSRVs())
      if (resource->GetSpaceID() == props.spaceID && resource->GetLowerBound() == props.rangeLowerBound)
        return resource.get();
  }
  return nullptr;
}

bool CollectSingleSampleUses(llvm::Value *handle, llvm::SmallPtrSetImpl<llvm::CallInst *> &operations) {
  using namespace llvm;
  using hlsl::DXIL::OpCode;
  for (auto *user : handle->users()) {
    auto *call = dyn_cast<CallInst>(user);
    if (!call || !call->getCalledFunction() || !call->getCalledFunction()->getName().startswith("dx.op.") ||
        call->getNumArgOperands() < 2 || call->getArgOperand(1) != handle) return false;
    const auto *opcode = dyn_cast<ConstantInt>(call->getArgOperand(0));
    if (!opcode) return false;
    switch (static_cast<OpCode>(opcode->getZExtValue())) {
    case OpCode::AnnotateHandle:
      if (!isa<Constant>(call->getArgOperand(2)) || !CollectSingleSampleUses(call, operations)) return false;
      break;
    case OpCode::GetDimensions:
      for (auto *result : call->users()) {
        const auto *extract = dyn_cast<ExtractValueInst>(result);
        if (!extract || extract->getNumIndices() != 1) return false;
      }
      break;
    case OpCode::TextureLoad:
    case OpCode::Texture2DMSGetSamplePosition:
      break;
    default:
      return false;
    }
    operations.insert(call);
  }
  return true;
}

bool LowerSingleSampleTextureViews(hlsl::DxilModule &dm, const ScorpiSamplingRequirement *policy,
                                   size_t policy_count) {
  using namespace llvm;
  using namespace hlsl;
  using DXIL::OpCode;
  if (!policy_count) return false;
  struct Binding {
    bool supported = true;
    SmallPtrSet<CallInst *, 8> operations;
  };
  std::map<DxilResource *, Binding> selected;
  for (const auto &resource : dm.GetSRVs()) {
    const auto requirement = SingleSampleTextureRequirement(*resource);
    if (!requirement) continue;
    const auto reg = resource->GetLowerBound();
    for (size_t i = 0; i < policy_count; ++i) {
      const auto &entry = policy[i];
      if (entry.resource_class == 0 && entry.space == resource->GetSpaceID() &&
          (entry.requirements & requirement) && reg >= entry.base_register && reg - entry.base_register < entry.count) {
        selected.try_emplace(resource.get());
        break;
      }
    }
  }
  if (selected.empty()) return false;
  for (auto &function : *dm.GetModule()) for (auto &block : function)
    for (auto &instruction : block) {
      auto *call = dyn_cast<CallInst>(&instruction);
      if (!call || !call->getCalledFunction() || !call->getCalledFunction()->getName().startswith("dx.op.createHandle")) continue;
      const auto binding = selected.find(GetFixedSrv(dm, *call));
      if (binding != selected.end() && binding->second.supported)
        binding->second.supported = CollectSingleSampleUses(call, binding->second.operations);
    }
  bool changed = false;
  for (auto &[resource, binding] : selected) {
    if (!binding.supported || binding.operations.empty()) continue;
    const auto kind = resource->GetKind() == TextureKind::Texture2DMS ? TextureKind::Texture2D : TextureKind::Texture2DArray;
    for (auto *call : binding.operations) {
      IRBuilder<> b(call);
      const auto op = static_cast<OpCode>(cast<ConstantInt>(call->getArgOperand(0))->getZExtValue());
      switch (op) {
      case OpCode::AnnotateHandle: {
        auto properties = resource_helper::loadPropsFromConstant(*cast<Constant>(call->getArgOperand(2)));
        properties.setResourceKind(kind);
        properties.Typed.SampleCount = 0;
        call->setArgOperand(2, resource_helper::getAsConstant(
            properties, dm.GetOP()->GetResourcePropertiesType(), *dm.GetShaderModel()));
        break;
      }
      case OpCode::TextureLoad:
        // ld2dms on single-sample storage reads mip zero and ignores the sample operand.
        call->setArgOperand(2, b.getInt32(0));
        break;
      case OpCode::GetDimensions: {
        call->setArgOperand(2, b.getInt32(0));
        for (auto user = call->user_begin(); user != call->user_end();) {
          auto *extract = cast<ExtractValueInst>(*user++);
          if (*extract->idx_begin() != 3) continue;
          extract->replaceAllUsesWith(b.getInt32(1));
          extract->eraseFromParent();
        }
        break;
      }
      case OpCode::Texture2DMSGetSamplePosition:
        call->replaceAllUsesWith(Constant::getNullValue(call->getType()));
        call->eraseFromParent();
        break;
      default:
        llvm_unreachable("unexpected multisample texture operation");
      }
    }
    resource->SetKind(kind);
    resource->SetSampleCount(0);
    changed = true;
  }
  return changed;
}

TextureKind OriginalTextureKind(llvm::Value *value, hlsl::DxilModule &dm,
                                unsigned depth = 0) {
  if (!value || depth > 12) return TextureKind::Invalid;
  auto *call = llvm::dyn_cast<llvm::CallInst>(value);
  if (call && call->getNumArgOperands() > 2) {
    auto *opcode = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
    if (opcode) switch (static_cast<hlsl::DXIL::OpCode>(opcode->getZExtValue())) {
    case hlsl::DXIL::OpCode::AnnotateHandle:
      if (auto *properties = llvm::dyn_cast<llvm::Constant>(call->getArgOperand(2)))
        return hlsl::resource_helper::loadPropsFromConstant(*properties).getResourceKind();
      break;
    case hlsl::DXIL::OpCode::CreateHandle: {
      auto *type = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1));
      auto *id = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(2));
      if (!type || !id) break;
      const auto index = id->getZExtValue();
      if (type->getZExtValue() == unsigned(hlsl::DXIL::ResourceClass::SRV) &&
          index < dm.GetSRVs().size()) return dm.GetSRV(unsigned(index)).GetKind();
      if (type->getZExtValue() == unsigned(hlsl::DXIL::ResourceClass::UAV) &&
          index < dm.GetUAVs().size()) return dm.GetUAV(unsigned(index)).GetKind();
      break;
    }
    default: break;
    }
  }
  if (auto *select = llvm::dyn_cast<llvm::SelectInst>(value)) {
    auto a = OriginalTextureKind(select->getTrueValue(), dm, depth + 1);
    auto b = OriginalTextureKind(select->getFalseValue(), dm, depth + 1);
    return a == b ? a : TextureKind::Invalid;
  }
  if (auto *phi = llvm::dyn_cast<llvm::PHINode>(value)) {
    TextureKind result = TextureKind::Invalid;
    for (auto &incoming : phi->incoming_values()) {
      auto kind = OriginalTextureKind(incoming, dm, depth + 1);
      if (result != TextureKind::Invalid && result != kind) return TextureKind::Invalid;
      result = kind;
    }
    return result;
  }
  return TextureKind::Invalid;
}

// D3D gather offsets use the low six bits of each component as a signed
// value in [-32,31]; Metal honors only constant offsets in [-8,7]. Offsets
// outside that range move the normalized coordinate by whole texels of the
// gathered level instead, which addressing then treats as D3D does.
bool LowerProgrammableGatherOffsets(hlsl::DxilModule &dm) {
  std::vector<llvm::CallInst *> gathers;
  for (auto &function : dm.GetModule()->functions()) for (auto &block : function)
    for (auto &instruction : block) {
      auto *call = llvm::dyn_cast<llvm::CallInst>(&instruction);
      if (!call || call->getNumArgOperands() < 9 || !call->getCalledFunction() ||
          !call->getCalledFunction()->getName().startswith("dx.op.")) continue;
      auto *opcode = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
      if (opcode && (opcode->getZExtValue() == unsigned(hlsl::DXIL::OpCode::TextureGather) ||
                     opcode->getZExtValue() == unsigned(hlsl::DXIL::OpCode::TextureGatherCmp)))
        gathers.push_back(call);
    }
  bool changed = false;
  for (auto *call : gathers) {
    llvm::IRBuilder<> b(call);
    bool fold = false;
    llvm::Value *offsets[2]{};
    for (unsigned axis = 0; axis < 2; ++axis) {
      auto *offset = call->getArgOperand(7 + axis);
      if (llvm::isa<llvm::UndefValue>(offset)) continue;
      if (auto *constant = llvm::dyn_cast<llvm::ConstantInt>(offset)) {
        const int32_t wrapped = int32_t(uint32_t(constant->getZExtValue()) << 26) >> 26;
        if (wrapped >= -8 && wrapped <= 7) {
          if (wrapped != int32_t(constant->getSExtValue())) {
            call->setArgOperand(7 + axis, b.getInt32(uint32_t(wrapped)));
            changed = true;
          }
          continue;
        }
      }
      offsets[axis] = b.CreateAShr(b.CreateShl(offset, 26), 26);
      fold = true;
    }
    if (!fold) continue;
    auto *dimensions = b.CreateCall(dm.GetOP()->GetOpFunc(hlsl::DXIL::OpCode::GetDimensions, b.getVoidTy()),
        {b.getInt32(unsigned(hlsl::DXIL::OpCode::GetDimensions)), call->getArgOperand(1), b.getInt32(0)});
    for (unsigned axis = 0; axis < 2; ++axis) {
      if (!offsets[axis]) continue;
      auto *size = b.CreateUIToFP(b.CreateExtractValue(dimensions, {axis}), b.getFloatTy());
      call->setArgOperand(3 + axis, b.CreateFAdd(call->getArgOperand(3 + axis),
          b.CreateFDiv(b.CreateSIToFP(offsets[axis], b.getFloatTy()), size)));
      call->setArgOperand(7 + axis, b.getInt32(0));
    }
    changed = true;
  }
  return changed;
}

// D3D reads (0, 0) for an unbound resource or a sample index outside the
// resource's count; MSC's lowering returns a pattern position for both. Read
// the count from the resource, which is zero for a null descriptor. The view
// lowering replaces this query by the descriptor's sample-count word, whose
// center flag matches no standard pattern.
bool LowerTextureSamplePositions(hlsl::DxilModule &dm) {
  std::vector<llvm::CallInst *> calls;
  for (auto &function : dm.GetModule()->functions()) for (auto &block : function)
    for (auto &instruction : block) {
      auto *call = llvm::dyn_cast<llvm::CallInst>(&instruction);
      if (!call || call->getNumArgOperands() != 3 || !call->getCalledFunction() ||
          !call->getCalledFunction()->getName().startswith("dx.op.")) continue;
      auto *opcode = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
      if (opcode && opcode->getZExtValue() == unsigned(hlsl::DXIL::OpCode::Texture2DMSGetSamplePosition))
        calls.push_back(call);
    }
  for (auto *call : calls) {
    llvm::IRBuilder<> b(call);
    auto *dimensions = b.CreateCall(dm.GetOP()->GetOpFunc(hlsl::DXIL::OpCode::GetDimensions, b.getVoidTy()),
        {b.getInt32(unsigned(hlsl::DXIL::OpCode::GetDimensions)), call->getArgOperand(1), b.getInt32(scorpi::SamplePatternQuery)});
    auto *count = b.CreateExtractValue(dimensions, {3});
    llvm::Value *axes[2];
    for (unsigned axis = 0; axis < 2; ++axis)
      axes[axis] = StandardSamplePosition(b, count, call->getArgOperand(2), axis);
    ReplaceSamplePosition(call, axes);
  }
  return !calls.empty();
}

// D3D gathers the texel that lies off every face at a cube corner as the
// average of the other three; Metal repeats a face texel there.
bool LowerCubeGatherCorners(hlsl::DxilModule &dm) {
  std::vector<llvm::CallInst *> gathers;
  for (auto &function : dm.GetModule()->functions()) for (auto &block : function)
    for (auto &instruction : block) {
      auto *call = llvm::dyn_cast<llvm::CallInst>(&instruction);
      if (!call || call->getNumArgOperands() < 10 || !call->getCalledFunction() ||
          !call->getCalledFunction()->getName().startswith("dx.op.")) continue;
      auto *opcode = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
      if (!opcode || opcode->getZExtValue() != unsigned(hlsl::DXIL::OpCode::TextureGather)) continue;
      const auto kind = OriginalTextureKind(call->getArgOperand(1), dm);
      auto *result = llvm::dyn_cast<llvm::StructType>(call->getType());
      if ((kind == TextureKind::TextureCube || kind == TextureKind::TextureCubeArray) &&
          result && result->getNumElements() >= 4 && result->getElementType(0)->isFloatingPointTy())
        gathers.push_back(call);
    }
  for (auto *call : gathers) {
    // DXIL reads operation results only through extractvalue.
    std::vector<llvm::ExtractValueInst *> reads;
    for (auto *user : call->users()) {
      auto *read = llvm::dyn_cast<llvm::ExtractValueInst>(user);
      if (!read || read->getNumIndices() != 1) throw std::runtime_error("unsupported cube gather result use");
      reads.push_back(read);
    }
    llvm::IRBuilder<> b(call->getNextNode());
    auto *f32 = b.getFloatTy();
    auto fabs = [&](llvm::Value *x) {
      return b.CreateCall(dm.GetOP()->GetOpFunc(hlsl::DXIL::OpCode::FAbs, f32),
          {b.getInt32(unsigned(hlsl::DXIL::OpCode::FAbs)), x});
    };
    llvm::Value *x = call->getArgOperand(3), *y = call->getArgOperand(4), *z = call->getArgOperand(5);
    auto *ax = fabs(x), *ay = fabs(y), *az = fabs(z);
    // Face selection and face axes follow D3D: z wins ties, then y.
    auto *zMajor = b.CreateAnd(b.CreateFCmpOGE(az, ax), b.CreateFCmpOGE(az, ay));
    auto *yMajor = b.CreateAnd(b.CreateNot(zMajor), b.CreateFCmpOGE(ay, ax));
    auto neg = [&](llvm::Value *v) { return b.CreateFNeg(v); };
    auto pick = [&](llvm::Value *onX, llvm::Value *onY, llvm::Value *onZ) {
      return b.CreateSelect(zMajor, onZ, b.CreateSelect(yMajor, onY, onX));
    };
    auto *major = pick(ax, ay, az);
    auto *signX = b.CreateFCmpOLT(x, llvm::ConstantFP::get(f32, 0));
    auto *signY = b.CreateFCmpOLT(y, llvm::ConstantFP::get(f32, 0));
    auto *signZ = b.CreateFCmpOLT(z, llvm::ConstantFP::get(f32, 0));
    auto *s = pick(b.CreateSelect(signX, z, neg(z)), x, b.CreateSelect(signZ, neg(x), x));
    auto *t = pick(neg(y), b.CreateSelect(signY, neg(z), z), neg(y));
    auto *dimensions = b.CreateCall(dm.GetOP()->GetOpFunc(hlsl::DXIL::OpCode::GetDimensions, b.getVoidTy()),
        {b.getInt32(unsigned(hlsl::DXIL::OpCode::GetDimensions)), call->getArgOperand(1), b.getInt32(0)});
    auto *size = b.CreateUIToFP(b.CreateExtractValue(dimensions, {0}), f32);
    auto texel = [&](llvm::Value *coordinate) {
      auto *position = b.CreateFSub(b.CreateFMul(b.CreateFMul(b.CreateFAdd(b.CreateFDiv(coordinate, major),
          llvm::ConstantFP::get(f32, 1)), llvm::ConstantFP::get(f32, .5)), size), llvm::ConstantFP::get(f32, .5));
      return b.CreateCall(dm.GetOP()->GetOpFunc(hlsl::DXIL::OpCode::Round_ni, f32),
          {b.getInt32(unsigned(hlsl::DXIL::OpCode::Round_ni)), position});
    };
    auto *last = b.CreateFSub(size, llvm::ConstantFP::get(f32, 1));
    auto *i0 = texel(s), *j0 = texel(t);
    auto *left = b.CreateFCmpOLT(i0, llvm::ConstantFP::get(f32, 0)), *right = b.CreateFCmpOGE(i0, last);
    auto *top = b.CreateFCmpOLT(j0, llvm::ConstantFP::get(f32, 0)), *bottom = b.CreateFCmpOGE(j0, last);
    // Components x,y,z,w hold texels (i0,j1),(i1,j1),(i1,j0),(i0,j0).
    llvm::Value *missing[4] = {b.CreateAnd(left, bottom), b.CreateAnd(right, bottom),
                               b.CreateAnd(right, top), b.CreateAnd(left, top)};
    auto *corner = b.CreateAnd(b.CreateOr(left, right), b.CreateOr(top, bottom));
    llvm::Value *values[4], *sum = nullptr;
    for (unsigned c = 0; c < 4; ++c) {
      values[c] = b.CreateExtractValue(call, {c});
      sum = sum ? b.CreateFAdd(sum, values[c]) : values[c];
    }
    auto *third = llvm::ConstantFP::get(values[0]->getType(), 1.0 / 3.0);
    llvm::Value *corrected[4];
    for (unsigned c = 0; c < 4; ++c)
      corrected[c] = b.CreateSelect(b.CreateAnd(corner, missing[c]),
          b.CreateFMul(b.CreateFSub(sum, values[c]), third), values[c]);
    for (auto *read : reads) {
      const unsigned c = *read->idx_begin();
      if (c >= 4) continue;
      read->replaceAllUsesWith(corrected[c]);
      read->eraseFromParent();
    }
  }
  return !gathers.empty();
}
}

extern "C" int ScorpiLowerTypedBufferViews(const void *code, size_t size,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count,
    uint32_t metadata_space, uint32_t self_offset,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  return ScorpiLowerTypedBufferViewsWithOptions(code, size, bindings, binding_count,
      metadata_space, self_offset, 0, binary, binary_size, error, error_size);
}

extern "C" int ScorpiInspectVertexInputs(const void *code, size_t size,
    ScorpiVertexInput *inputs, size_t *count, char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!code || !size || !count) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  try {
    EnsureDxcStaticRuntimeInitialized();
    DxcMallocScope malloc_scope;
    auto normalized = NormalizeExistingDxil(code, size);
    if (normalized.empty()) throw std::runtime_error("expected DXIL program or container");
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(normalized.data());
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) throw std::runtime_error("missing DXIL program");
    llvm::LLVMContext context;
    auto buffer = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)), "vertex-input-reflection", false);
    auto parsed = llvm::parseBitcodeFile(buffer->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid DXIL bitcode");
    auto *dm = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm || !dm->GetShaderModel()->IsVS()) throw std::runtime_error("expected vertex shader");
    std::vector<ScorpiVertexInput> reflected;
    for (const auto &element : dm->GetInputSignature().GetElements()) {
      if (element->GetStartRow() < 0) continue; // hardware-generated input
      const auto &indices = element->GetSemanticIndexVec();
      for (unsigned row = 0; row < element->GetRows(); ++row) {
        if (row >= indices.size()) throw std::runtime_error("missing input semantic index");
        ScorpiVertexInput input{};
        input.register_index = element->GetStartRow() + row;
        input.semantic_index = indices[row];
        const char *name = element->GetName();
        if (!name || std::strlen(name) >= sizeof(input.name))
          throw std::runtime_error("input semantic name too long");
        std::strcpy(input.name, name);
        reflected.push_back(input);
      }
    }
    const size_t capacity = *count;
    *count = reflected.size();
    if (inputs) {
      if (capacity < reflected.size()) throw std::runtime_error("input reflection capacity exceeded");
      std::copy(reflected.begin(), reflected.end(), inputs);
    }
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &e) {
    SetError(error, error_size, e.what());
    return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
  } catch (...) {
    SetError(error, error_size, "unexpected vertex reflection exception");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

static bool SampleOnlyHandle(llvm::Value *handle) {
  llvm::SmallPtrSet<llvm::Value *, 16> visited;
  std::vector<llvm::Value *> pending{handle};
  bool sampled = false;
  while (!pending.empty()) {
    auto *value = pending.back(); pending.pop_back();
    if (!visited.insert(value).second) continue;
    for (auto *user : value->users()) {
      if (llvm::isa<llvm::PHINode>(user) || llvm::isa<llvm::SelectInst>(user)) {
        pending.push_back(user); continue;
      }
      auto *call = llvm::dyn_cast<llvm::CallInst>(user);
      if (!call || !call->getCalledFunction() ||
          !call->getCalledFunction()->getName().startswith("dx.op.") ||
          call->getNumArgOperands() < 2 || call->getArgOperand(1) != value) return false;
      auto *opcode = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
      if (!opcode) return false;
      using Op = hlsl::DXIL::OpCode;
      switch (Op(opcode->getZExtValue())) {
      case Op::AnnotateHandle: pending.push_back(call); break;
      case Op::Sample: case Op::SampleBias: case Op::SampleLevel: case Op::SampleGrad:
      case Op::SampleCmp: case Op::SampleCmpLevelZero: case Op::SampleCmpLevel:
      case Op::SampleCmpBias: case Op::SampleCmpGrad:
      case Op::TextureGather: case Op::TextureGatherCmp:
        sampled = true; break;
      default: return false;
      }
    }
  }
  return sampled;
}

static void SetSampleOnly(ScorpiSamplingBinding &, bool) {}
static void SetSampleOnly(ScorpiDescriptorAccess &r, bool value) { r.sample_only = value; }
static uint32_t SampleOnly(const ScorpiSamplingBinding &) { return 0; }
static uint32_t SampleOnly(const ScorpiDescriptorAccess &r) { return r.sample_only; }
static void SetSampleOnly(ScorpiSamplingBindingPolicy &, bool) {}
static uint32_t SampleOnly(const ScorpiSamplingBindingPolicy &) { return 0; }

static void SetBindingRequirements(ScorpiSamplingBinding &, uint32_t) {}
static void SetBindingRequirements(ScorpiDescriptorAccess &, uint32_t) {}
static void SetBindingRequirements(ScorpiSamplingBindingPolicy &binding, uint32_t requirements) {
  binding.requirements |= requirements;
}


template <typename Binding>
static int InspectBindings(const void *code, size_t size,
    const void *metadata, size_t metadata_size, Binding *bindings,
    size_t *count, bool access_only, uint32_t *sampler_requirements = nullptr,
    bool reflect_binding_policies = false) {
  if (!code || !size || !count) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  try {
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, metadata, metadata_size);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(normalized.data());
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    llvm::LLVMContext context;
    auto buffer = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)), "sampling-reflection", false);
    auto parsed = llvm::parseBitcodeFile(buffer->getMemBufferRef(), context);
    if (!parsed) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    auto *dm = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    if (sampler_requirements) *sampler_requirements = ScorpiSamplerRequirements(*dm, reflect_binding_policies);
    std::vector<Binding> ranges;
    const auto appendRange = [&](uint32_t resourceClass, uint32_t space,
                                 uint32_t first, uint32_t count) {
      Binding range{};
      range.resource_class = resourceClass;
      range.space = space;
      range.base_register = first;
      range.count = count;
      ranges.push_back(range);
    };
    const auto declarations = [&] {
      for (const auto &r : dm->GetSRVs())
        appendRange(0, r->GetSpaceID(), r->GetLowerBound(), r->GetRangeSize());
      for (const auto &r : dm->GetUAVs())
        appendRange(1, r->GetSpaceID(), r->GetLowerBound(), r->GetRangeSize());
      for (const auto &r : dm->GetSamplers())
        appendRange(3, r->GetSpaceID(), r->GetLowerBound(), r->GetRangeSize());
    };
    if (!access_only) declarations();
    bool unknown_handle = false;
    std::map<std::array<uint32_t, 3>, uint32_t> fixed_requirements;
    // SamplingRequirements queries whole declarations for dynamic handles,
    // but single registers for constant handles. Expose both observations so
    // the renderer can identify equivalent policies without keying on every
    // descriptor's position within a bindless array. Keep the declarations:
    // texture-layout lowering also observes their union.
    for (auto &function : *parsed.get()) for (auto &block : function)
      for (auto &instruction : block) {
        auto *call = llvm::dyn_cast<llvm::CallInst>(&instruction);
        if (!call || !call->getCalledFunction() ||
            !call->getCalledFunction()->getName().startswith("dx.op.")) continue;
        if (call->getNumArgOperands() < 4) {
          unknown_handle |= call->getCalledFunction()->getName().startswith("dx.op.createHandle");
          continue;
        }
        auto *opcode = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
        if (!opcode) continue;
        uint32_t cls = 0, space = 0;
        uint64_t first = 0, end = 0;
        llvm::Value *index = nullptr;
        if (opcode->getZExtValue() == unsigned(hlsl::DXIL::OpCode::CreateHandle)) {
          auto *type = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1));
          auto *id = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(2));
          if (!type || !id) { unknown_handle = true; continue; }
          cls = uint32_t(type->getZExtValue());
          const hlsl::DxilResourceBase *resource = nullptr;
          const auto slot = id->getZExtValue();
          // Range IDs are metadata IDs, not necessarily vector positions.
          if (cls == 0) for (const auto &r : dm->GetSRVs()) if (r->GetID() == slot) resource = r.get();
          if (cls == 1) for (const auto &r : dm->GetUAVs()) if (r->GetID() == slot) resource = r.get();
          if (cls == 3) for (const auto &r : dm->GetSamplers()) if (r->GetID() == slot) resource = r.get();
          if (!resource) { if (cls != 2) unknown_handle = true; continue; }
          space = resource->GetSpaceID(); first = resource->GetLowerBound();
          end = first + resource->GetRangeSize(); index = call->getArgOperand(3);
        } else if (opcode->getZExtValue() == unsigned(hlsl::DXIL::OpCode::CreateHandleFromBinding)) {
          auto *binding = llvm::dyn_cast<llvm::Constant>(call->getArgOperand(1));
          if (!binding) { unknown_handle = true; continue; }
          const auto r = hlsl::resource_helper::loadBindingFromConstant(*binding);
          cls = r.resourceClass; space = r.spaceID; first = r.rangeLowerBound;
          end = uint64_t(r.rangeUpperBound) + 1; index = call->getArgOperand(2);
          if (!access_only && (cls == 0 || cls == 1 || cls == 3) && end > first)
            appendRange(cls, space, uint32_t(first),
                uint32_t(std::min<uint64_t>(end - first, UINT32_MAX)));
        } else if (opcode->getZExtValue() == unsigned(hlsl::DXIL::OpCode::CreateHandleFromHeap)) {
          const auto *sampler = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(2));
          if (!sampler) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
          const bool samplerHeap = !sampler->isZero();
          const auto *slot = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1));
          const uint32_t first = slot ? uint32_t(slot->getZExtValue()) : 0u;
          const uint32_t count = slot ? 1u : samplerHeap ? SCORPI_METADATA_SAMPLER_DESCRIPTORS :
              SCORPI_METADATA_RESOURCE_DESCRIPTORS;
          uint32_t classes = samplerHeap ? (1u << 3) : 0;
          if (!samplerHeap) {
            llvm::SmallVector<llvm::Value *, 8> pending{call};
            llvm::SmallPtrSet<llvm::Value *, 8> seen;
            while (!pending.empty()) {
              auto *handle = pending.pop_back_val();
              if (!seen.insert(handle).second) continue;
              for (auto *user : handle->users()) {
                if (llvm::isa<llvm::PHINode>(user) || llvm::isa<llvm::SelectInst>(user)) {
                  pending.push_back(user);
                  continue;
                }
                auto *annotation = llvm::dyn_cast<llvm::CallInst>(user);
                if (!annotation || !annotation->getCalledFunction() ||
                    !annotation->getCalledFunction()->getName().startswith("dx.op.annotateHandle"))
                  continue;
                if (const auto *props = llvm::dyn_cast<llvm::Constant>(annotation->getArgOperand(2))) {
                  const auto type = hlsl::resource_helper::loadPropsFromConstant(*props).getResourceClass();
                  if (unsigned(type) < 3) classes |= 1u << unsigned(type);
                }
              }
            }
            if (!classes && !call->use_empty()) classes = 7;
          }
          for (uint32_t type = 0; type < 4; ++type) {
            if (!(classes & (1u << type))) continue;
            appendRange(type, SCORPI_DIRECT_HEAP_REGISTER_SPACE, first, count);
            if (access_only) SetSampleOnly(ranges.back(), type == 0 && SampleOnlyHandle(call));
          }
          continue;
        } else if (call->getCalledFunction()->getName().startswith("dx.op.createHandle")) {
          // Do not narrow declarations for an unrecognized handle producer.
          unknown_handle = true;
        }
        auto *constant = llvm::dyn_cast_or_null<llvm::ConstantInt>(index);
        if (!index || (cls != 0 && cls != 1 && cls != 3)) continue;
        const auto before = ranges.size();
        if (constant && constant->getZExtValue() >= first && constant->getZExtValue() < end) {
          const auto slot = uint32_t(constant->getZExtValue());
          appendRange(cls, space, slot, 1);
          if (reflect_binding_policies && cls <= 1) {
            if (ScorpiRawHandleUsesAlignedLoad(*dm, call))
              fixed_requirements[{cls, space, slot}] |= SCORPI_SAMPLING_RAW_ALIGNED_16;
            if (cls == 0) {
              const auto texture = ScorpiFixedTextureRequirements(*dm, call);
              if (texture) fixed_requirements[{cls, space, slot}] |= texture;
              if (const auto *srv = GetFixedSrv(*dm, *call)) {
                const auto layout = SingleSampleTextureRequirement(*srv);
                if (layout) fixed_requirements[{cls, space, slot}] |= layout;
              }
            }
          }
        } else if (access_only && end > first)
          appendRange(cls, space, uint32_t(first),
              uint32_t(std::min<uint64_t>(end - first, UINT32_MAX)));
        if (access_only && ranges.size() != before)
          SetSampleOnly(ranges.back(), cls == 0 && SampleOnlyHandle(call));
      }
    if (access_only && unknown_handle) declarations();
    const auto identity = [](const Binding &r) {
      return std::array<uint32_t, 5>{r.resource_class, r.space, r.base_register, r.count, SampleOnly(r)};
    };
    std::sort(ranges.begin(), ranges.end(), [&](const auto &a, const auto &b) { return identity(a) < identity(b); });
    ranges.erase(std::unique(ranges.begin(), ranges.end(), [&](const auto &a, const auto &b) {
      return identity(a) == identity(b);
    }), ranges.end());
    const auto capacity = *count;
    *count = ranges.size();
    if (bindings) {
      if (capacity < ranges.size()) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
      if (!fixed_requirements.empty())
        for (auto &range : ranges) {
          if (range.count != 1) continue;
          const auto found = fixed_requirements.find({range.resource_class, range.space, range.base_register});
          if (found != fixed_requirements.end()) SetBindingRequirements(range, found->second);
        }
      std::copy(ranges.begin(), ranges.end(), bindings);
    }
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (...) { return SCORPI_DXBC_TO_DXIL_INVALID_SHADER; }
}

extern "C" int ScorpiInspectSamplingBindings(const void *code, size_t size,
    const void *metadata, size_t metadata_size, ScorpiSamplingBinding *bindings, size_t *count) {
  return InspectBindings(code, size, metadata, metadata_size, bindings, count, false);
}

extern "C" int ScorpiInspectSamplingBindingsWithRequirements(const void *code, size_t size,
    const void *metadata, size_t metadata_size, ScorpiSamplingBinding *bindings,
    size_t *count, uint32_t *sampler_requirements) {
  return InspectBindings(code, size, metadata, metadata_size, bindings, count, false, sampler_requirements);
}

extern "C" int ScorpiInspectSamplingBindingPolicies(const void *code, size_t size,
    const void *metadata, size_t metadata_size, ScorpiSamplingBindingPolicy *bindings,
    size_t *count, uint32_t *sampler_requirements) {
  return InspectBindings(code, size, metadata, metadata_size, bindings, count,
      false, sampler_requirements, bindings != nullptr);
}

extern "C" int ScorpiInspectDescriptorAccess(const void *code, size_t size,
    const void *metadata, size_t metadata_size, ScorpiDescriptorAccess *bindings, size_t *count) {
  return InspectBindings(code, size, metadata, metadata_size, bindings, count, true);
}

extern "C" int ScorpiLowerTypedBufferViewsWithOptions(const void *code, size_t size,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count,
    uint32_t metadata_space, uint32_t self_offset, uint32_t options,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  if (options & ~(SCORPI_SHADER_NATIVE_TEXTURES | SCORPI_SHADER_NO_MINMAX_FILTERING))
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  return ScorpiLowerTypedBufferViewsWithSamplingPolicy(code, size, bindings, binding_count,
      metadata_space, self_offset, options, nullptr, 0, binary, binary_size, error, error_size);
}

static bool RemoveIgnoredEarlyDepthOutputs(hlsl::DxilModule &dm) {
  using namespace hlsl;
  using namespace llvm;
  if (!dm.GetShaderModel()->IsPS() || !dm.m_ShaderFlags.GetForceEarlyDepthStencil()) return false;
  auto &signature = dm.GetOutputSignature();
  const auto ignored = [](const DxilSignatureElement &element) {
    return element.IsAnyDepth() || element.GetKind() == DXIL::SemanticKind::StencilRef;
  };
  if (std::none_of(signature.GetElements().begin(), signature.GetElements().end(),
      [&](const std::unique_ptr<DxilSignatureElement> &element) { return ignored(*element); })) return false;
  // D3D11.3 16.12.1: forced early tests also perform the depth write before
  // the PS. Shader depth exports are ignored, including conservative depth,
  // and so is the stencil reference the early test has already used.
  // Metal would otherwise apply the exported values again after shader effects.
  DxilSignature original(signature);
  signature.ClearElements();
  std::vector<unsigned> remap(original.GetElements().size(), UINT_MAX);
  for (const auto &element : original.GetElements()) {
    if (ignored(*element)) continue;
    auto copy = signature.CreateElement();
    copy->Initialize(element->GetName(), element->GetCompType(), *element->GetInterpolationMode(),
        element->GetRows(), element->GetCols(), element->GetStartRow(), element->GetStartCol(),
        DxilSignatureElement::kUndefinedID, element->GetSemanticIndexVec());
    copy->SetKind(element->GetKind());
    copy->SetUsageMask(element->GetUsageMask());
    copy->SetDynIdxCompMask(element->GetDynIdxCompMask());
    copy->SetOutputStream(element->GetOutputStream());
    remap.at(element->GetID()) = signature.AppendElement(std::move(copy));
  }
  std::vector<CallInst *> stores;
  for (auto &function : *dm.GetModule()) for (auto &block : function) for (auto &instruction : block)
    if (auto *call = dyn_cast<CallInst>(&instruction))
      if (call->getCalledFunction() && call->getCalledFunction()->getName().startswith("dx.op.storeOutput.")) stores.push_back(call);
  for (auto *store : stores) {
    auto *id = dyn_cast<ConstantInt>(store->getArgOperand(1));
    if (!id || id->getZExtValue() >= remap.size()) throw std::runtime_error("invalid early-depth output signature ID");
    const unsigned mapped = remap[id->getZExtValue()];
    if (mapped == UINT_MAX) store->eraseFromParent();
    else store->setArgOperand(1, ConstantInt::get(id->getType(), mapped));
  }
  dm.GetSerializedViewIdState().clear();
  return true;
}

extern "C" int ScorpiInspectRootBufferDimensionMask(const void *code, size_t size,
    const void *metadata, size_t metadata_size,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count, uint64_t *mask) {
  if (!code || !size || !mask || (!bindings && binding_count) || binding_count > 64)
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *mask = 0;
  try {
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, metadata, metadata_size);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(normalized.data());
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    llvm::LLVMContext context;
    auto buffer = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)), "root-buffer-dimensions", false);
    auto parsed = llvm::parseBitcodeFile(buffer->getMemBufferRef(), context);
    if (!parsed) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    auto *dm = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    *mask = ScorpiRootBufferDimensionMask(*dm, bindings, binding_count);
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (...) { return SCORPI_DXBC_TO_DXIL_INVALID_SHADER; }
}

extern "C" int ScorpiLowerTypedBufferViewsWithSamplingPolicy(const void *code, size_t size,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count,
    uint32_t metadata_space, uint32_t self_offset, uint32_t options,
    const ScorpiSamplingRequirement *policy, size_t policy_count,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!binary || !binary_size || !code || !size || (!bindings && binding_count) ||
      (!policy && policy_count) ||
      (options & ~(SCORPI_SHADER_NATIVE_TEXTURES | SCORPI_SHADER_NO_MINMAX_FILTERING | SCORPI_SHADER_BINDING_POLICY |
          SCORPI_SHADER_NATIVE_TYPED_BUFFERS | SCORPI_SHADER_TYPED_DIMENSIONS_ONLY |
          SCORPI_SHADER_FLUSH_FP32_COMPARISON_INPUTS | SCORPI_SHADER_FLUSH_FP32_ARITHMETIC |
          SCORPI_SHADER_FLAT_FLOAT_INPUT_BITS | SCORPI_SHADER_NATIVE_LINEAR_BORDER |
          SCORPI_SHADER_UNORM24_DEPTH | SCORPI_SHADER_DEFER_UNORM24_DEPTH | SCORPI_SHADER_SPECIALIZE_SAMPLERS |
          SCORPI_SHADER_NATIVE_COMPARISON_LEVEL | SCORPI_SHADER_LOGICAL_TEXTURE_SAMPLES |
          SCORPI_SHADER_NATIVE_VIEW_RELATIVE_TYPED_BUFFERS)))
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  try {
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(normalized.data());
    if (!hlsl::IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid typed-buffer shader container");
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) throw std::runtime_error("typed-buffer shader has no DXIL program");
    llvm::LLVMContext context;
    auto source = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)), "typed-buffer", false);
    auto parsed = llvm::parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid typed-buffer shader bitcode");
    auto *dm = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm) throw std::runtime_error("missing typed-buffer shader module");
    const bool trace = std::getenv("SCORPI_SHADER_TRACE") != nullptr;
    auto instructions = [&]() { size_t n = 0; for (const auto &f : *parsed.get()) for (const auto &b : f) n += b.size(); return n; };
    const size_t before = trace ? instructions() : 0;
    // Share the existing module parse and leave ordinary wave operations native.
    const bool lowered_waves = ScorpiLowerWaveOps(*dm);
    const bool lowered_buffers = ScorpiLowerTypedBuffers(
        *dm, bindings, binding_count, metadata_space, self_offset, options,
        policy, policy_count);
    const bool removed_early_depth = RemoveIgnoredEarlyDepthOutputs(*dm);
    const bool preserved_discard_writes = scorpi::PreservePixelDiscardWrites(*dm);
    // D3D hardware treats pow2 partitioning as integer. Any power-of-two
    // rounding requested by the application is already in its hull shader.
    using hlsl::DXIL::TessellatorPartitioning;
    const bool integer_partition = dm->GetShaderModel()->IsHS() &&
        dm->GetTessellatorPartitioning() == TessellatorPartitioning::Pow2;
    if (integer_partition)
      dm->SetTessellatorPartitioning(TessellatorPartitioning::Integer);
    if (!lowered_waves && !lowered_buffers && !integer_partition && !removed_early_depth && !preserved_discard_writes)
      return SCORPI_DXBC_TO_DXIL_OK;
    if (trace) std::fprintf(stderr, "shader lowering options=%u requirements=%zu instructions_before=%zu instructions_after=%zu\n",
        options, policy_count, before, instructions());
    if (llvm::verifyModule(*parsed.get())) throw std::runtime_error("invalid typed-buffer lowering IR");
    hlsl::DxilModule::ClearDxilMetadata(*parsed.get());
    dm->EmitDxilMetadata();
    CComPtr<hlsl::AbstractMemoryStream> bitcode, output;
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); llvm::WriteBitcodeToFile(parsed.get().get(), stream); }
    hlsl::SerializeDxilContainerForModule(dm, bitcode, nullptr, output,
        llvm::StringRef(), hlsl::SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("failed to allocate typed-buffer shader");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<hlsl::DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset = static_cast<uint32_t>(offsetof(hlsl::DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + hashOffset,
        header->ContainerSizeInBytes - hashOffset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what());
    return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "typed-buffer lowering failed");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiInspectAtomic64Requirements(const void *code, size_t size, uint32_t *required) {
  if (!code || !size || !required) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *required = 0;
  try {
    DxcMallocScope malloc_scope;
    auto *container = hlsl::IsDxilContainerLike(code, size);
    const hlsl::DxilProgramHeader *program = nullptr;
    if (container) {
      if (!hlsl::IsValidDxilContainer(container, size)) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
      program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
      if (!program) return SCORPI_DXBC_TO_DXIL_OK;
      // Ordinary container shaders avoid another LLVM parse.
      if (auto *part = hlsl::GetDxilPartByType(container, hlsl::DFCC_FeatureInfo)) {
        if (part->PartSize >= sizeof(hlsl::DxilShaderFeatureInfo)) {
          hlsl::DxilShaderFeatureInfo features;
          std::memcpy(&features, hlsl::GetDxilPartData(part), sizeof(features));
          constexpr uint64_t atomicFeatures = hlsl::DXIL::ShaderFeatureInfo_Int64Ops |
              hlsl::DXIL::ShaderFeatureInfo_AtomicInt64OnTypedResource |
              hlsl::DXIL::ShaderFeatureInfo_AtomicInt64OnGroupShared |
              hlsl::DXIL::ShaderFeatureInfo_AtomicInt64OnHeapResource;
          if (!(features.FeatureFlags & atomicFeatures))
            return SCORPI_DXBC_TO_DXIL_OK;
        }
      }
    } else if (IsDxilProgram(code, size)) {
      // Windows shader DDIs supply the DXIL program without its container.
      // Classify it before pipeline/root creation just as we do after
      // normalization; otherwise lowering and binding disagree on the ABI.
      program = static_cast<const hlsl::DxilProgramHeader *>(code);
    } else {
      // Shader model 5 token streams cannot express i64 atomics.
      return SCORPI_DXBC_TO_DXIL_OK;
    }
    llvm::LLVMContext context;
    auto source = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)), "atomic64-inspection", false);
    auto parsed = llvm::parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
    // Opcode inspection needs only instructions. Loading a DxilModule also
    // decodes resource metadata, which can be incomplete in converted DXBC
    // and is not needed to determine whether any i64 atomics are present.
    *required = ScorpiClassifyAtomic64(*parsed.get());
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (...) { return SCORPI_DXBC_TO_DXIL_INVALID_SHADER; }
}

extern "C" int ScorpiInspectAtomic64(const void *code, size_t size, int *required) {
  if (!required) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  uint32_t requirements=0;
  const auto status=ScorpiInspectAtomic64Requirements(code,size,&requirements);
  *required=requirements!=0;return status;
}

extern "C" int ScorpiEmulateAtomic64(const void *code, size_t size, uint32_t lock_space,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  return ScorpiEmulateAtomic64WithOptions(code,size,lock_space,bindings,binding_count,0,binary,binary_size,error,error_size);
}

extern "C" int ScorpiEmulateAtomic64WithOptions(const void *code, size_t size, uint32_t lock_space,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count, int native_minmax,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  return ScorpiEmulateAtomic64WithNativeResult(code, size, lock_space, bindings,
      binding_count, native_minmax, nullptr, binary, binary_size, error, error_size);
}

extern "C" int ScorpiEmulateAtomic64WithNativeResult(const void *code, size_t size, uint32_t lock_space,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count, int native_minmax,
    int *emitted_native, void **binary, size_t *binary_size, char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (emitted_native) *emitted_native = 0;
  if (!binary || !binary_size || !code || !size || (!bindings && binding_count))
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  try {
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(normalized.data());
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) throw std::runtime_error("atomic shader has no DXIL program");
    llvm::LLVMContext context;
    auto source = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)), "atomic64", false);
    auto parsed = llvm::parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid atomic shader bitcode");
    auto *dm = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm) throw std::runtime_error("missing atomic shader module");
    bool native = false;
    if (!ScorpiLowerAtomic64(*dm, lock_space, bindings, binding_count, native_minmax != 0, native))
      return SCORPI_DXBC_TO_DXIL_OK;
    if (llvm::verifyModule(*parsed.get(), &llvm::errs())) throw std::runtime_error("invalid atomic lowering IR");
    hlsl::DxilModule::ClearDxilMetadata(*parsed.get()); dm->EmitDxilMetadata();
    CComPtr<hlsl::AbstractMemoryStream> bitcode, output;
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); llvm::WriteBitcodeToFile(parsed.get().get(), stream); }
    hlsl::SerializeDxilContainerForModule(dm, bitcode, nullptr, output,
        llvm::StringRef(), hlsl::SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("failed to allocate atomic shader");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<hlsl::DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset = static_cast<uint32_t>(offsetof(hlsl::DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + hashOffset,
        header->ContainerSizeInBytes - hashOffset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    if (emitted_native) *emitted_native = native;
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &exception) {
    SetError(error, error_size, exception.what());
    return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "atomic lowering failed");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiPromoteTexture1D(const void *code, size_t size,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  return ScorpiLowerTextureLayouts(code,size,0,nullptr,0,binary,binary_size,error,error_size);
}

extern "C" int ScorpiLowerTextureLayouts(const void *code, size_t size, int split_msaa8,
    const ScorpiSamplingRequirement *policy, size_t policy_count,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!binary || !binary_size || !code || !size || (policy_count && !policy))
    return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr; *binary_size = 0;
  try {
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(normalized.data());
    if (!hlsl::IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid texture shader container");
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) throw std::runtime_error("texture shader has no DXIL program");
    llvm::LLVMContext context;
    auto source = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)),
        "texture-1d", false);
    auto parsed = llvm::parseBitcodeFile(source->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid texture shader bitcode");
    auto *dm = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm) throw std::runtime_error("missing texture shader module");
    auto promoted = [](TextureKind kind) {
      return kind == TextureKind::Texture1D ? TextureKind::Texture2D :
          kind == TextureKind::Texture1DArray ? TextureKind::Texture2DArray : kind;
    };
    // Before the eight-sample split and single-sample views, which rewrite
    // the sample count this lowering reads.
    bool changed = LowerTextureSamplePositions(*dm);
    if (split_msaa8) {
      std::string message;
      bool split = false;
      if (!scorpi::PrepareMsaa8TextureLoads(*dm,message,split,policy,policy_count)) throw std::runtime_error(message);
      changed |= split;
    }
    changed |= LowerSingleSampleTextureViews(*dm, policy, policy_count);
    changed |= LowerProgrammableGatherOffsets(*dm);
    changed |= LowerCubeGatherCorners(*dm);
    for (const auto &resource : dm->GetSRVs()) changed |= promoted(resource->GetKind()) != resource->GetKind();
    for (const auto &resource : dm->GetUAVs()) changed |= promoted(resource->GetKind()) != resource->GetKind();
    if (!changed) return SCORPI_DXBC_TO_DXIL_OK;

    std::vector<llvm::CallInst *> annotated;
    for (auto &function : *parsed.get()) for (auto &block : function)
      for (auto &instruction : block) {
        auto *call = llvm::dyn_cast<llvm::CallInst>(&instruction);
        if (!call || !call->getNumArgOperands()) continue;
        auto *opcodeValue = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
        if (!opcodeValue || !call->getCalledFunction() ||
            !call->getCalledFunction()->getName().startswith("dx.op.")) continue;
        const auto opcode = static_cast<hlsl::DXIL::OpCode>(opcodeValue->getZExtValue());
        if (opcode == hlsl::DXIL::OpCode::AnnotateHandle) {
          annotated.push_back(call);
          continue;
        }
        if (call->getNumArgOperands() < 2) continue;
        const auto kind = OriginalTextureKind(call->getArgOperand(1), *dm);
        if (kind != TextureKind::Texture1D && kind != TextureKind::Texture1DArray) continue;
        const bool array = kind == TextureKind::Texture1DArray;
        const auto zero = llvm::ConstantInt::get(llvm::Type::getInt32Ty(context), 0);
        const auto half = llvm::ConstantFP::get(llvm::Type::getFloatTy(context), 0.5);
        switch (opcode) {
        case hlsl::DXIL::OpCode::Sample:
        case hlsl::DXIL::OpCode::SampleBias:
        case hlsl::DXIL::OpCode::SampleLevel:
        case hlsl::DXIL::OpCode::SampleGrad:
        case hlsl::DXIL::OpCode::SampleCmp:
        case hlsl::DXIL::OpCode::SampleCmpLevelZero:
        case hlsl::DXIL::OpCode::TextureGather:
        case hlsl::DXIL::OpCode::TextureGatherCmp:
          if (array) call->setArgOperand(5, call->getArgOperand(4));
          call->setArgOperand(4, half);
          call->setArgOperand(8, zero);
          if (opcode == hlsl::DXIL::OpCode::SampleGrad) {
            call->setArgOperand(11, llvm::ConstantFP::get(llvm::Type::getFloatTy(context), 0));
            call->setArgOperand(14, llvm::ConstantFP::get(llvm::Type::getFloatTy(context), 0));
          }
          break;
        case hlsl::DXIL::OpCode::TextureLoad:
          if (array) call->setArgOperand(5, call->getArgOperand(4));
          call->setArgOperand(4, zero);
          call->setArgOperand(7, zero);
          break;
        case hlsl::DXIL::OpCode::TextureStore:
          if (array) call->setArgOperand(4, call->getArgOperand(3));
          call->setArgOperand(3, zero);
          break;
        case hlsl::DXIL::OpCode::AtomicBinOp:
          if (array) call->setArgOperand(5, call->getArgOperand(4));
          call->setArgOperand(4, zero);
          break;
        case hlsl::DXIL::OpCode::AtomicCompareExchange:
          if (array) call->setArgOperand(4, call->getArgOperand(3));
          call->setArgOperand(3, zero);
          break;
        case hlsl::DXIL::OpCode::CalculateLOD:
          if (array) call->setArgOperand(5, call->getArgOperand(4));
          call->setArgOperand(4, half);
          break;
        case hlsl::DXIL::OpCode::GetDimensions: {
          std::vector<llvm::ExtractValueInst *> extracts;
          for (auto *user : call->users()) {
            auto *extract = llvm::dyn_cast<llvm::ExtractValueInst>(user);
            if (!extract) throw std::runtime_error("unsupported 1D dimensions consumer");
            extracts.push_back(extract);
          }
          for (auto *extract : extracts) {
            if (extract->getNumIndices() != 1) throw std::runtime_error("unsupported 1D dimensions result");
            unsigned index = *extract->idx_begin();
            // DXBC resinfo requires zero for dimensions that do not exist.
            // The physical 2D height and mip count must not leak into them.
            if (index == 2 || (!array && index == 1)) {
              extract->replaceAllUsesWith(zero);
              extract->eraseFromParent();
              continue;
            }
            if (array && index == 1) index = 2;
            if (index == *extract->idx_begin()) continue;
            auto *replacement = llvm::ExtractValueInst::Create(call, {index}, "", extract);
            extract->replaceAllUsesWith(replacement);
            extract->eraseFromParent();
          }
          break;
        }
        default:
          throw std::runtime_error("unsupported 1D texture DXIL operation");
        }
      }
    for (auto *call : annotated)
      if (auto *constant = llvm::dyn_cast<llvm::Constant>(call->getArgOperand(2))) {
        auto properties = hlsl::resource_helper::loadPropsFromConstant(*constant);
        const auto kind = promoted(properties.getResourceKind());
        if (kind != properties.getResourceKind()) {
          properties.setResourceKind(kind);
          call->setArgOperand(2, hlsl::resource_helper::getAsConstant(
              properties, dm->GetOP()->GetResourcePropertiesType(), *dm->GetShaderModel()));
        }
      }
    for (auto &resource : dm->GetSRVs()) resource->SetKind(promoted(resource->GetKind()));
    for (auto &resource : dm->GetUAVs()) resource->SetKind(promoted(resource->GetKind()));
    if (llvm::verifyModule(*parsed.get())) throw std::runtime_error("invalid promoted texture IR");
    hlsl::DxilModule::ClearDxilMetadata(*parsed.get());
    dm->EmitDxilMetadata();
    CComPtr<hlsl::AbstractMemoryStream> bitcode, output;
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    { raw_stream_ostream stream(bitcode.p); llvm::WriteBitcodeToFile(parsed.get().get(), stream); }
    hlsl::SerializeDxilContainerForModule(dm, bitcode, nullptr, output,
        llvm::StringRef(), hlsl::SerializeDxilFlags::None);
    auto *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("failed to allocate promoted texture shader");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<hlsl::DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset = static_cast<uint32_t>(offsetof(hlsl::DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + hashOffset,
        header->ContainerSizeInBytes - hashOffset, header->Hash.Digest);
    *binary = result; *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &e) {
    SetError(error, error_size, e.what());
    return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error, error_size, "unexpected 1D texture promotion failure");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

static int CreateGeometryCaptureBinary(
    const void *code, size_t size, uint32_t register_space,
    uint32_t vertices_per_primitive, int capture, uint32_t *vertex_stride, void **binary,
    size_t *binary_size, char *error_message, size_t error_message_size,
    ScorpiGeometryCaptureLayout *layout, bool compacted = false, unsigned tessellation_mode = 0,
    uint32_t rasterized_stream = 0, bool patch_capture_domain = false) {
  SetError(error_message, error_message_size, "");
  if (!binary || !binary_size || !vertex_stride) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *binary = nullptr;
  *binary_size = 0;
  const char *phase = "parse source";
  try {
    DxcMallocScope malloc_scope;
    auto normalized = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(normalized.data());
    if (!hlsl::IsValidDxilContainer(container, normalized.size()))
      throw std::runtime_error("invalid replay shader container");
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) throw std::runtime_error("replay shader has no DXIL program");
    llvm::LLVMContext context;
    auto buffer = llvm::MemoryBuffer::getMemBuffer(
        llvm::StringRef(hlsl::GetDxilBitcodeData(program),
                        hlsl::GetDxilBitcodeSize(program)), "raster-replay", false);
    auto parsed = llvm::parseBitcodeFile(buffer->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid replay shader bitcode");
    auto *dxil = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    std::string error;
    if (!dxil) throw std::runtime_error("missing DXIL module");
    phase = "inline legacy subroutines";
    ScorpiInlineDxbcCaptureSubroutines(*dxil);
    phase = "generate capture IR";
    std::unique_ptr<llvm::Module> generated;
    if (patch_capture_domain) {
      generated = scorpi::CreateGeometryPatchDomainModule(*dxil, error);
    } else if (tessellation_mode == 7) {
      if(!scorpi::PrepareTessellationPixelPatchId(*dxil,register_space,error))throw std::runtime_error(error);
      generated=std::move(parsed.get());
    } else if (tessellation_mode == 5) {
      if(!scorpi::PrepareTessellationPatchBias(*dxil,register_space,error))throw std::runtime_error(error);
      generated=std::move(parsed.get());
    } else if (tessellation_mode == 1) {
      if(!scorpi::PrepareTessellationPatchBias(*dxil,register_space,error))throw std::runtime_error(error);
      if (!scorpi::PrepareTessellationCaptureDomain(*dxil,*vertex_stride,error,register_space)) throw std::runtime_error(error);
      generated=std::move(parsed.get());
    } else if (tessellation_mode == 4) {
      generated=scorpi::CreateGeometryCaptureModule(*dxil,register_space,vertices_per_primitive,true,
          *vertex_stride,error,nullptr,false,false,true);
    } else if (tessellation_mode == 3) {
      ScorpiGeometryCaptureLayout replay{};
      replay.max_vertices=vertices_per_primitive;replay.instance_count=1;replay.vertices_per_primitive=vertices_per_primitive;
      replay.stream_mask=1;
      for(const auto &e:dxil->GetOutputSignature().GetElements()) replay.vertex_stride+=e->GetRows()*e->GetCols()*4;
      generated=scorpi::CreateGeometryCaptureModule(*dxil,register_space,vertices_per_primitive,false,
          *vertex_stride,error,&replay,true,true);
    } else if (tessellation_mode == 2 || tessellation_mode == 6) {
      generated=scorpi::CreateGeometryCaptureModule(*dxil,register_space,vertices_per_primitive,true,
          *vertex_stride,error,nullptr,false,true,false,tessellation_mode == 6);
    } else if (layout) {
      if (!scorpi::GetGeometryCaptureLayout(*dxil, *layout, error)) throw std::runtime_error(error);
      *vertex_stride = layout->vertex_stride;
      if (capture) {
        if (!scorpi::PrepareGeometryShaderCapture(*dxil, register_space, *layout, error,
            capture == 2 || capture == 3, capture == 1 || capture == 2)) throw std::runtime_error(error);
        if (capture == SCORPI_GEOMETRY_CAPTURE_NO_RASTER &&
            scorpi::GeometryInputPatchSize(*dxil) &&
            !scorpi::PrepareGeometryPatchHullShader(*dxil, *layout, error))
          throw std::runtime_error(error);
        generated = std::move(parsed.get());
      } else generated = scorpi::CreateGeometryCaptureModule(*dxil, register_space,
          layout->vertices_per_primitive, false, *vertex_stride, error, layout,
          compacted, false, false, false, rasterized_stream);
    } else generated = scorpi::CreateGeometryCaptureModule(*dxil, register_space,
        vertices_per_primitive, capture, *vertex_stride, error);
    if (!generated) throw std::runtime_error(error);
    dxil = &generated->GetOrCreateDxilModule();
    hlsl::DxilModule::ClearDxilMetadata(*generated);
    phase = "emit capture metadata";
    dxil->EmitDxilMetadata();
    CComPtr<hlsl::AbstractMemoryStream> bitcode, output;
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &bitcode));
    IFT(hlsl::CreateMemoryStream(DxcGetThreadMallocNoRef(), &output));
    {
      raw_stream_ostream stream(bitcode.p);
      llvm::WriteBitcodeToFile(generated.get(), stream);
    }
    phase = "serialize capture container";
    hlsl::SerializeDxilContainerForModule(dxil, bitcode, nullptr, output,
        llvm::StringRef(), hlsl::SerializeDxilFlags::None);
    void *result = std::malloc(output->GetPtrSize());
    if (!result) throw std::runtime_error("failed to allocate replay shader");
    std::memcpy(result, output->GetPtr(), output->GetPtrSize());
    auto *header = static_cast<hlsl::DxilContainerHeader *>(result);
    constexpr uint32_t hashOffset =
        static_cast<uint32_t>(offsetof(hlsl::DxilContainerHeader, Version));
    ComputeHashRetail(static_cast<const uint8_t *>(result) + hashOffset,
        header->ContainerSizeInBytes - hashOffset, header->Hash.Digest);
    *binary = result;
    *binary_size = output->GetPtrSize();
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &e) {
    SetError(error_message, error_message_size, (std::string(phase) + ": " + e.what()).c_str());
    return SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED;
  } catch (...) {
    SetError(error_message, error_message_size, "unexpected raster replay conversion failure");
    return SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR;
  }
}

extern "C" int ScorpiCreateTessellationCaptureShader(
    const void *code, size_t size, uint32_t space, uint32_t vertices, uint32_t mode,
    uint32_t *stride, void **binary, size_t *binary_size, char *error, size_t error_size) {
  if(mode < 1 || mode > 7) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  return CreateGeometryCaptureBinary(code,size,space,vertices,1,stride,binary,binary_size,error,error_size,nullptr,false,mode);
}

extern "C" int ScorpiCreateGeometryCaptureShader(
    const void *code, size_t size, uint32_t space, uint32_t vertices,
    int capture, uint32_t *stride, void **binary, size_t *binary_size,
    char *error, size_t error_size) {
  return CreateGeometryCaptureBinary(code, size, space, vertices, capture,
      stride, binary, binary_size, error, error_size, nullptr);
}

extern "C" int ScorpiCreateGeometryShaderCapture(
    const void *code, size_t size, uint32_t space, int capture,
    ScorpiGeometryCaptureLayout *layout, void **binary, size_t *binary_size,
    char *error, size_t error_size) {
  if (!layout) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  uint32_t stride = 0;
  return CreateGeometryCaptureBinary(code, size, space, 0, capture,
      &stride, binary, binary_size, error, error_size, layout);
}

extern "C" int ScorpiCreateGeometryPatchDomainShader(const void *hull_code,
    size_t hull_size, void **binary, size_t *binary_size, char *error, size_t error_size) {
  uint32_t stride = 0;
  return CreateGeometryCaptureBinary(hull_code, hull_size, 0, 0, 0,
      &stride, binary, binary_size, error, error_size, nullptr, false, 0, 0, true);
}

extern "C" int ScorpiCreateCompactedGeometryReplayShader(
    const void *code, size_t size, uint32_t space, ScorpiGeometryCaptureLayout *layout,
    void **binary, size_t *binary_size, char *error, size_t error_size) {
  if (!layout) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  uint32_t stride = 0;
  return CreateGeometryCaptureBinary(code, size, space, 0, 0, &stride,
      binary, binary_size, error, error_size, layout, true);
}

extern "C" int ScorpiCreateCompactedGeometryReplayShaderForStream(
    const void *code, size_t size, uint32_t space, uint32_t rasterized_stream,
    ScorpiGeometryCaptureLayout *layout, void **binary, size_t *binary_size,
    char *error, size_t error_size) {
  if (!layout) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  uint32_t stride = 0;
  return CreateGeometryCaptureBinary(code, size, space, 0, 0, &stride,
      binary, binary_size, error, error_size, layout, true, 0, rasterized_stream);
}

extern "C" int ScorpiGetGeometryCaptureElements(const void *code, size_t size,
    ScorpiGeometryCaptureElement *elements, uint32_t capacity, uint32_t *count,
    char *error, size_t error_size) {
  SetError(error, error_size, "");
  if (!count || (capacity && !elements)) return SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT;
  *count = 0;
  try {
    DxcMallocScope malloc_scope;
    auto binary = ConvertToDxilBinary(code, size, nullptr, 0);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(binary.data());
    if (!hlsl::IsValidDxilContainer(container, binary.size())) throw std::runtime_error("invalid capture container");
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) throw std::runtime_error("missing capture DXIL program");
    llvm::LLVMContext context;
    auto buffer = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)), "capture-signature", false);
    auto parsed = llvm::parseBitcodeFile(buffer->getMemBufferRef(), context);
    if (!parsed) throw std::runtime_error("invalid capture bitcode");
    auto *dm = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dm) throw std::runtime_error("missing capture module");
    std::vector<ScorpiGeometryCaptureElement> rows;
    uint32_t offset = 0;
    for (const auto &element : dm->GetOutputSignature().GetElements()) {
      const auto &e = *element;
      if (e.GetCompType().Is64Bit() || e.GetCompType().Is16Bit())
        throw std::runtime_error("capture requires 32-bit signature storage");
      if (std::strlen(e.GetName()) >= sizeof(ScorpiGeometryCaptureElement::semantic_name))
        throw std::runtime_error("capture semantic name too long");
      for (uint32_t row = 0; row < e.GetRows(); ++row) {
        ScorpiGeometryCaptureElement out{};
        std::memcpy(out.semantic_name, e.GetName(), std::strlen(e.GetName()));
        out.semantic_index = e.GetSemanticIndexVec().at(row);
        out.register_index = e.GetStartRow() + row;
        out.start_component = e.GetStartCol(); out.component_count = e.GetCols();
        out.byte_offset = offset; out.stream = e.GetOutputStream();
        rows.push_back(out); offset += e.GetCols() * 4;
      }
    }
    *count = static_cast<uint32_t>(rows.size());
    if (capacity < rows.size()) {
      if (!capacity) return SCORPI_DXBC_TO_DXIL_OK;
      throw std::runtime_error("capture element capacity too small");
    }
    std::copy(rows.begin(), rows.end(), elements);
    return SCORPI_DXBC_TO_DXIL_OK;
  } catch (const std::exception &e) { SetError(error, error_size, e.what()); }
  catch (...) { SetError(error, error_size, "unexpected capture signature exception"); }
  return SCORPI_DXBC_TO_DXIL_INVALID_SHADER;
}

// This deliberately recognizes a narrow, side-effect-free mask producer rather
// than inferring shader behavior from a hash or from the output signature alone.
extern "C" uint32_t ScorpiInspectCoverageShader(
    const void *code, size_t size, const void *metadata, size_t metadata_size) {
  try {
    DxcMallocScope malloc_scope;
    auto binary = ConvertToDxilBinary(code, size, metadata, metadata_size);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(binary.data());
    if (!hlsl::IsValidDxilContainer(container, binary.size())) return 0;
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) return 0;
    llvm::LLVMContext context;
    auto buffer = llvm::MemoryBuffer::getMemBuffer(
        llvm::StringRef(hlsl::GetDxilBitcodeData(program),
                        hlsl::GetDxilBitcodeSize(program)), "coverage", false);
    auto parsed = llvm::parseBitcodeFile(buffer->getMemBufferRef(), context);
    if (!parsed) return 0;
    auto &module = *parsed.get();
    auto *dxil = hlsl::DxilModule::TryGetDxilModule(&module);
    if (!dxil || !dxil->GetUAVs().empty() ||
        dxil->m_ShaderFlags.GetResourceDescriptorHeapIndexing()) return 0;
    if (dxil->GetShaderModel()->IsVS()) return SCORPI_COVERAGE_REPLAY_SAFE_VERTEX;
    if (dxil->GetShaderModel()->IsHS()) return SCORPI_COVERAGE_REPLAY_SAFE_HULL;
    if (dxil->GetShaderModel()->IsDS()) return SCORPI_COVERAGE_REPLAY_SAFE_DOMAIN;
    if (!dxil->GetShaderModel()->IsPS()) return 0;
    const auto &outputs = dxil->GetOutputSignature().GetElements();
    if (outputs.size() != 1 || outputs[0]->GetKind() != hlsl::DXIL::SemanticKind::Target ||
        outputs[0]->GetSemanticStartIndex() != 0 || outputs[0]->GetRows() != 1 ||
        outputs[0]->GetCompType().GetKind() != hlsl::DXIL::ComponentType::U32) return 0;
    auto *entry = dxil->GetEntryFunction();
    if (!entry || entry->size() != 1) return 0;
    llvm::CallInst *coverage = nullptr;
    unsigned components = 0;
    auto constant = [](llvm::Value *v, uint64_t expected) {
      auto *c = llvm::dyn_cast<llvm::ConstantInt>(v);
      return c && c->getZExtValue() == expected;
    };
    for (auto &inst : entry->front()) {
      if (llvm::isa<llvm::ReturnInst>(inst)) continue;
      auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
      if (!call || !call->getCalledFunction()) return 0;
      auto name = call->getCalledFunction()->getName();
      if (name == "dx.op.coverage.i32" && call->getNumArgOperands() == 1 &&
          constant(call->getArgOperand(0), 91) && !coverage) {
        coverage = call;
      } else if (name == "dx.op.storeOutput.i32" &&
                 call->getNumArgOperands() == 5 && coverage &&
                 constant(call->getArgOperand(0), 5) &&
                 constant(call->getArgOperand(1), 0) &&
                 constant(call->getArgOperand(2), 0) &&
                 call->getArgOperand(4) == coverage) {
        auto *column = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(3));
        if (!column || column->getZExtValue() > 3) return 0;
        unsigned bit = 1u << column->getZExtValue();
        if (components & bit) return 0;
        components |= bit;
      } else return 0;
    }
    return coverage && (components & 1) ? SCORPI_COVERAGE_MASK_PIXEL : 0;
  } catch (...) { return 0; }
}

// A symbolic bit map is stronger than evaluating a few test inputs: it proves
// both union and parity are preserved for every coverage mask and primitive.
extern "C" uint32_t ScorpiInspectCoverageTransform(const void *code, size_t size,
    const void *metadata, size_t metadata_size, uint32_t samples,
    uint32_t output_masks[16]) {
  if (!output_masks || (samples != 4 && samples != 8 && samples != 16)) return 0;
  try {
    DxcMallocScope malloc_scope;
    auto binary = ConvertToDxilBinary(code, size, metadata, metadata_size);
    auto *container = reinterpret_cast<const hlsl::DxilContainerHeader *>(binary.data());
    if (!hlsl::IsValidDxilContainer(container, binary.size())) return 0;
    auto *program = hlsl::GetDxilProgramHeader(container, hlsl::DFCC_DXIL);
    if (!program) return 0;
    llvm::LLVMContext context;
    auto buffer = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(
        hlsl::GetDxilBitcodeData(program), hlsl::GetDxilBitcodeSize(program)), "coverage-transform", false);
    auto parsed = llvm::parseBitcodeFile(buffer->getMemBufferRef(), context);
    if (!parsed) return 0;
    auto *dxil = hlsl::DxilModule::TryGetDxilModule(parsed.get().get());
    if (!dxil || !dxil->GetShaderModel()->IsPS() || !dxil->GetUAVs().empty() ||
        dxil->m_ShaderFlags.GetResourceDescriptorHeapIndexing()) return 0;
    const auto &outputs = dxil->GetOutputSignature().GetElements();
    if (outputs.size() != 1 || outputs[0]->GetKind() != hlsl::DXIL::SemanticKind::Target ||
        outputs[0]->GetSemanticStartIndex() != 0 || outputs[0]->GetRows() != 1 ||
        outputs[0]->GetCompType().GetKind() != hlsl::DXIL::ComponentType::U32) return 0;
    auto *entry = dxil->GetEntryFunction();
    if (!entry || entry->size() != 1) return 0;
    using Bits = std::array<int, 32>; // -1 means zero; otherwise input bit index.
    Bits zero; zero.fill(-1);
    Bits red = zero;
    std::vector<std::pair<llvm::Value *, Bits>> values;
    auto find = [&](llvm::Value *value, Bits &bits) {
      if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(value)) {
        if (c->isZero()) { bits = zero; return true; }
        return false;
      }
      for (const auto &known : values) if (known.first == value) { bits = known.second; return true; }
      return false;
    };
    auto constant = [](llvm::Value *value, uint64_t expected) {
      auto *c = llvm::dyn_cast<llvm::ConstantInt>(value);
      return c && c->getZExtValue() == expected;
    };
    unsigned components = 0;
    bool coverage = false;
    for (auto &inst : entry->front()) {
      if (llvm::isa<llvm::ReturnInst>(inst)) continue;
      if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
        if (!call->getCalledFunction()) return 0;
        auto name = call->getCalledFunction()->getName();
        if (name == "dx.op.coverage.i32" && call->getNumArgOperands() == 1 &&
            constant(call->getArgOperand(0), 91)) {
          Bits bits = zero;
          for (unsigned bit = 0; bit < samples; ++bit) bits[bit] = int(bit);
          values.emplace_back(call, bits); coverage = true;
        } else if (name == "dx.op.storeOutput.i32" && call->getNumArgOperands() == 5 &&
            constant(call->getArgOperand(0), 5) && constant(call->getArgOperand(1), 0) &&
            constant(call->getArgOperand(2), 0)) {
          auto *column = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(3));
          Bits bits;
          if (!column || column->getZExtValue() > 3 || !find(call->getArgOperand(4), bits)) return 0;
          unsigned index = unsigned(column->getZExtValue());
          if (components & (1u << index)) return 0;
          components |= 1u << index;
          if (!index) red = bits;
        } else return 0;
        continue;
      }
      auto *op = llvm::dyn_cast<llvm::BinaryOperator>(&inst);
      if (!op || !op->getType()->isIntegerTy(32)) return 0;
      Bits a, b, result = zero;
      auto *amount = llvm::dyn_cast<llvm::ConstantInt>(op->getOperand(1));
      if ((op->getOpcode() == llvm::Instruction::Shl || op->getOpcode() == llvm::Instruction::LShr) &&
          amount && amount->getZExtValue() < 32 && find(op->getOperand(0), a)) {
        int shift = int(amount->getZExtValue());
        for (int bit = 0; bit < 32; ++bit) {
          int source = bit + (op->getOpcode() == llvm::Instruction::Shl ? -shift : shift);
          if (source >= 0 && source < 32) result[bit] = a[source];
        }
      } else if (op->getOpcode() == llvm::Instruction::And && amount && find(op->getOperand(0), a)) {
        for (unsigned bit = 0; bit < 32; ++bit)
          if (amount->getZExtValue() & (1ull << bit)) result[bit] = a[bit];
      } else if ((op->getOpcode() == llvm::Instruction::Or || op->getOpcode() == llvm::Instruction::Xor) &&
          find(op->getOperand(0), a) && find(op->getOperand(1), b)) {
        for (unsigned bit = 0; bit < 32; ++bit) {
          if (a[bit] >= 0 && b[bit] >= 0 && a[bit] != b[bit]) return 0;
          result[bit] = op->getOpcode() == llvm::Instruction::Xor && a[bit] == b[bit] ?
              -1 : std::max(a[bit], b[bit]);
        }
      } else return 0;
      values.emplace_back(op, result);
    }
    if (!coverage || !(components & 1)) return 0;
    for (int bit = 0; bit < 4; ++bit) if (red[bit] != bit) return 0;
    uint32_t masks[16] = {};
    for (unsigned bit = 0; bit < 32; ++bit)
      if (red[bit] >= 0) masks[red[bit]] |= uint32_t(1) << bit;
    std::copy(masks, masks + 16, output_masks);
    return 1;
  } catch (...) { return 0; }
}
