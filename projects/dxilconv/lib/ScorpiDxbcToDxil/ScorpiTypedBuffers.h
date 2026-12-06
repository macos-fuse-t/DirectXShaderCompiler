#pragma once
#include "ScorpiDxbcToDxil.h"
namespace llvm { class CallInst; class Value; }
namespace hlsl { class DxilModule; }
bool ScorpiInlineDxbcSubroutines(hlsl::DxilModule &module);
bool ScorpiInlineDxbcCaptureSubroutines(hlsl::DxilModule &module);
bool ScorpiWidenMinimumPrecisionIO(hlsl::DxilModule &module);
uint32_t ScorpiSamplerRequirements(hlsl::DxilModule &module, bool reflectOffsetTextures = false);
bool ScorpiRawHandleUsesAlignedLoad(hlsl::DxilModule &module, llvm::CallInst *handle);
uint32_t ScorpiFixedTextureRequirements(hlsl::DxilModule &module, llvm::CallInst *handle);
bool ScorpiHasTypedUavStores(hlsl::DxilModule &module);
bool ScorpiLowerTypedBuffers(hlsl::DxilModule &module,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count,
    uint32_t metadata_space, uint32_t self_offset, uint32_t options,
    const ScorpiSamplingRequirement *policy, size_t policy_count);

llvm::Value *ScorpiAtomic64Origin(hlsl::DxilModule &, llvm::Value *,
    const ScorpiTypedBufferBinding *, size_t, uint32_t);

uint64_t ScorpiRootBufferDimensionMask(hlsl::DxilModule &,
    const ScorpiTypedBufferBinding *, size_t);
