#pragma once

#include <cstdint>
#include <string>
#include "ScorpiDxbcToDxil.h"

#include <vector>
namespace llvm {
class CallInst;
}
namespace hlsl {
class DxilModule;
class DxilSignature;
}
namespace scorpi {
void DemoteCaptureRouting(hlsl::DxilSignature &signature);
void DemoteCullDistance(hlsl::DxilSignature &signature);
void DemoteClipDistance(hlsl::DxilSignature &signature);
void DuplicateClipDistanceOutputs(hlsl::DxilModule &module);
bool PreservePixelDiscardWrites(hlsl::DxilModule &module);
// SCORPI_PIXEL_EFFECTS_* flags of a pixel shader. When effects are not
// electable, *reason says why. *effects receives the write calls.
uint32_t AnalyzePixelEffects(hlsl::DxilModule &module, std::vector<llvm::CallInst *> *effects = nullptr,
                             std::string *reason = nullptr);
// Predicates UAV writes and atomics on the lowest covered sample, so a
// pixel-frequency shader that Metal runs per sample has D3D's once-per-pixel
// effects. Fails (with error) when the effects are not electable.
bool PrepareForcedSpanPixelShader(hlsl::DxilModule &module, unsigned samples, uint32_t sampleMask, uint32_t options,
                                  uint32_t *requirements, std::string &error);
bool ElectPixelEffects(hlsl::DxilModule &module, uint32_t outputMask, unsigned triangleSamples, std::string &error,
                       bool &changed, bool conservative = false, uint32_t conservativeMask = UINT32_MAX);
bool LowerPackedBlending(hlsl::DxilModule &module, uint32_t registerSpace,
    const ScorpiPackedBlendTarget *targets, size_t count, std::string &error);
bool LowerLogicOp(hlsl::DxilModule &module, uint32_t registerSpace,
    uint32_t operation, const uint8_t componentBits[8][4], std::string &error);
bool LowerAlphaToCoverage(hlsl::DxilModule &module, uint32_t sampleCount,
                         std::string &error, bool &changed);
// Mip operand, unused for multisampled textures, of a GetDimensions call whose
// sample count selects a sample pattern instead of being the shader's own.
constexpr uint32_t SamplePatternQuery = UINT32_MAX;
bool PrepareMsaa8TextureLoads(hlsl::DxilModule &module, std::string &error, bool &changed,
    const ScorpiSamplingRequirement *policy = nullptr, size_t policy_count = 0);
// Adds a private cbuffer b0, raw SRV t0 and visibility UAV u1 in registerSpace. The caller must
// provide a per-generated-primitive coverage slice and matching root bindings.
bool PrepareRasterReplayPixelShader(hlsl::DxilModule &module,
                                    uint32_t registerSpace,
                                    uint32_t sampleCount, uint32_t sampleMask,
                                    std::string &error, bool generated = false,
                                    bool attachments = false, bool alphaToCoverage = false,
                                    uint32_t *requirements = nullptr,
                                    bool conservative = false);
} // namespace scorpi
