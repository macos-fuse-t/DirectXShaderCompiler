#pragma once

#include <cstdint>
#include <string>
#include "ScorpiDxbcToDxil.h"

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
bool LowerPackedBlending(hlsl::DxilModule &module, uint32_t registerSpace,
    const ScorpiPackedBlendTarget *targets, size_t count, std::string &error);
bool LowerLogicOp(hlsl::DxilModule &module, uint32_t registerSpace,
    uint32_t operation, const uint8_t componentBits[8][4], std::string &error);
bool LowerAlphaToCoverage(hlsl::DxilModule &module, uint32_t sampleCount,
                         std::string &error, bool &changed);
bool PrepareMsaa8TextureLoads(hlsl::DxilModule &module, std::string &error, bool &changed,
    const ScorpiSamplingRequirement *policy = nullptr, size_t policy_count = 0);
// Adds a private cbuffer b0, raw SRV t0 and visibility UAV u1 in registerSpace. The caller must
// provide a per-generated-primitive coverage slice and matching root bindings.
bool PrepareRasterReplayPixelShader(hlsl::DxilModule &module,
                                    uint32_t registerSpace,
                                    uint32_t sampleCount, uint32_t sampleMask,
                                    std::string &error, bool generated = false,
                                    bool attachments = false, bool alphaToCoverage = false,
                                    uint32_t *requirements = nullptr, bool colorReplay = false,
                                    bool depthReplay = false, bool conservative = false);
} // namespace scorpi
