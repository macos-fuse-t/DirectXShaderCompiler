#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include "ScorpiDxbcToDxil.h"
namespace llvm { class Module; }
namespace hlsl { class DxilModule; }
namespace scorpi {
bool PrepareTessellationPixelPatchId(hlsl::DxilModule &dm, uint32_t space, std::string &error);
bool PrepareTessellationPatchBias(hlsl::DxilModule &dm, uint32_t space, std::string &error);
bool PrepareTessellationCaptureDomain(hlsl::DxilModule &source, uint32_t &vertexStride, std::string &error, uint32_t registerSpace);
bool LowerGeometryPrimitiveId(hlsl::DxilModule &source, std::string &error);
bool PrepareRasterReplayDrawIds(hlsl::DxilModule &source,
    uint32_t registerSpace, std::string &error);
// Capture an assembled input primitive after the application's VS. The replay
// VS reads the same packed output signature; no application code is replayed.
std::unique_ptr<llvm::Module> CreateGeometryCaptureModule(
    const hlsl::DxilModule &source, uint32_t registerSpace,
    uint32_t verticesPerPrimitive, int captureMode, uint32_t &vertexStride,
    std::string &error, const ScorpiGeometryCaptureLayout *generated = nullptr, bool compacted = false, bool tessellated = false, bool passthrough = false, bool discardCapture = false, uint32_t rasterizedStream = 0);
bool GetGeometryCaptureLayout(const hlsl::DxilModule &source,
    ScorpiGeometryCaptureLayout &layout, std::string &error);
bool PrepareGeometryShaderCapture(hlsl::DxilModule &source,
    uint32_t registerSpace, const ScorpiGeometryCaptureLayout &layout,
    std::string &error, bool batched = false, bool rasterize = true);
uint32_t GeometryInputPatchSize(const hlsl::DxilModule &source);
bool PrepareGeometryPatchHullShader(hlsl::DxilModule &source,
    const ScorpiGeometryCaptureLayout &layout, std::string &error);
std::unique_ptr<llvm::Module> CreateGeometryPatchDomainModule(
    const hlsl::DxilModule &hull, std::string &error);
}
