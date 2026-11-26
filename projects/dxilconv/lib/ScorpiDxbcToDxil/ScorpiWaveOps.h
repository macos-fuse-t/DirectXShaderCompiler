#pragma once
namespace hlsl { class DxilModule; }

// Legalize integer wave operations while retaining all 64 value bits.
bool ScorpiLowerWaveOps(hlsl::DxilModule &module);
