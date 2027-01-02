#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(SCORPI_DXBC_TO_DXIL_STATIC)
#define SCORPI_DXBC_TO_DXIL_EXPORT
#elif defined(_WIN32) && defined(SCORPI_DXBC_TO_DXIL_BUILD_DLL)
#define SCORPI_DXBC_TO_DXIL_EXPORT __declspec(dllexport)
#elif defined(_WIN32)
#define SCORPI_DXBC_TO_DXIL_EXPORT __declspec(dllimport)
#else
#define SCORPI_DXBC_TO_DXIL_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum ScorpiDxbcToDxilStatus {
  SCORPI_DXBC_TO_DXIL_OK = 0,
  SCORPI_DXBC_TO_DXIL_INVALID_ARGUMENT = 1,
  SCORPI_DXBC_TO_DXIL_INVALID_SHADER = 2,
  SCORPI_DXBC_TO_DXIL_INVALID_SIGNATURES = 3,
  SCORPI_DXBC_TO_DXIL_CONVERSION_FAILED = 4,
  SCORPI_DXBC_TO_DXIL_IO_FAILED = 5,
  SCORPI_DXBC_TO_DXIL_INTERNAL_ERROR = 6,
};

enum {
  SCORPI_SHADER_SIGNATURE_METADATA_VERSION = 2,
  // No output is rasterized. Missing arbitrary GS output types represent raw
  // 32-bit stream-output storage, not an interpolated shader interface.
  SCORPI_SHADER_SIGNATURE_STREAM_OUTPUT_ONLY = 1,
  // The runtime supplies the rasterized stream's typed signature; other GS
  // streams carry raw SO values. Bits 2-3 identify the rasterized stream.
  SCORPI_SHADER_SIGNATURE_RASTERIZED_STREAM = 2,
  SCORPI_SHADER_SIGNATURE_RASTERIZED_STREAM_SHIFT = 2,
  SCORPI_SHADER_SIGNATURE_RASTERIZED_STREAM_MASK = 12,
  // Backend metadata v1 only: DX11 DDI stage interfaces link by register and
  // component. This is not a flag in the v2 DXBC conversion signature dump.
  SCORPI_SHADER_BACKEND_REGISTER_LINKAGE = 16,
};

typedef struct ScorpiShaderSignatureMetadata {
  uint32_t version;
  uint32_t flags;
  uint32_t signature_entry_size;
  uint32_t input_count;
  uint32_t output_count;
  uint32_t patch_count;
  uint32_t input_offset;
  uint32_t output_offset;
  uint32_t patch_offset;
  uint32_t reserved;
} ScorpiShaderSignatureMetadata;

typedef struct ScorpiShaderSignatureEntry {
  uint32_t system_value;
  uint32_t register_index;
  uint32_t mask;
  uint32_t stream;
  uint32_t component_type;
  uint32_t min_precision;
} ScorpiShaderSignatureEntry;

SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateDxilBinaryFile(const void *shader_code,
                           size_t shader_code_size,
                           const void *signature_dump,
                           size_t signature_dump_size,
                           const char *output_path,
                           char *error_message,
                           size_t error_message_size);

SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateDxilBinary(const void *shader_code,
                       size_t shader_code_size,
                       const void *signature_dump,
                       size_t signature_dump_size,
                       void **dxil_binary,
                       size_t *dxil_binary_size,
                       char *error_message,
                       size_t error_message_size);

// Optional execution-only input for native compilers. Preserve executable
// DXIL and resource metadata; remove source-debug information. Unchanged
// shaders return a null binary. Release output with ScorpiFreeDxilBinary.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiStripShaderDebugInfo(const void *code, size_t size,
    void **binary, size_t *binary_size, char *error, size_t error_size);

// Internal renderer linkage ABI: four DDI component types (0=unchanged,
// 1=uint32, 2=int32, 3=float32) per register, packed into four nibbles.
// Retypes stream-zero arbitrary outputs with bitcasts, never numeric conversion.
// Selected components of each signature element must agree on a 32-bit type.
// Returns a null binary when the existing output types already match.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiRetypeShaderOutputs(const void *code, size_t size,
    const uint16_t component_types[32], void **binary, size_t *binary_size,
    char *error_message, size_t error_message_size);

// Match native packed UINT vertex fetch to legacy float-bit input registers.
// The mask selects R10G10B10A2_UINT input registers. Retyping preserves their
// bits; already-integer inputs and unselected shaders return a null binary.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiRetypePackedUintVertexInputs(const void *code, size_t size,
    uint32_t register_mask, void **binary, size_t *binary_size,
    char *error_message, size_t error_message_size);

// Native rasterizer linkage by semantic and semantic index, independent of
// each stage's register packing. Names point into the returned allocation.
// Flat float inputs request uint32 bit transport; ordinary inputs retain their
// interpolation type. Release the array with ScorpiFreeDxilBinary.
typedef struct ScorpiShaderLinkageElement {
    const char *semantic_name;
    uint32_t semantic_index, register_index, first_component, component_count;
    uint32_t component_type, output, flat_float;
} ScorpiShaderLinkageElement;
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectShaderLinkage(const void *code, size_t size,
    const void *metadata, size_t metadata_size,
    ScorpiShaderLinkageElement **elements, size_t *count,
    char *error_message, size_t error_message_size);

// Complete register layout for DDI linkage. output bit0 selects outputs;
// bit1 marks a system-value element. The legacy inspector stays arbitrary-only.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectRegisterLinkage(const void *code, size_t size,
    const void *metadata, size_t metadata_size,
    ScorpiShaderLinkageElement **elements, size_t *count,
    char *error, size_t error_size);

// Link register-mapped DDI inputs to the complete upstream output layout.
// The caller must select this only for DDI linkage, not API semantic linkage.
// Geometry shaders retain unused/system fields to match the producer payload.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiLinkRegisterInputs(const void *code, size_t size,
    const ScorpiShaderLinkageElement *upstream, size_t upstream_count,
    void **binary, size_t *binary_size, char *error, size_t error_size);

// Retype only exports bound to signed integer RTVs. Float exports are raw
// register bits, not numeric float-to-int conversions. Null output means the
// shader already has the required types. Other color slots remain unchanged.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateSignedRenderTargetShader(const void *code, size_t size,
    uint32_t signed_targets, void **binary, size_t *binary_size,
    char *error, size_t error_size);

// Lower target-zero alpha to native output coverage, preserving color bits.
// Existing SV_Coverage disables alpha-to-coverage and returns null output.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateAlphaToCoverageShader(const void *code, size_t size,
    uint32_t sample_count, void **binary, size_t *binary_size,
    char *error, size_t error_size);

// Per-fragment blending for packed UNORM targets. The caller disables native
// blending for these slots and maps Texture2D SRVs in register_space to Metal
// framebuffer fetch. Constant blend factors use cbuffer b0 in that space.
struct ScorpiPackedBlendTarget {
  uint32_t target, src, dst, op, src_alpha, dst_alpha, op_alpha;
  uint32_t component_bits[4];
};
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreatePackedBlendShader(const void *code, size_t size,
    uint32_t register_space, const ScorpiPackedBlendTarget *targets,
    size_t target_count, void **binary, size_t *binary_size,
    char *error, size_t error_size);

// Apply an output-merger logic operation in a pixel shader. The caller maps
// the private UINT Texture2D SRVs to framebuffer fetch. Zero component width
// denotes an absent channel or attachment.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateLogicOpShader(const void *code, size_t size,
    uint32_t register_space, uint32_t operation, const uint8_t component_bits[8][4],
    void **binary, size_t *binary_size, char *error, size_t error_size);

// Inspect the original output signature, before backend-generated masks.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectOutputCoverage(const void *code, size_t size,
    const void *metadata, size_t metadata_size, int *writes_coverage);

enum {
  SCORPI_RASTERIZER_SAMPLE_COUNT = 1,
  SCORPI_RASTERIZER_CENTROID = 2,
  SCORPI_RASTERIZER_INPUT_COVERAGE = 4,
  SCORPI_RASTERIZER_ORDERED_VIEWS = 8,
  SCORPI_RASTERIZER_OUTPUT_DEPTH = 16,
  SCORPI_RASTERIZER_OUTPUT_TRIANGLES = 32,
  SCORPI_RASTERIZER_SAMPLE_POSITION = 64,
};
// Inspect once per shader. Ordinary shaders do not require a rasterizer variant.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectRasterizerRequirements(const void *code, size_t size,
    const void *metadata, size_t metadata_size, uint32_t *requirements);

enum {
  // Every sample of the render target lies at the pixel center.
  SCORPI_RASTERIZER_CENTER_SAMPLES = 1,
};
// Fold the logical count and sample positions, normalize forced input coverage
// and expose centroid inputs as native interpolants. Returned requirements
// identify AIR adaptations still needed after native compilation. Null binary
// means DXIL was unchanged.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiSpecializeRasterizerShader(const void *code, size_t size,
    uint32_t sample_count, uint32_t forced_sample_count, uint32_t sample_mask,
    uint32_t flags, void **binary, size_t *binary_size, uint32_t *requirements,
    char *error, size_t error_size);

enum {
  SCORPI_COVERAGE_MASK_PIXEL = 1,
  SCORPI_COVERAGE_REPLAY_SAFE_VERTEX = 2,
  SCORPI_COVERAGE_REPLAY_SAFE_HULL = 4,
  SCORPI_COVERAGE_REPLAY_SAFE_DOMAIN = 8,
};
// Returns zero for unsupported or invalid shaders. Accepts DXBC or DXIL.
SCORPI_DXBC_TO_DXIL_EXPORT uint32_t
ScorpiInspectCoverageShader(const void *code, size_t size,
                           const void *metadata, size_t metadata_size);

// Proves a coverage-only PS is a zero-preserving bit selection/replication.
// Each output bit depends on at most one coverage bit, so OR/XOR reduction
// commutes with this transform. The low four bits must preserve raw coverage
// for the four-sample scratch pass. Returns one on success, zero otherwise.
SCORPI_DXBC_TO_DXIL_EXPORT uint32_t
ScorpiInspectCoverageTransform(const void *code, size_t size,
    const void *metadata, size_t metadata_size, uint32_t samples,
    uint32_t output_masks[16]);

typedef struct ScorpiRasterReplayParameters {
  uint32_t width, height, coverage_base_element, sample_base;
  int32_t origin_x, origin_y;
  uint32_t primitive_id, reserved;
  // Offsets within the original draw when capture/replay splits its work.
  // A split draw's start vertex is the original plus vertex_bias; its start
  // instance is the original plus start_instance_bias (modulo 2^32).
  uint32_t vertex_bias, instance_bias, visibility_enabled, start_instance_bias;
} ScorpiRasterReplayParameters;

SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateRasterReplayVertexShader(const void *code, size_t size,
                                   uint32_t register_space, void **binary,
                                   size_t *binary_size, char *error_message,
                                   size_t error_message_size);

// Preserve the original draw's PrimitiveID when replay draws one primitive
// at a time. Reads primitive_id from private b0 in register_space.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateRasterReplayPixelDrawIds(const void *code, size_t size,
                                   uint32_t register_space, void **binary,
                                   size_t *binary_size, char *error_message,
                                   size_t error_message_size);

// Internal renderer ABI. Produces an attachment-free PS variant with private
// b0=ScorpiRasterReplayParameters, raw coverage SRV t0 and raw visibility UAV u1 in
// register_space. Coverage belongs to one generated primitive, after all sample
// groups have been accumulated. Inactive replay lanes retain derivative work
// but cannot write application UAVs. When visibility_enabled is nonzero, u1
// receives surviving sample masks at the same element indices as t0. The caller
// clears u1 before replay and accumulates its popcounts after all sample groups.
// The caller owns the returned binary.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateRasterReplayPixelShader(const void *code, size_t size,
                                  uint32_t register_space, uint32_t sample_count,
                                  uint32_t sample_mask, void **binary,
                                  size_t *binary_size, char *error_message,
                                  size_t error_message_size);

SCORPI_DXBC_TO_DXIL_EXPORT int ScorpiCreateRasterReplayCaptureVertexShader(
    const void *code, size_t size, uint32_t register_space, void **binary,
    size_t *binary_size, char *error_message, size_t error_message_size);

enum {
  SCORPI_DEPTH_OUTPUT = 1,
  SCORPI_DEPTH_EARLY = 2,
  SCORPI_DEPTH_SAMPLE_FREQUENCY = 4,
  SCORPI_DEPTH_TEXTURE_STORES = 8,
  SCORPI_STENCIL_OUTPUT = 16,
};
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectDepthRequirements(const void *code, size_t size, uint32_t *requirements);

// UAV writes and atomics of a pixel shader. ELECTABLE: no write result and
// no load of a writable resource reaches an output, a discard or non-local
// memory, so the lowest covered sample of a per-sample execution can perform
// every effect for the pixel (ScorpiElectPixelEffects). When writes are not
// electable, reason says why.
enum {
  SCORPI_PIXEL_EFFECTS_WRITES = 1,
  SCORPI_PIXEL_EFFECTS_SAMPLE_FREQUENCY = 2,
  SCORPI_PIXEL_EFFECTS_ELECTABLE = 4,
  // [earlydepthstencil]: Metal's sample mask input stays the pre-test
  // coverage, so the elected sample may be one the early tests rejected.
  // Electable only when no depth or stencil test can reject samples.
  SCORPI_PIXEL_EFFECTS_EARLY_TESTS = 8,
  // Typed texture or typed buffer UAV stores (dropped by Metal under early
  // tests at MSAA; see SCORPI_ELECT_MULTISAMPLED).
  SCORPI_PIXEL_EFFECTS_TYPED_STORES = 16,
};
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectPixelEffects(const void *code, size_t size, uint32_t *flags,
    char *reason, size_t reason_size);

// Predicate the UAV writes and atomics of a pixel-frequency shader on the
// lowest covered sample. output_mask (UINT32_MAX: none) is a partial OM
// sample mask the shader applies itself, with or without effects: it runs per
// sample, effects follow the lowest sample of coverage & output_mask
// (sample-frequency effects follow their own sample's mask bit) and every
// sample outside the mask is discarded after its effects. *binary stays null
// when nothing changes.
// Metal offers no exact single-pass form of two cases; this matches native
// behavior instead of replaying primitive by primitive:
// - effects that are not ELECTABLE are still elected: they run once per pixel,
//   and the other samples see predicated-off write results;
// - under early tests the coverage is pre-test (SCORPI_PIXEL_EFFECTS_EARLY_TESTS):
//   when the early tests reject the elected sample, its pixel's effects are lost.
// SCORPI_ELECT_MULTISAMPLED: the pipeline is multisampled. Metal then drops
// every typed texture/buffer UAV store of an [earlydepthstencil] function, so
// such a shader runs with late tests: its ignored depth/stencil exports are
// removed, and its stores also happen for samples the depth test rejects.
// SCORPI_ELECT_TRIANGLE_SAMPLES_MASK: the standard-pattern sample count (2, 4
// or 8) of a draw rasterizing filled triangles. The election then follows
// the triangle's analytic coverage instead of the fragment's hardware mask,
// which holds only part of a pixel when Metal splits a clipped primitive into
// fragments: effects still run once per pixel. Edge samples follow the
// barycentric planes, not the fill rule. Ignored when the shader already reads
// barycentrics or inner coverage.
// SCORPI_ELECT_PRE_PS_COVERAGE: attachment-free rasterization at a forced
// sample count or under [earlydepthstencil], where D3D counts occlusion over
// the covered samples before the pixel shader (20.4.6). Discards then only
// suppress the effects after them, and early tests (with no depth/stencil
// target they change nothing else) are dropped so that output_mask's
// discards still remove masked samples from Metal's visibility counters.
// SCORPI_ELECT_CONSERVATIVE: with SCORPI_ELECT_TRIANGLE_SAMPLES_MASK, the
// triangles are conservative rows clipped to whole pixels: a touched pixel's
// coverage is every sample, whose lowest lies in exactly one clipped fragment.
// The coverage the shader reads (and elects from) is that set ANDed with the
// OM sample mask in SCORPI_ELECT_COVERAGE_MASK (D3D's input coverage).
enum {
  SCORPI_ELECT_MULTISAMPLED = 1,
  SCORPI_ELECT_PRE_PS_COVERAGE = 2,
  SCORPI_ELECT_CONSERVATIVE = 4,
  SCORPI_ELECT_TRIANGLE_SAMPLES_SHIFT = 8,
  SCORPI_ELECT_TRIANGLE_SAMPLES_MASK = 0xf00,
  SCORPI_ELECT_COVERAGE_SHIFT = 16,
  SCORPI_ELECT_COVERAGE_MASK = 0xffff0000u,
};
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiElectPixelEffects(const void *code, size_t size, uint32_t output_mask,
    uint32_t options, void **binary, size_t *binary_size, char *error, size_t error_size);

// Triangles drawn as conservative row spans at one raster sample, for a
// forced sample count (TIR) with render targets and for 8x/16x with no
// attachments: one invocation per touched pixel, coverage computed from the
// original triangle at the standard pattern (2, 4, 8 or 16 samples) and the
// sample mask. The shader gains inputs the span vertex supplies:
// SCORPI_CR_EDGES (no perspective: the three screen-linear barycentric planes
// and NDC depth at the pixel center), SCORPI_CR_GRADX / SCORPI_CR_GRADY
// (flat: their per-pixel gradients), SCORPI_CR_SNAP 0/1 (flat: the vertices
// on the 1/256-pixel grid, x2 y2, valid, sample) and SCORPI_CR_PIXEL. Edge
// samples follow the top-left rule. Pixels with no covered sample are
// discarded and their UAV writes suppressed; the SV_Coverage input is the
// computed mask. A sample-frequency shader (requirement PER_SAMPLE) is drawn
// once per sample, SCORPI_CR_SNAP1.w selecting it: it runs where that sample
// is covered, with its sample inputs, SV_Position and SV_SampleIndex at that
// sample. Centroid and EvaluateAttributeAtSample use the standard pattern.
// COUNT makes the occlusion variant of a shader that can reduce coverage
// after it runs (requirement POST_PS_COVERAGE: discard or SV_Coverage output
// without forced early tests): drawn once per sample with no effects, it
// survives where the shader would keep that sample.
enum {
  SCORPI_FORCED_SPAN_DEPTH_CLIP = 1,
  // Alpha-to-coverage onto the single output sample: alpha >= 0.5 writes.
  SCORPI_FORCED_SPAN_ALPHA_TO_COVERAGE = 2,
  // The OM sample mask clears sample 0: no invocation at all.
  SCORPI_FORCED_SPAN_DISABLED = 4,
  SCORPI_FORCED_SPAN_COUNT = 8,
};
enum {
  SCORPI_FORCED_SPAN_PER_SAMPLE = 1,
  SCORPI_FORCED_SPAN_POST_PS_COVERAGE = 2,
};
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateForcedSpanPixelShader(const void *code, size_t size, uint32_t samples,
    uint32_t sample_mask, uint32_t options, void **binary, size_t *binary_size,
    uint32_t *requirements, char *error, size_t error_size);

// Private tessellation capture linkage. mode 1 rewrites DS outputs to uint4
// key/payload rows; mode 2 produces the matching ordered capture GS;
// mode 3 replays compacted capture through a VS with the original DS signature;
// mode 4 produces a passthrough GS; mode 5 preserves HS/patch-constant primitive
// IDs when drawing one patch at a time, using private b0 primitive_id as a bias.
// Mode 6 consumes canonical DS output without capture stores, for backends
// that capture point-domain results directly before primitive assembly.
// Mode 7 supplies the per-patch pixel PrimitiveID when there is no application GS.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateTessellationCaptureShader(const void *code, size_t size,
    uint32_t register_space, uint32_t vertices_per_primitive, uint32_t mode,
    uint32_t *vertex_stride, void **binary, size_t *binary_size,
    char *error_message, size_t error_message_size);

// Internal geometry capture ABI. capture=1 generates a GS that records the
// assembled VS output; capture=0 generates a VS that reads those records.
// SCORPI_GEOMETRY_CAPTURE_NO_RASTER keeps only a dummy position export.
// Both use a private raw UAV u0 in register_space. Records are packed in
// output-signature element/row/component order, with vertex_stride bytes.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateGeometryCaptureShader(const void *code, size_t size,
                                 uint32_t register_space, uint32_t vertices_per_primitive,
                                 int capture, uint32_t *vertex_stride, void **binary,
                                 size_t *binary_size, char *error_message,
                                 size_t error_message_size);

// Generated-geometry capture is bounded by the GS declaration. Each instance
// owns a 16-byte header (emitted vertex count at byte zero), followed by
// max_vertices records per active stream. Each stream has its own header and
// contiguous records {primitiveID, stripVertexIndex, payload} within a slot.
// payload uses output-signature element/row/component order. Replay parameters
// primitive_id/reserved select the instance header/first vertex record in bytes.
typedef struct ScorpiGeometryCaptureLayout {
  uint32_t vertex_stride;
  uint32_t max_vertices;
  uint32_t instance_count;
  uint32_t vertices_per_primitive;
  uint32_t stream_mask;
} ScorpiGeometryCaptureLayout;

// Batched modes index records by input primitive, then GS instance. The
// no-raster variant keeps all captured payload but exports only dummy position
// to Metal's disabled raster stage; it does not consume pixel attribute slots.
enum ScorpiGeometryCaptureMode {
  SCORPI_GEOMETRY_REPLAY = 0,
  SCORPI_GEOMETRY_CAPTURE = 1,
  SCORPI_GEOMETRY_CAPTURE_BATCHED = 2,
  SCORPI_GEOMETRY_CAPTURE_BATCHED_NO_RASTER = 3,
  SCORPI_GEOMETRY_CAPTURE_NO_RASTER = 4
};
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateGeometryShaderCapture(const void *code, size_t size,
                                 uint32_t register_space, int capture,
                                 ScorpiGeometryCaptureLayout *layout,
                                 void **binary, size_t *binary_size,
                                 char *error_message, size_t error_message_size);

// Patch capture returns a hull shader for NO_RASTER. The companion domain
// shader completes its Metal pipeline; zero tessellation factors suppress it.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateGeometryPatchDomainShader(const void *hull_code, size_t hull_size,
    void **binary, size_t *binary_size, char *error_message, size_t error_message_size);

// Batched generated replay reads a compact table in private UAV u0. Each
// 16-byte entry is {vertexRecord0, vertexRecord1, vertexRecord2, PrimitiveID}.
// Parameters.reserved selects its first entry in bytes. Coverage uses a distinct
// width*height slice per raster primitive in the batch.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateGeneratedRasterReplayPixelShader(const void *code, size_t size,
    uint32_t register_space, uint32_t samples, uint32_t sample_mask,
    void **binary, size_t *binary_size, char *error, size_t error_size);
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateCompactedGeometryReplayShader(const void *code, size_t size,
    uint32_t register_space, ScorpiGeometryCaptureLayout *layout,
    void **binary, size_t *binary_size, char *error, size_t error_size);
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateCompactedGeometryReplayShaderForStream(const void *code, size_t size,
    uint32_t register_space, uint32_t rasterized_stream,
    ScorpiGeometryCaptureLayout *layout, void **binary, size_t *binary_size,
    char *error, size_t error_size);

// Optional backend adaptation: carry an application GS PrimitiveID as a flat
// user varying when a backend cannot link the native primitive system value.
// Apply consistently to GS output and PS input; no logical shader value changes.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiLowerGeometryPrimitiveId(const void *code, size_t size, void **binary,
    size_t *binary_size, char *error, size_t error_size);

// Rewrite dynamic rows of one-row signature elements, which DXBC-converted
// DXIL uses to index a register range across consecutive elements, as
// switches over the signature registers. Shaders without such rows are left
// unchanged and *binary stays null.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiLowerDynamicRegisterRows(const void *code, size_t size,
    void **binary, size_t *binary_size, char *error, size_t error_size);

// Replace SV_ViewID (dx.op.viewID) with a constant view index. Metal Shader
// Converter has no view-instancing input; a pipeline without view instancing
// defines SV_ViewID as 0. Shaders that do not read it are left unchanged and
// *binary stays null.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiLowerViewId(const void *code, size_t size, uint32_t view_id,
    void **binary, size_t *binary_size, char *error, size_t error_size);

// Apply a D3D12 view-instance location in the last stage before the
// rasterizer (vertex, domain or geometry shader): the location's render
// target array index and viewport array index are added to the shader's
// SV_RenderTargetArrayIndex / SV_ViewportArrayIndex outputs, which are created
// with the location value when the shader does not write them. Both outputs
// exist for every location, zero included, so all views of a pipeline share
// one output interface.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiApplyViewInstanceLocation(const void *code, size_t size,
    uint32_t render_target_array_index, uint32_t viewport_array_index,
    void **binary, size_t *binary_size, char *error, size_t error_size);

// Report whether ScorpiUnrollMeshOutputLoops must rewrite a mesh shader.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectMeshOutputRows(const void *code, size_t size, int *required);

// The DXIL shader kind of a shader or library (hlsl::DXIL::ShaderKind, as
// D3D12_SHVER_GET_TYPE reports it) and, for a shader, the name of its entry
// function, NUL-terminated (empty for a library).
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectEntryPoint(const void *code, size_t size, uint32_t *shader_kind,
    char *name, size_t name_size);
// Fully unroll bounded mesh loops that dynamically index output signature rows,
// and lower SV_CullDistance outputs to SV_CullPrimitive. Unchanged shaders
// return null output.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiUnrollMeshOutputLoops(const void *code, size_t size, void **binary,
    size_t *binary_size, char *error, size_t error_size);

// Metal stores logical 1D mip chains as height-one 2D textures. Promote the
// DXIL resource kind and texture coordinates to match that physical storage.
// An unchanged shader returns a null binary and zero size.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiPromoteTexture1D(const void *code, size_t size, void **binary,
    size_t *binary_size, char *error, size_t error_size);

// Private descriptor metadata ABI v5. Each heap slot contains a native buffer
// descriptor for an immutable view-local payload: a 32-byte record followed by
// sparse feedback (when needed). Copies preserve that descriptor verbatim.
// t0 is per-draw root metadata; resource and sampler payloads use disjoint ranges.
#define SCORPI_DESCRIPTOR_METADATA_ABI 5
#define SCORPI_METADATA_RECORD_BYTES 32
// Buffer lock identity is the byte offset within a 64-KiB backing tile.
// Texture identities use full-resource coordinates; word 7 carries the view
// array/depth origin instead of a buffer byte origin.
// Dropping the tile identity permits collisions and preserves sparse aliases.
#define SCORPI_ATOMIC64_TILE_BYTES 65536u
#define SCORPI_ATOMIC64_STRIPES (SCORPI_ATOMIC64_TILE_BYTES / 8u)
// Two words per stripe: native-reader gate followed by the fallback mutex.
#define SCORPI_ATOMIC64_WORDS_PER_STRIPE 2u
#define SCORPI_ATOMIC64_WAVE_LANES 32u
#define SCORPI_ATOMIC64_LOCK_WORDS ((SCORPI_ATOMIC64_STRIPES + 1u) * SCORPI_ATOMIC64_WORDS_PER_STRIPE)
#define SCORPI_ATOMIC64_EMULATED_BIT 0x80000000u
#define SCORPI_ATOMIC64_READER_MASK 0x7fffffffu
#define SCORPI_ATOMIC64_ORIGIN_WORD 7u
#define SCORPI_METADATA_RESOURCE_REGISTER 1
#define SCORPI_METADATA_RESOURCE_DESCRIPTORS 1048576
#define SCORPI_METADATA_SAMPLER_REGISTER 1048577
#define SCORPI_METADATA_SAMPLER_DESCRIPTORS 4096
#define SCORPI_METADATA_PRIVATE_PARAMETERS 4
typedef struct ScorpiTypedBufferBinding {
  uint32_t resource_class, space, base_register, count;
  uint32_t root_offset, table_offset;
  uint32_t feedback_offset;
} ScorpiTypedBufferBinding;
// Per-root remaining byte length, populated only for pipelines with queries.
#define SCORPI_ROOT_BUFFER_LENGTH_WORD 2u
// Binding indices map to mask bits; at most 64 root parameters are accepted.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectRootBufferDimensionMask(const void *code, size_t size,
    const void *metadata, size_t metadata_size,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count,
    uint64_t *mask);
// Reflection only: declared reachable SRV/sampler register ranges. No rewriting.
// Set bindings=nullptr to query the count; count is input capacity on fill.
typedef struct ScorpiSamplingBinding {
  uint32_t resource_class, space, base_register, count;
} ScorpiSamplingBinding;
// Includes declaration ranges and singleton registers used by constant
// handles. Their requirement unions completely describe policy observations;
// callers must preserve singletons when canonicalizing compilation keys.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectSamplingBindings(const void *code, size_t size,
    const void *metadata, size_t metadata_size,
    ScorpiSamplingBinding *bindings, size_t *count);
// Descriptor residency reflection, not a sampling-policy key. Constant
// handles cover one register; dynamically indexed handles cover their full
// declaration. This only inspects bytecode and does not rewrite the shader.
typedef struct ScorpiDescriptorAccess {
  uint32_t resource_class, space, base_register, count;
  // True only when every reachable use of this SRV handle samples a texture.
  // Unknown uses, texture loads and all UAVs are false.
  uint32_t sample_only;
} ScorpiDescriptorAccess;
// Also reports which sampler semantics the shader can observe.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectSamplingBindingsWithRequirements(const void *code, size_t size,
    const void *metadata, size_t metadata_size, ScorpiSamplingBinding *bindings,
    size_t *count, uint32_t *sampler_requirements);
// Adds the policies that can be specialized for each reflected binding.
// The count and ordering match ScorpiInspectSamplingBindings.
typedef struct ScorpiSamplingBindingPolicy {
  uint32_t resource_class, space, base_register, count, requirements;
} ScorpiSamplingBindingPolicy;
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectSamplingBindingPolicies(const void *code, size_t size,
    const void *metadata, size_t metadata_size, ScorpiSamplingBindingPolicy *bindings,
    size_t *count, uint32_t *sampler_requirements);
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectDescriptorAccess(const void *code, size_t size,
    const void *metadata, size_t metadata_size,
    ScorpiDescriptorAccess *bindings, size_t *count);
// Read-only input signature reflection, including raw DXIL programs without
// an ISG1 container part. No optimization, rewriting or serialization occurs.
typedef struct ScorpiVertexInput {
  uint32_t register_index, semantic_index;
  char name[64];
} ScorpiVertexInput;
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectVertexInputs(const void *code, size_t size,
    ScorpiVertexInput *inputs, size_t *count, char *error, size_t error_size);
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiLowerTypedBufferViews(const void *code, size_t size,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count,
    uint32_t metadata_space, uint32_t self_offset,
    void **binary, size_t *binary_size, char *error, size_t error_size);

// DXBC/SM5 cannot contain i64 atomics and bypasses bitcode parsing entirely.
enum ScorpiAtomic64Requirements {
    SCORPI_ATOMIC64_BUFFER = 1,
    SCORPI_ATOMIC64_NATIVE_TEXTURE_MINMAX = 2,
    SCORPI_ATOMIC64_TYPED_EMULATION = 4,
    SCORPI_ATOMIC64_GROUPSHARED = 8,
};
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectAtomic64Requirements(const void *code, size_t size, uint32_t *requirements);
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiEmulateAtomic64(const void *code, size_t size, uint32_t lock_space,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count,
    void **binary, size_t *binary_size, char *error, size_t error_size);
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiEmulateAtomic64WithOptions(const void *code, size_t size, uint32_t lock_space,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count, int native_minmax,
    void **binary, size_t *binary_size, char *error, size_t error_size);
/* emitted_native reports whether lowering emitted a guarded native min/max. */
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiEmulateAtomic64WithNativeResult(const void *code, size_t size, uint32_t lock_space,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count, int native_minmax,
    int *emitted_native, void **binary, size_t *binary_size, char *error, size_t error_size);

SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiInspectAtomic64(const void *code, size_t size, int *required);

// Only for attachment-backed logical 8x rasterization on 4x hardware.
struct ScorpiSamplingRequirement;
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateMsaa8PixelShader(const void *code, size_t size, uint32_t space,
    uint32_t mask, int generated, void **binary, size_t *binary_size, char *error, size_t error_size);
#define SCORPI_MSAA8_ALPHA_TO_COVERAGE 1u
#define SCORPI_MSAA8_CONSERVATIVE_COVERAGE 2u
// When requested, report whether full logical coverage must be collected.
// A zero result permits native per-group raster coverage and whole-draw batching.
#define SCORPI_MSAA8_REPLAY_COVERAGE 1u
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateMsaa8PixelShaderEx(const void *code, size_t size, uint32_t space,
    uint32_t mask, int generated, uint32_t options, void **binary,
    size_t *binary_size, char *error, size_t error_size);
// Zero requirements permits batching subject to VS/capture/ordering constraints.
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiCreateMsaa8PixelShaderVariant(const void *code, size_t size, uint32_t space,
    uint32_t mask, int generated, uint32_t options, void **binary,
    size_t *binary_size, char *error, size_t error_size, uint32_t *requirements);
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiLowerTextureLayouts(const void *code, size_t size, int split_msaa8,
    const struct ScorpiSamplingRequirement *policy, size_t policy_count,
    void **binary, size_t *binary_size, char *error_message, size_t error_message_size);

// The caller has proved all sampled bindings are ordinary, fully backed views
// with no resource MinLOD. Keep native texture operations unchanged. Shaders
// consuming residency status still use the compatibility path.
#define SCORPI_SHADER_NATIVE_TEXTURES 1u
// No reachable bound sampler uses reduction filtering. Do not emit min/max
// reduction even when another requirement (clamps/residency) needs lowering.
#define SCORPI_SHADER_NO_MINMAX_FILTERING 2u
// Exhaustive semantic exceptions for the immutable descriptor snapshot. An
// absent register is ordinary; unknown handle provenance stays conservative.
#define SCORPI_SHADER_BINDING_POLICY 4u
#define SCORPI_SAMPLING_SPARSE 1u
/* Reflection uses this reserved register space for physical heap indices. */
#define SCORPI_DIRECT_HEAP_REGISTER_SPACE 0xffffffffu
#define SCORPI_SAMPLING_RESOURCE_MIN_LOD 2u
#define SCORPI_SAMPLING_REDUCTION 4u
#define SCORPI_SAMPLING_TYPED_PREFIX 8u
#define SCORPI_SAMPLING_TYPED_RGB32 16u
#define SCORPI_SAMPLING_TYPED_EXTENDED_PREFIX 32u
#define SCORPI_SAMPLING_MSAA8 64u
#define SCORPI_SAMPLING_NULL_BUFFER 128u
// The native converter omits sampler bias for explicit gradients. Scale only
// gradients whose bound sampler has nonzero bias; keep native filtering.
#define SCORPI_SAMPLING_GRADIENT_LOD_BIAS 256u
// Only accesses reaching a custom-border sampler need its filtered fallback.
#define SCORPI_SAMPLING_CUSTOM_BORDER 512u
#define SCORPI_SAMPLING_PIXEL_COORDINATES 1024u
// An offset on an axis with wrap, mirror, or mirror-once needs texel addressing.
#define SCORPI_SAMPLING_OFFSET_ADDRESS_U 2048u
#define SCORPI_SAMPLING_OFFSET_ADDRESS_V 4096u
#define SCORPI_SAMPLING_OFFSET_ADDRESS_W 8192u
#define SCORPI_SAMPLING_OFFSET_ADDRESSING \
  (SCORPI_SAMPLING_OFFSET_ADDRESS_U | SCORPI_SAMPLING_OFFSET_ADDRESS_V | SCORPI_SAMPLING_OFFSET_ADDRESS_W)
// Compare-at-level-zero needs special handling when bias or MinLOD changes LOD 0.
#define SCORPI_SAMPLING_COMPARISON_ZERO_LOD 16384u
#define SCORPI_SAMPLING_COMPARISON_LEVEL_SOFTWARE 32768u
#define SCORPI_SAMPLING_CUBE_POINT_LEVEL 65536u
#define SCORPI_SAMPLING_CUBE_MIP_LINEAR 131072u
#define SCORPI_SAMPLING_RAW_ALIGNED_16 262144u
// Exact SRV binding with a native power-of-two texture view.
#define SCORPI_SAMPLING_NATIVE_POW2_OFFSETS 524288u
// Fixed multisample shader declarations backed by ordinary 2D texture views.
#define SCORPI_SAMPLING_SINGLE_SAMPLE_TEXTURE 1048576u
#define SCORPI_SAMPLING_CUBE_COMPARE_MIP0_POINT 2097152u
#define SCORPI_SAMPLING_CUBE_COMPARE_MIP0_LINEAR 4194304u
#define SCORPI_SAMPLING_CUBE_COMPARE_MIP0_FILTER \
  (SCORPI_SAMPLING_CUBE_COMPARE_MIP0_POINT | SCORPI_SAMPLING_CUBE_COMPARE_MIP0_LINEAR)
#define SCORPI_SAMPLING_CUBE_COMPARE_SINGLE_MIP 8388608u
// RGBA components, as four bits from RED up. A custom-border sampler sets those
// whose border differs from the transparent black of its native sampler; shader
// reflection sets those that any sampling result uses. Disjoint sets make the
// native sampler exact.
#define SCORPI_SAMPLING_BORDER_RED 16777216u
#define SCORPI_SAMPLING_BORDER_COMPONENTS (15u * SCORPI_SAMPLING_BORDER_RED)
// A view that moves texture components, and with them the border's.
#define SCORPI_SAMPLING_COMPONENT_SWIZZLE 268435456u
// Reflection marker for an offset sample without a fixed, recognized SRV.
#define SCORPI_REFLECTION_UNKNOWN_OFFSET_TEXTURE 0x80000000u
#define SCORPI_SAMPLER_SPECIALIZATION_REQUIREMENTS \
  (SCORPI_SAMPLING_OFFSET_ADDRESSING | SCORPI_SAMPLING_COMPARISON_ZERO_LOD | \
   SCORPI_SAMPLING_COMPARISON_LEVEL_SOFTWARE | SCORPI_SAMPLING_CUBE_POINT_LEVEL | \
   SCORPI_SAMPLING_CUBE_MIP_LINEAR | SCORPI_SAMPLING_CUBE_COMPARE_MIP0_FILTER)
// Texture metadata word 5 holds four 3-bit channel selectors and the normalized border range.
#define SCORPI_TEXTURE_BORDER_UNORM (1u << 12)
#define SCORPI_TEXTURE_BORDER_SNORM (1u << 13)
#define SCORPI_SAMPLER_CUSTOM_BORDER_BIT (1u << 28)
#define SCORPI_SAMPLER_NON_NORMALIZED_BIT (1u << 29)
// Private sampler metadata stores RGBA in words 0, 1, 6, 7. Native descriptor
// bytes remain unchanged; these words are unused by ordinary sampler lowering.
// Renderer selection must account for every reachable typed SRV/UAV prefix.
#define SCORPI_SHADER_NATIVE_TYPED_BUFFERS 8u
// Keep native typed addressing, repairing dimensions and logical bounds
// before an alignment prefix or scalar-backed RGB32 scaling is applied.
#define SCORPI_SHADER_TYPED_DIMENSIONS_ONLY 16u
// Some native GPUs preserve FP32 subnormals in comparisons. Canonicalize only
// comparison inputs when the caller has observed that behavior on its device.
#define SCORPI_SHADER_FLUSH_FP32_COMPARISON_INPUTS 32u
// Enforce default/FTZ arithmetic only when native device probes require it.
// Explicit preserve-mode shaders and raw data movement remain unchanged.
#define SCORPI_SHADER_FLUSH_FP32_ARITHMETIC 64u
// Match a rasterizer producer retyped with ScorpiRetypeShaderOutputs.
// Transport only flat FP32 varyings as integer bits; interpolation is unchanged.
#define SCORPI_SHADER_FLAT_FLOAT_INPUT_BITS 128u
#define SCORPI_SHADER_UNORM24_DEPTH 512u
#define SCORPI_SHADER_DEFER_UNORM24_DEPTH 1024u
// Use known sampler requirements, or ordinary sampling when no policy is supplied.
#define SCORPI_SHADER_SPECIALIZE_SAMPLERS 2048u
#define SCORPI_SHADER_LOGICAL_TEXTURE_SAMPLES 4096u
#define SCORPI_SHADER_NATIVE_COMPARISON_LEVEL 8192u
// With SCORPI_SHADER_TYPED_DIMENSIONS_ONLY: the converter's native typed-buffer
// GetDimensions already excludes the 8-bit descriptor prefix, and its RGB32
// loads read the descriptor GPU address with no prefix or texture bounds.
#define SCORPI_SHADER_NATIVE_VIEW_RELATIVE_TYPED_BUFFERS 16384u
// For texture views. Buffer views use this word for sparse data.
#define SCORPI_TEXTURE_SAMPLE_COUNT_WORD 6u
// Set in that word when every sample lies at the pixel center.
#define SCORPI_TEXTURE_CENTER_SAMPLES (1u << 31)
// The renderer has verified native 8-bit spatial border-filter precision on
// this device. Enable the linear SampleLevel border-correction fast path.
#define SCORPI_SHADER_NATIVE_LINEAR_BORDER 256u
typedef struct ScorpiSamplingRequirement {
  uint32_t resource_class, space, base_register, count, requirements;
} ScorpiSamplingRequirement;
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiLowerTypedBufferViewsWithSamplingPolicy(const void *code, size_t size,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count,
    uint32_t metadata_space, uint32_t self_offset, uint32_t options,
    const ScorpiSamplingRequirement *policy, size_t policy_count,
    void **binary, size_t *binary_size, char *error, size_t error_size);
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiLowerTypedBufferViewsWithOptions(const void *code, size_t size,
    const ScorpiTypedBufferBinding *bindings, size_t binding_count,
    uint32_t metadata_space, uint32_t self_offset, uint32_t options,
    void **binary, size_t *binary_size, char *error, size_t error_size);

// One output-signature row and its location in the capture payload. This is
// logical shader metadata, independent of any backend's stream-output encoding.
typedef struct ScorpiGeometryCaptureElement {
  char semantic_name[64];
  uint32_t semantic_index, register_index, start_component, component_count;
  uint32_t byte_offset, stream;
} ScorpiGeometryCaptureElement;
SCORPI_DXBC_TO_DXIL_EXPORT int
ScorpiGetGeometryCaptureElements(const void *code, size_t size,
    ScorpiGeometryCaptureElement *elements, uint32_t capacity, uint32_t *count,
    char *error, size_t error_size);

SCORPI_DXBC_TO_DXIL_EXPORT void
ScorpiFreeDxilBinary(void *dxil_binary);

#ifdef __cplusplus
}
#endif

#undef SCORPI_DXBC_TO_DXIL_EXPORT
