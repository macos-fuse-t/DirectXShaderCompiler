#include "ScorpiRasterReplay.h"
#include "dxc/DXIL/DxilCBuffer.h"
#include "dxc/DXIL/DxilModule.h"
#include "dxc/DXIL/DxilFunctionProps.h"
#include "dxc/DXIL/DxilOperations.h"
#include "dxc/DXIL/DxilResource.h"
#include "dxc/DXIL/DxilResourceBinding.h"
#include "dxc/DXIL/DxilResourceProperties.h"
#include "dxc/DXIL/DxilShaderModel.h"
#include "dxc/DXIL/DxilSignature.h"
#include "dxc/DXIL/DxilSignatureElement.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Transforms/Utils/PromoteMemToReg.h"
#include <algorithm>
#include <array>
#include <functional>
#include <vector>

namespace scorpi {
static void DemoteDistance(hlsl::DxilSignature &signature,
    hlsl::DXIL::SemanticKind kind, const char *name) {
  using namespace hlsl;
  for (const auto &e : signature.GetElements()) {
    if (e->GetKind() != kind) continue;
    auto mask = e->GetUsageMask();
    e->Initialize(name, e->GetCompType(), *e->GetInterpolationMode(),
        e->GetRows(), e->GetCols(), e->GetStartRow(), e->GetStartCol(),
        e->GetID(), e->GetSemanticIndexVec());
    e->SetKind(DXIL::SemanticKind::Arbitrary);
    e->SetUsageMask(mask);
  }
}
void DemoteCullDistance(hlsl::DxilSignature &signature) {
  DemoteDistance(signature, hlsl::DXIL::SemanticKind::CullDistance, "SCORPI_CULL_DISTANCE");
}
void DemoteClipDistance(hlsl::DxilSignature &signature) {
  DemoteDistance(signature, hlsl::DXIL::SemanticKind::ClipDistance, "SCORPI_CLIP_DISTANCE");
}
void DuplicateClipDistanceOutputs(hlsl::DxilModule &dm) {
  using namespace hlsl;
  using namespace llvm;
  auto &signature = dm.GetOutputSignature();
  std::vector<const DxilSignatureElement *> clips;
  unsigned nextRow = 0;
  for (const auto &e : signature.GetElements()) {
    if (e->IsAllocated()) nextRow = std::max(nextRow, unsigned(e->GetStartRow()) + e->GetRows());
    if (e->GetKind() == DXIL::SemanticKind::ClipDistance) clips.push_back(e.get());
  }
  std::vector<std::pair<unsigned, unsigned>> aliases;
  for (const auto *e : clips) {
    auto alias = signature.CreateElement();
    alias->Initialize("SCORPI_CLIP_DISTANCE", e->GetCompType(), *e->GetInterpolationMode(),
        e->GetRows(), e->GetCols(), nextRow, 0,
        DxilSignatureElement::kUndefinedID, e->GetSemanticIndexVec());
    alias->SetKind(DXIL::SemanticKind::Arbitrary);
    alias->SetUsageMask(e->GetUsageMask());
    alias->SetOutputStream(e->GetOutputStream());
    aliases.emplace_back(e->GetID(), signature.AppendElement(std::move(alias)));
    nextRow += e->GetRows();
  }
  // Metal clip distances feed primitive setup, but fragment shaders consume
  // ordinary varyings. Keep the native clipping output and forward identical
  // values separately; demoting the clipping output would disable clipping.
  std::vector<CallInst *> stores;
  for (auto &function : *dm.GetModule()) for (auto &block : function) for (auto &inst : block)
    if (auto *call = dyn_cast<CallInst>(&inst))
      if (call->getCalledFunction() && call->getCalledFunction()->getName().startswith("dx.op.storeOutput"))
        stores.push_back(call);
  for (auto *store : stores) {
    auto *id = dyn_cast<ConstantInt>(store->getArgOperand(1));
    if (!id) continue;
    for (const auto &alias : aliases) if (id->getZExtValue() == alias.first) {
      auto *copy = cast<CallInst>(store->clone());
      copy->setArgOperand(1, ConstantInt::get(id->getType(), alias.second));
      copy->insertAfter(store);
    }
  }
}
void DemoteCaptureRouting(hlsl::DxilSignature &signature) {
  using namespace hlsl;
  for (const auto &e : signature.GetElements()) {
    const char *name = nullptr;
    switch (e->GetKind()) {
    case DXIL::SemanticKind::RenderTargetArrayIndex: name = "SCORPI_CAPTURE_LAYER"; break;
    case DXIL::SemanticKind::ViewPortArrayIndex: name = "SCORPI_CAPTURE_VIEWPORT"; break;
    case DXIL::SemanticKind::ClipDistance: name = "SCORPI_CAPTURE_CLIP"; break;
    case DXIL::SemanticKind::CullDistance: name = "SCORPI_CAPTURE_CULL"; break;
    default: continue;
    }
    auto mask = e->GetUsageMask();
    e->Initialize(name,
        e->GetCompType(), *e->GetInterpolationMode(), e->GetRows(), e->GetCols(),
        e->GetStartRow(), e->GetStartCol(), e->GetID(), e->GetSemanticIndexVec());
    e->SetKind(DXIL::SemanticKind::Arbitrary);e->SetUsageMask(mask);
  }
}
namespace {
using namespace llvm;
using hlsl::DXIL::OpCode;

bool IsWrite(OpCode op) {
  switch (op) {
  case OpCode::BufferStore:
  case OpCode::RawBufferStore:
  case OpCode::TextureStore:
  case OpCode::TextureStoreSample:
  case OpCode::AtomicBinOp:
  case OpCode::AtomicCompareExchange:
  case OpCode::BufferUpdateCounter:
    return true;
  default:
    return false;
  }
}

// Split only the side effect, not the surrounding shader. Inactive replay
// lanes still execute interpolation, texture sampling and derivatives.
void PredicateWrite(CallInst *call, Value *active) {
  auto *before = call->getParent();
  auto *after = before->splitBasicBlock(call, "replay.continue");
  auto *effect = BasicBlock::Create(call->getContext(), "replay.write",
                                    before->getParent(), after);
  before->getTerminator()->eraseFromParent();
  BranchInst::Create(effect, after, active, before);
  call->removeFromParent();
  effect->getInstList().push_back(call);
  BranchInst::Create(after, effect);
  if (!call->getType()->isVoidTy()) {
    auto *result =
        PHINode::Create(call->getType(), 2, "replay.result", &after->front());
    call->replaceAllUsesWith(result);
    result->addIncoming(call, effect);
    // D3D permits an undefined value for inactive-lane atomics; use zero.
    result->addIncoming(Constant::getNullValue(call->getType()), before);
  }
}
} // namespace

bool PreservePixelDiscardWrites(hlsl::DxilModule &dm) {
  using namespace llvm;
  using namespace hlsl;
  if (!dm.GetShaderModel()->IsPS() || !dm.GetEntryFunction()) return false;
  auto *entry = dm.GetEntryFunction();
  std::vector<std::pair<CallInst *, OpCode>> operations;
  bool discards = false, writes = false;
  for (auto &block : *entry) for (auto &instruction : block) {
    auto *call = dyn_cast<CallInst>(&instruction);
    if (!call || !call->getCalledFunction() || !call->getNumArgOperands() ||
        !call->getCalledFunction()->getName().startswith("dx.op.")) continue;
    auto *opcode = dyn_cast<ConstantInt>(call->getArgOperand(0));
    if (!opcode) continue;
    const auto op = static_cast<OpCode>(opcode->getZExtValue());
    if (op == OpCode::Discard) {
      auto *condition = dyn_cast<ConstantInt>(call->getArgOperand(1));
      if (condition && condition->isZero()) continue;
      discards = true;
    } else if (IsWrite(op)) writes = true;
    else continue;
    operations.emplace_back(call, op);
  }
  if (!discards || !writes) return false;
  IRBuilder<> start(&*entry->getEntryBlock().getFirstInsertionPt());
  auto *alive = start.CreateAlloca(start.getInt1Ty(), nullptr, "scorpi.pixel.alive");
  start.CreateStore(start.getTrue(), alive);
  // D3D11.3 16.13: effects before discard remain visible, effects afterwards
  // must be suppressed. Native sample-frequency discard alone does not guard
  // UAV writes reliably. Keep helper execution and derivatives intact, and
  // predicate only the effects, including atomics and append counters.
  for (const auto &operation : operations) {
    auto *call = operation.first;
    IRBuilder<> at(call);
    if (operation.second == OpCode::Discard)
      at.CreateStore(at.CreateAnd(at.CreateLoad(alive),
          at.CreateNot(call->getArgOperand(1))), alive);
    else PredicateWrite(call, at.CreateLoad(alive));
  }
  DominatorTree dominators;
  dominators.recalculate(*entry);
  PromoteMemToReg({alive}, dominators);
  return true;
}

bool LowerAlphaToCoverage(hlsl::DxilModule &dm, uint32_t samples,
                         std::string &error, bool &changed) {
  using namespace llvm;
  using namespace hlsl;
  changed = false;
  if (!dm.GetShaderModel()->IsPS() || !dm.GetEntryFunction() ||
      (samples != 1 && samples != 2 && samples != 4 && samples != 8)) {
    error = "alpha-to-coverage requires a pixel shader and 1/2/4/8 samples";
    return false;
  }
  unsigned alphaID = UINT32_MAX, alphaRow = 0;
  for (const auto &e : dm.GetOutputSignature().GetElements()) {
    // D3D11.3 16.9.4/17.18: declared output coverage takes precedence.
    if (e->GetKind() == DXIL::SemanticKind::Coverage) return true;
    if (e->GetKind() == DXIL::SemanticKind::Target && e->GetCols() == 4)
      for (unsigned row = 0; row < e->GetSemanticIndexVec().size(); ++row)
        if (e->GetSemanticIndexVec()[row] == 0) {
          alphaID = e->GetID(); alphaRow = row;
        }
  }
  // Alpha is undefined when target zero does not export it. Choose full
  // coverage without introducing any shader work for that undefined case.
  if (alphaID == UINT32_MAX) return true;
  auto *entry = dm.GetEntryFunction();
  auto &context = entry->getContext();
  auto *f32 = Type::getFloatTy(context);
  auto *i32 = Type::getInt32Ty(context);
  IRBuilder<> b(&*entry->getEntryBlock().getFirstInsertionPt());
  auto *alpha = b.CreateAlloca(f32, nullptr, "scorpi.alpha");
  b.CreateStore(ConstantFP::get(f32, 1.0), alpha);
  for (auto &block : *entry) for (auto &inst : block) {
    auto *call = dyn_cast<CallInst>(&inst);
    if (!call || !call->getCalledFunction() ||
        !call->getCalledFunction()->getName().startswith("dx.op.storeOutput") ||
        call->getArgOperand(1) != b.getInt32(alphaID) ||
        call->getArgOperand(3) != b.getInt8(3)) continue;
    IRBuilder<> at(call);
    Value *value = call->getArgOperand(4);
    if (value->getType()->isHalfTy()) value = at.CreateFPExt(value, f32);
    // D3D output registers are typeless: integer exports preserve float bits.
    if (value->getType() == i32) value = at.CreateBitCast(value, f32);
    if (value->getType() != f32) {
      error = "unsupported alpha output type";
      return false;
    }
    value = at.CreateSelect(at.CreateICmpEQ(call->getArgOperand(2), at.getInt32(alphaRow)),
                           value, at.CreateLoad(alpha));
    at.CreateStore(value, alpha);
  }
  auto element = std::make_unique<DxilSignatureElement>(DXIL::SigPointKind::PSOut);
  element->Initialize("SV_Coverage", CompType::getU32(),
                      DXIL::InterpolationMode::Undefined, 1, 1);
  element->AppendSemanticIndex(0); element->SetKind(DXIL::SemanticKind::Coverage);
  const unsigned coverageID = dm.GetOutputSignature().AppendElement(std::move(element));
  for (auto &block : *entry) if (auto *ret = dyn_cast<ReturnInst>(block.getTerminator())) {
    IRBuilder<> at(ret);
    Value *value = at.CreateLoad(alpha);
    // Ordered comparisons explicitly map NaN and negative alpha to zero;
    // clamp positive infinity before conversion. The nested masks increase
    // monotonically, with zero/full coverage at the required endpoints.
    value = at.CreateSelect(at.CreateFCmpOGT(value, ConstantFP::get(f32, 0)),
                            value, ConstantFP::get(f32, 0));
    value = at.CreateSelect(at.CreateFCmpOLT(value, ConstantFP::get(f32, 1)),
                            value, ConstantFP::get(f32, 1));
    auto *count = at.CreateFPToUI(at.CreateFAdd(
        at.CreateFMul(value, ConstantFP::get(f32, samples)),
        ConstantFP::get(f32, .5)), i32);
    auto *mask = at.CreateSub(at.CreateShl(at.getInt32(1), count), at.getInt32(1));
    at.CreateCall(dm.GetOP()->GetOpFunc(OpCode::StoreOutput, i32),
        {at.getInt32(unsigned(OpCode::StoreOutput)), at.getInt32(coverageID),
         at.getInt32(0), at.getInt8(0), mask});
  }
  DominatorTree dominators; dominators.recalculate(*entry);
  PromoteMemToReg({alpha}, dominators);
  dm.CollectShaderFlagsForModule();
  changed = true;
  return !verifyModule(*dm.GetModule());
}

bool PrepareMsaa8TextureLoads(hlsl::DxilModule &dm, std::string &error,
                              bool &changed,
                              const ScorpiSamplingRequirement *policy,
                              size_t policy_count) {
  using namespace llvm;
  using namespace hlsl;
  using Kind = DXIL::ResourceKind;
  auto ms = [](Kind k) {
    return k == Kind::Texture2DMS || k == Kind::Texture2DMSArray;
  };
  changed = false;
  // Unspecified sample counts are specialized from the immutable binding
  // snapshot, not from unrelated eight-sample resources elsewhere in a heap.
  for (auto &r : dm.GetSRVs())
    if (ms(r->GetKind()) && r->GetSampleCount() != 8) {
      uint64_t selected = 0;
      for (size_t i = 0; i < policy_count; ++i) {
        const auto &p = policy[i];
        if (p.resource_class || p.space != r->GetSpaceID() ||
            !(p.requirements & SCORPI_SAMPLING_MSAA8))
          continue;
        const uint64_t lo =
            std::max<uint64_t>(p.base_register, r->GetLowerBound());
        const uint64_t hi = std::min<uint64_t>(
            uint64_t(p.base_register) + p.count,
            uint64_t(r->GetLowerBound()) + r->GetRangeSize());
        if (hi > lo)
          selected += hi - lo;
      }
      if (!selected)
        continue;
      if (r->GetSampleCount() != 0 || selected != r->GetRangeSize()) {
        error = "8x texture binding has a conflicting sample count or mixed "
                "descriptor-array layout";
        return false;
      }
      r->SetSampleCount(8);
    }
  for (const auto &r : dm.GetSRVs())
    changed |= ms(r->GetKind()) && r->GetSampleCount() == 8;
  if (!changed)
    return true;
  struct Info {
    Kind kind;
    unsigned samples;
    Info(Kind resource_kind = Kind::Invalid, unsigned sample_count = 0)
        : kind(resource_kind), samples(sample_count) {}
  };
  std::function<Info(Value *, unsigned)> info = [&](Value *v,
                                                    unsigned depth) -> Info {
    if (depth > 16)
      return {};
    if (auto *c = dyn_cast<CallInst>(v)) {
      if (!c->getCalledFunction() ||
          !c->getCalledFunction()->getName().startswith("dx.op."))
        return {};
      auto *constant = dyn_cast<ConstantInt>(c->getArgOperand(0));
      if (!constant)
        return {};
      auto op = OpCode(constant->getZExtValue());
      if (op == OpCode::AnnotateHandle) {
        auto p = resource_helper::loadPropsFromConstant(
            *cast<Constant>(c->getArgOperand(2)));
        if (ms(p.getResourceKind()) && !p.Typed.SampleCount) {
          auto binding = info(c->getArgOperand(1), depth + 1);
          if (binding.samples == 8)
            return binding;
        }
        return {p.getResourceKind(), p.Typed.SampleCount};
      }
      if (op == OpCode::CreateHandleFromBinding) {
        auto binding = resource_helper::loadBindingFromConstant(
            *cast<Constant>(c->getArgOperand(1)));
        if (binding.resourceClass == unsigned(DXIL::ResourceClass::SRV))
          for (const auto &r : dm.GetSRVs())
            if (r->GetSpaceID() == binding.spaceID &&
                r->GetLowerBound() == binding.rangeLowerBound)
              return {r->GetKind(), r->GetSampleCount()};
      }
      if (op == OpCode::CreateHandle &&
          cast<ConstantInt>(c->getArgOperand(1))->getZExtValue() ==
              unsigned(DXIL::ResourceClass::SRV)) {
        auto id = cast<ConstantInt>(c->getArgOperand(2))->getZExtValue();
        if (id < dm.GetSRVs().size())
          return {dm.GetSRV(id).GetKind(), dm.GetSRV(id).GetSampleCount()};
      }
    }
    if (auto *s = dyn_cast<SelectInst>(v)) {
      auto a = info(s->getTrueValue(), depth + 1),
           b = info(s->getFalseValue(), depth + 1);
      if (a.kind == b.kind && a.samples == b.samples)
        return a;
      if (a.samples == 8 || b.samples == 8 || a.samples == UINT32_MAX ||
          b.samples == UINT32_MAX)
        return {Kind::Invalid, UINT32_MAX};
    }
    if (auto *p = dyn_cast<PHINode>(v)) {
      Info result;
      bool first = true;
      for (auto &incoming : p->incoming_values()) {
        auto next = info(incoming, depth + 1);
        if (!first &&
            (result.kind != next.kind || result.samples != next.samples))
          return {Kind::Invalid, UINT32_MAX};
        result = next;
        first = false;
      }
      return result;
    }
    return {};
  };
  std::vector<CallInst *> calls, annotations;
  for (auto &f : *dm.GetModule())
    for (auto &block : f)
      for (auto &inst : block)
        if (auto *c = dyn_cast<CallInst>(&inst))
          if (c->getCalledFunction() &&
              c->getCalledFunction()->getName().startswith("dx.op."))
            calls.push_back(c);
  for (auto *call : calls) {
    auto *opcode = dyn_cast<ConstantInt>(call->getArgOperand(0));
    if (!opcode)
      continue;
    auto op = OpCode(opcode->getZExtValue());
    if (op == OpCode::AnnotateHandle) {
      annotations.push_back(call);
      continue;
    }
    if (call->getNumArgOperands() < 2)
      continue;
    auto resource = info(call->getArgOperand(1), 0);
    if (resource.samples == UINT32_MAX) {
      error = "mixed native/split multisample handle selection";
      return false;
    }
    if (!ms(resource.kind) || resource.samples != 8)
      continue;
    IRBuilder<> b(call);
    if (op == OpCode::TextureLoad) {
      auto sample = call->getArgOperand(2);
      Value *layer = resource.kind == Kind::Texture2DMSArray
                         ? call->getArgOperand(5)
                         : b.getInt32(0);
      call->setArgOperand(5, b.CreateAdd(b.CreateMul(layer, b.getInt32(2)),
                                         b.CreateLShr(sample, b.getInt32(2))));
      call->setArgOperand(2, b.CreateAnd(sample, b.getInt32(3)));
      auto *valid = b.CreateAnd(b.CreateICmpULT(sample, b.getInt32(8)),
                                b.CreateICmpULT(layer, b.getInt32(1024)));
      call->setArgOperand(
          3, b.CreateSelect(valid, call->getArgOperand(3), b.getInt32(-1)));
    } else if (op == OpCode::GetDimensions) {
      auto *native = cast<CallInst>(call->clone());
      native->insertBefore(call);
      auto *dims = b.CreateInsertValue(UndefValue::get(call->getType()),
                                       b.getInt32(8), 3);
      Value *result = dims;
      for (unsigned i = 0; i < 3; ++i) {
        Value *v = b.CreateExtractValue(native, i);
        if (i == 2 && resource.kind == Kind::Texture2DMSArray)
          v = b.CreateLShr(v, b.getInt32(1));
        result = b.CreateInsertValue(result, v, i);
      }
      call->replaceAllUsesWith(result);
      call->eraseFromParent();
    } else if (op == OpCode::Texture2DMSGetSamplePosition) {
      static const int8_t xy[8][2] = {{1, -3}, {-1, 3},  {5, 1}, {-3, -5},
                                      {-5, 5}, {-7, -1}, {3, 7}, {7, -7}};
      Value *result = UndefValue::get(call->getType());
      for (unsigned axis = 0; axis < 2; ++axis) {
        Value *v = ConstantFP::get(b.getFloatTy(), 0);
        for (unsigned s = 0; s < 8; ++s)
          v = b.CreateSelect(
              b.CreateICmpEQ(call->getArgOperand(2), b.getInt32(s)),
              ConstantFP::get(b.getFloatTy(), xy[s][axis] / 16.f), v);
        result = b.CreateInsertValue(result, v, axis);
      }
      call->replaceAllUsesWith(result);
      call->eraseFromParent();
    } else {
      error = "unsupported operation on split 8x texture";
      return false;
    }
  }
  for (auto *call : annotations) {
    auto p = resource_helper::loadPropsFromConstant(
        *cast<Constant>(call->getArgOperand(2)));
    if (ms(p.getResourceKind()) && info(call, 0).samples == 8) {
      p.setResourceKind(Kind::Texture2DMSArray);
      p.Typed.SampleCount = 4;
      call->setArgOperand(2, resource_helper::getAsConstant(
                                 p, dm.GetOP()->GetResourcePropertiesType(),
                                 *dm.GetShaderModel()));
    }
  }
  for (auto &r : dm.GetSRVs())
    if (ms(r->GetKind()) && r->GetSampleCount() == 8) {
      r->SetKind(Kind::Texture2DMSArray);
      r->SetSampleCount(4);
    }
  return true;
}

bool PrepareRasterReplayPixelShader(hlsl::DxilModule &dm,
                                    uint32_t registerSpace,
                                    uint32_t sampleCount, uint32_t sampleMask,
                                    std::string &error, bool generated, bool attachments, bool alphaToCoverage,
                                    uint32_t *requirements, bool colorReplay, bool depthReplay, bool conservative) {
  using namespace llvm;
  using namespace hlsl;
  auto fail = [&](const char *why) {
    error = why;
    return false;
  };
  if (!dm.GetShaderModel()->IsPS() || !dm.GetEntryFunction())
    return fail("raster replay requires a pixel shader");
  if (sampleCount != 1 && sampleCount != 4 && sampleCount != 8 && sampleCount != 16 && !(depthReplay && sampleCount == 2))
    return fail("raster replay requires 1, 4, 8 or 16 logical samples");
  sampleMask &= (1u << sampleCount) - 1u;
  unsigned alphaID = UINT32_MAX, alphaRow = 0;
  for (const auto &e : dm.GetOutputSignature().GetElements()) {
    if (e->GetKind() == DXIL::SemanticKind::Coverage) alphaToCoverage = false;
    if (e->GetKind() == DXIL::SemanticKind::Target && e->GetCols() == 4)
      for (unsigned row = 0; row < e->GetSemanticIndexVec().size(); ++row)
        if (e->GetSemanticIndexVec()[row] == 0) { alphaID = e->GetID(); alphaRow = row; }
  }
  alphaToCoverage &= (attachments || colorReplay) && alphaID != UINT32_MAX;
  if (attachments && alphaToCoverage && dm.m_ShaderFlags.GetForceEarlyDepthStencil())
    return fail("8x early-depth/stencil with alpha-to-coverage requires pre-test masking");
  if (attachments && dm.m_ShaderFlags.GetForceEarlyDepthStencil() && sampleMask != 255)
    return fail("8x early-depth/stencil with partial OM sample mask requires pre-test masking");
  for (const auto &r : dm.GetCBuffers())
    if (r->GetSpaceID() == registerSpace && r->GetLowerBound() == 0)
      return fail("raster replay cbuffer binding collides with application");
  for (const auto &r : dm.GetSRVs())
    if (r->GetSpaceID() == registerSpace && r->GetLowerBound() == 0)
      return fail("raster replay coverage binding collides with application");
  for (const auto &r : dm.GetUAVs())
    if (r->GetSpaceID() == registerSpace && r->GetLowerBound() <= 1 &&
        uint64_t(r->GetLowerBound()) + r->GetRangeSize() > 1)
      return fail("raster replay visibility binding collides with application");

  if (generated) for (const auto &r : dm.GetUAVs())
    if (r->GetSpaceID() == registerSpace && r->GetLowerBound() == 0)
      return fail("generated replay storage binding collides with application");

  auto *entry = dm.GetEntryFunction();
  std::vector<CallInst *> originalCalls;
  bool sampleFrequency = false;
  // No UAVs (including reads) or bindless heaps: batching groups may reorder
  // otherwise observable effects. Ordinary attachment blending stays ordered
  // independently within each physical sample group.
  bool nativeCoverage = attachments && requirements && dm.GetUAVs().empty() &&
      !dm.m_ShaderFlags.GetResourceDescriptorHeapIndexing();
  for (const auto &e : dm.GetInputSignature().GetElements()) {
    sampleFrequency |= e->GetInterpolationMode()->IsAnySample();
    nativeCoverage &= (conservative || !e->GetInterpolationMode()->IsAnyCentroid()) &&
        (conservative || e->GetKind() != DXIL::SemanticKind::Coverage);
  }
  for (auto &block : *entry)
    for (auto &inst : block) {
      auto *call = dyn_cast<CallInst>(&inst);
      if (!call)
        continue;
      auto *function = call->getCalledFunction();
      if (!function || (!function->isDeclaration() && function != entry))
        return fail("raster replay requires inlined pixel-shader functions");
      if (!function->getName().startswith("dx.op.")) {
        if (call->mayWriteToMemory())
          return fail(
              "raster replay encountered an unknown memory-writing call");
        continue;
      }
      auto *opcode = dyn_cast<ConstantInt>(call->getArgOperand(0));
      if (!opcode)
        return fail("raster replay encountered a nonconstant DXIL opcode");
      auto op = static_cast<OpCode>(opcode->getZExtValue());
      sampleFrequency |= op == OpCode::SampleIndex;
      nativeCoverage &= (conservative || op != OpCode::Coverage) && op != OpCode::InnerCoverage &&
          (conservative || op != OpCode::EvalCentroid) && !IsWrite(op);
      originalCalls.push_back(call);
    }

  if (colorReplay && sampleFrequency && !depthReplay)
    return fail("forced-sample attachment replay requires a pixel-frequency shader");
  auto &ctx = entry->getContext();
  // Pixel-frequency UAV values cannot be independently recomputed for each
  // physical sample group. Until result broadcast is available, reject those
  // attachment shaders rather than duplicate effects or shade with dummy values.
  if (attachments && !sampleFrequency)
    for (auto *call : originalCalls)
      if (IsWrite(static_cast<OpCode>(cast<ConstantInt>(call->getArgOperand(0))->getZExtValue())))
        return fail("8x attachment replay requires pixel-frequency UAV result broadcast");
  auto *module = dm.GetModule();
  auto *ops = dm.GetOP();
  auto *i32 = Type::getInt32Ty(ctx);
  auto *f32 = Type::getFloatTy(ctx);
  IRBuilder<> b(&*entry->getEntryBlock().getFirstInsertionPt());
  std::vector<AllocaInst *> colorValues;
  unsigned depthID = UINT32_MAX, stencilID = UINT32_MAX;
  auto *depthValue = depthReplay ? b.CreateAlloca(f32, nullptr, "replay.depth") : nullptr;
  if (depthValue) b.CreateStore(ConstantFP::get(f32, 0), depthValue);
  auto *stencilValue = depthReplay ? b.CreateAlloca(i32, nullptr, "replay.stencil") : nullptr;
  if (stencilValue) b.CreateStore(b.getInt32(0), stencilValue);
  if (colorReplay) {
    for (unsigned i = 0; i < 32; ++i)
      colorValues.push_back(b.CreateAlloca(i32, nullptr, "replay.color"));
    for (const auto &e : dm.GetOutputSignature().GetElements()) {
      if (depthReplay && e->IsAnyDepth()) depthID = e->GetID();
      // Without depth replay there is no depth/stencil attachment (forced
      // sample count), so the reference has nothing to affect.
      else if (e->GetKind() == DXIL::SemanticKind::StencilRef) stencilID = depthReplay ? e->GetID() : UINT32_MAX;
      else if (e->GetKind() != DXIL::SemanticKind::Target && e->GetKind() != DXIL::SemanticKind::Coverage)
        return fail("color replay cannot export this system value");
    }
  }
  auto *alpha = alphaToCoverage ? b.CreateAlloca(f32, nullptr, "scorpi.alpha") : nullptr;
  if (alpha) b.CreateStore(ConstantFP::get(f32, 1.0), alpha);
  auto opCall = [&](OpCode op, Type *type, std::vector<Value *> args) {
    args.insert(args.begin(), b.getInt32(static_cast<unsigned>(op)));
    return b.CreateCall(ops->GetOpFunc(op, type), args);
  };
  auto cb = std::make_unique<DxilCBuffer>();
  cb->SetID(static_cast<unsigned>(dm.GetCBuffers().size()));
  cb->SetSpaceID(registerSpace);
  cb->SetLowerBound(0);
  cb->SetRangeSize(1);
  cb->SetSize(48);
  cb->SetGlobalName("ScorpiRasterReplay");
  auto *cbType = StructType::create(
      ctx, {i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32}, "ScorpiRasterReplay");
  cb->SetGlobalSymbol(UndefValue::get(cbType->getPointerTo()));
  unsigned cbID = dm.AddCBuffer(std::move(cb));
  auto srv = std::make_unique<DxilResource>();
  srv->SetID(static_cast<unsigned>(dm.GetSRVs().size()));
  srv->SetRW(false);
  srv->SetKind(DXIL::ResourceKind::RawBuffer);
  srv->SetSpaceID(registerSpace);
  srv->SetLowerBound(0);
  srv->SetRangeSize(1);
  srv->SetGlobalName("ScorpiRasterCoverage");
  auto *srvType = StructType::create(ctx, {i32}, "ScorpiRasterCoverage");
  srv->SetGlobalSymbol(UndefValue::get(srvType->getPointerTo()));
  unsigned srvID = dm.AddSRV(std::move(srv));
  auto visibility = std::make_unique<DxilResource>();
  visibility->SetID(unsigned(dm.GetUAVs().size())); visibility->SetRW(true);
  visibility->SetKind(DXIL::ResourceKind::RawBuffer); visibility->SetSpaceID(registerSpace);
  visibility->SetLowerBound(1); visibility->SetRangeSize(1);
  visibility->SetGlobalName("ScorpiRasterVisibility");
  visibility->SetGlobalSymbol(UndefValue::get(
      StructType::create(ctx, {i32}, "ScorpiRasterVisibility")->getPointerTo()));
  unsigned visibilityID = dm.AddUAV(std::move(visibility));
  unsigned captureID = 0;
  if (generated) {
    auto storage = std::make_unique<DxilResource>();
    storage->SetID(unsigned(dm.GetUAVs().size())); storage->SetRW(true);
    storage->SetKind(DXIL::ResourceKind::RawBuffer); storage->SetSpaceID(registerSpace);
    storage->SetLowerBound(0); storage->SetRangeSize(1); storage->SetGlobalName("ScorpiCapturedGeometry");
    storage->SetGlobalSymbol(UndefValue::get(StructType::create(ctx, {i32}, "ScorpiCapturedGeometry")->getPointerTo()));
    captureID = dm.AddUAV(std::move(storage));
  }
  auto handle = [&](DXIL::ResourceClass cls, unsigned id) {
    DxilResourceBase *resource =
          cls == DXIL::ResourceClass::CBuffer
              ? static_cast<DxilResourceBase *>(&dm.GetCBuffer(id))
              : cls == DXIL::ResourceClass::UAV ? &dm.GetUAV(id) : &dm.GetSRV(id);
    if (dm.GetShaderModel()->GetMinor() >= 6) {
      auto binding = resource_helper::loadBindingFromResourceBase(resource);
      auto *bindingValue = resource_helper::getAsConstant(
          binding, ops->GetResourceBindingType(), *dm.GetShaderModel());
      auto *unannotated = opCall(OpCode::CreateHandleFromBinding, b.getVoidTy(),
                                 {bindingValue, b.getInt32(resource->GetLowerBound()), b.getFalse()});
      auto properties = resource_helper::loadPropsFromResourceBase(resource);
      auto *propertiesValue = resource_helper::getAsConstant(
          properties, ops->GetResourcePropertiesType(), *dm.GetShaderModel());
      return opCall(OpCode::AnnotateHandle, b.getVoidTy(),
                    {unannotated, propertiesValue});
    }
    return opCall(OpCode::CreateHandle, b.getVoidTy(),
                  {b.getInt8(static_cast<unsigned>(cls)), b.getInt32(id),
                   b.getInt32(resource->GetLowerBound()), b.getFalse()});
  };
  auto *cbHandle = handle(DXIL::ResourceClass::CBuffer, cbID);
  auto *coverageHandle = handle(DXIL::ResourceClass::SRV, srvID);
  auto *visibilityHandle = handle(DXIL::ResourceClass::UAV, visibilityID);
  auto *queryParams = opCall(OpCode::CBufferLoadLegacy, i32, {cbHandle, b.getInt32(2)});
  auto *queryEnabled = b.CreateICmpNE(b.CreateExtractValue(queryParams, 2), b.getInt32(0));
  auto *params =
      opCall(OpCode::CBufferLoadLegacy, i32, {cbHandle, b.getInt32(0)});
  auto *width = b.CreateExtractValue(params, 0);
  auto *height = b.CreateExtractValue(params, 1);
  auto *baseElement = b.CreateExtractValue(params, 2);
  auto *sampleBase = b.CreateExtractValue(params, 3);
  auto *origin =
      opCall(OpCode::CBufferLoadLegacy, i32, {cbHandle, b.getInt32(1)});
  auto *primitiveID = b.CreateExtractValue(origin, 2);
  unsigned positionID = UINT32_MAX, rasterPrimitiveID = UINT32_MAX, nextRow = 0;
  for (const auto &e : dm.GetInputSignature().GetElements()) {
    if (e->GetKind() == DXIL::SemanticKind::Position)
      positionID = e->GetID();
    if (e->GetKind() == DXIL::SemanticKind::PrimitiveID)
      rasterPrimitiveID = e->GetID();
    if (e->IsAllocated())
      nextRow = std::max(nextRow, e->GetStartRow() + e->GetRows());
  }
  if (positionID == UINT32_MAX) {
    auto position =
        std::make_unique<DxilSignatureElement>(DXIL::SigPointKind::PSIn);
    position->Initialize("SV_Position", CompType::getF32(),
                         DXIL::InterpolationMode::Linear, 1, 4, nextRow, 0);
    position->AppendSemanticIndex(0);
    position->SetKind(DXIL::SemanticKind::Position);
    positionID = dm.GetInputSignature().AppendElement(std::move(position));
    ++nextRow;
  }
  Value *renderLayer = b.getInt32(0), *viewportIndex = b.getInt32(0);
  if (depthReplay) {
    auto systemIndex = [&](DXIL::SemanticKind kind, const char *name) {
      unsigned id = UINT32_MAX;
      for (const auto &e : dm.GetInputSignature().GetElements())
        if (e->GetKind() == kind) id = e->GetID();
      if (id == UINT32_MAX) {
        auto element = std::make_unique<DxilSignatureElement>(DXIL::SigPointKind::PSIn);
        element->Initialize(name,CompType::getU32(),DXIL::InterpolationMode::Constant,1,1,nextRow++,0);
        element->AppendSemanticIndex(0);element->SetKind(kind);
        id=dm.GetInputSignature().AppendElement(std::move(element));
      }
      return opCall(OpCode::LoadInput,i32,{b.getInt32(id),b.getInt32(0),b.getInt8(0),UndefValue::get(i32)});
    };
    renderLayer=systemIndex(DXIL::SemanticKind::RenderTargetArrayIndex,"SV_RenderTargetArrayIndex");
    viewportIndex=systemIndex(DXIL::SemanticKind::ViewPortArrayIndex,"SV_ViewportArrayIndex");
  }
  if (generated || nativeCoverage) {
    if (rasterPrimitiveID == UINT32_MAX) {
      auto element = std::make_unique<DxilSignatureElement>(DXIL::SigPointKind::PSIn);
      element->Initialize("SV_PrimitiveID", CompType::getU32(), DXIL::InterpolationMode::Constant,
                          1, 1, nextRow, 0);
      element->AppendSemanticIndex(0); element->SetKind(DXIL::SemanticKind::PrimitiveID);
      rasterPrimitiveID = dm.GetInputSignature().AppendElement(std::move(element));
    }
    auto *rasterID = opCall(OpCode::LoadInput, i32,
        {b.getInt32(rasterPrimitiveID), b.getInt32(0), b.getInt8(0), UndefValue::get(i32)});
    if (generated) {
      baseElement = b.CreateAdd(baseElement, b.CreateMul(rasterID, b.CreateMul(width, height)));
      auto *record = b.CreateAdd(b.CreateExtractValue(origin, 3), b.CreateMul(rasterID, b.getInt32(16)));
      auto *loadedID = opCall(OpCode::BufferLoad, i32,
          {handle(DXIL::ResourceClass::UAV, captureID), b.CreateAdd(record, b.getInt32(12)), UndefValue::get(i32)});
      primitiveID = b.CreateExtractValue(loadedID, 0);
    } else primitiveID = b.CreateAdd(primitiveID, rasterID);
  }
  auto coordinate = [&](unsigned component) {
    return b.CreateFPToSI(opCall(OpCode::LoadInput, f32,
                                 {b.getInt32(positionID), b.getInt32(0),
                                  b.getInt8(component), UndefValue::get(i32)}),
                          i32);
  };
  auto *x = b.CreateSub(coordinate(0), b.CreateExtractValue(origin, 0));
  auto *y = b.CreateSub(coordinate(1), b.CreateExtractValue(origin, 1));
  auto *inBounds =
      b.CreateAnd(b.CreateICmpULT(x, width), b.CreateICmpULT(y, height));
  auto *element =
      b.CreateAdd(baseElement, b.CreateAdd(b.CreateMul(y, width), x));
  Value *rasterDepth = nullptr, *rasterDx = nullptr, *rasterDy = nullptr;
  if (depthReplay) {
    rasterDepth = opCall(OpCode::LoadInput, f32,
        {b.getInt32(positionID), b.getInt32(0), b.getInt8(2), UndefValue::get(i32)});
    rasterDx = opCall(OpCode::DerivCoarseX, f32, {rasterDepth});
    rasterDy = opCall(OpCode::DerivCoarseY, f32, {rasterDepth});
  }
  // Helper lanes outside the viewport read a safe element and remain inactive.
  auto *address = b.CreateMul(b.CreateSelect(inBounds, element, baseElement),
                              b.getInt32(4));
  Value *coverage = b.getInt32(255);
  if (!nativeCoverage) {
    auto *loaded = opCall(OpCode::BufferLoad, i32,
                          {coverageHandle, address, UndefValue::get(i32)});
    coverage = b.CreateSelect(inBounds, b.CreateExtractValue(loaded, 0), b.getInt32(0));
  }
  auto *maskedCoverage = b.CreateAnd(coverage, b.getInt32(sampleMask));
  const bool earlyDepth = dm.m_ShaderFlags.GetForceEarlyDepthStencil();
  Value *executionCoverage = maskedCoverage;
  if (depthReplay && earlyDepth) {
    auto *passed = opCall(OpCode::BufferLoad, i32,
        {coverageHandle, b.CreateAdd(address,
            b.getInt32(SCORPI_RASTER_REPLAY_EARLY_COVERAGE_OFFSET)),
         UndefValue::get(i32)});
    executionCoverage = b.CreateAnd(maskedCoverage, b.CreateExtractValue(passed, 0));
  }
  // Attachment queries use native visibility slots. Pure pixel-frequency
  // shaders must stay pixel-frequency (in particular SV_Position stays at
  // the pixel center); only sample-frequency shaders require SampleIndex.
  Value *nativeSample = b.getInt32(0);
  if (!attachments || sampleFrequency) nativeSample = opCall(OpCode::SampleIndex, i32, {});
  auto *sample = b.CreateAdd(nativeSample, sampleBase);
  auto *bit = b.CreateShl(b.getInt32(1), sample);
  auto *active =
      b.CreateICmpNE(b.CreateAnd(executionCoverage, bit), b.getInt32(0));
  if (!sampleFrequency) {
    auto *firstBit = b.CreateAnd(executionCoverage, b.CreateNeg(executionCoverage));
    active = b.CreateAnd(active, b.CreateICmpEQ(bit, firstBit));
  }
  auto *alive = b.CreateAlloca(b.getInt1Ty(), nullptr, "replay.alive");
  b.CreateStore(active, alive);
  auto *outputCoverage = b.CreateAlloca(i32, nullptr, "replay.outputCoverage");
  auto *queryStart = b.CreateStore(b.getInt32(UINT32_MAX), outputCoverage);
  auto recordVisibility = [&](IRBuilder<> &at, Value *survives, Value *outputMask) {
    Value *bits = sampleFrequency ? bit : maskedCoverage;
    bits = at.CreateAnd(bits, outputMask);
    auto *enabled = at.CreateAnd(queryEnabled, survives);
    auto *write = at.CreateCall(ops->GetOpFunc(OpCode::AtomicBinOp, i32),
        {at.getInt32(unsigned(OpCode::AtomicBinOp)), visibilityHandle,
         at.getInt32(unsigned(DXIL::AtomicBinOpCode::Or)), address,
         UndefValue::get(i32), UndefValue::get(i32), bits});
    PredicateWrite(write, enabled);
  };
  // DXIL EvalSnapped offsets use sixteenths of a pixel about its center.
  static const int8_t positions[3][16][2] = {
      {{-2, -6}, {6, -2}, {-6, 2}, {2, 6}},
      {{1, -3}, {-1, 3}, {5, 1}, {-3, -5}, {-5, 5}, {-7, -1}, {3, 7}, {7, -7}},
      {{1, 1},
       {-1, -3},
       {-3, 2},
       {4, -1},
       {-5, -2},
       {2, 5},
       {5, 3},
       {3, -5},
       {-2, 6},
       {0, -7},
       {-4, -6},
       {-6, 4},
       {-8, 0},
       {7, -4},
       {6, 7},
       {-7, -8}}};
  const auto &pattern = positions[sampleCount == 4   ? 0
                                  : sampleCount == 8 ? 1
                                                     : 2];
  auto offsetAtSample = [&](IRBuilder<> &at, Value *index, unsigned axis) {
    Value *offset = at.getInt32(0);
    for (unsigned i = 0; i < sampleCount; ++i)
      offset = at.CreateSelect(
          at.CreateICmpEQ(index, at.getInt32(i)),
          at.getInt32(static_cast<uint32_t>(sampleCount == 1 ? 0 : sampleCount == 2 ? (i ? -4 : 4) : pattern[i][axis])), offset);
    return offset;
  };
  Value *centroidSample = b.getInt32(0);
  auto *centroidMask =
      b.CreateSelect(b.CreateICmpNE(maskedCoverage, b.getInt32(0)),
                     maskedCoverage, b.getInt32(sampleMask));
  for (unsigned i = sampleCount; i > 0; --i)
    centroidSample = b.CreateSelect(
        b.CreateICmpNE(b.CreateAnd(centroidMask, b.getInt32(1u << (i - 1))),
                       b.getInt32(0)),
        b.getInt32(i - 1), centroidSample);
  auto *fullCoverage =
      b.CreateICmpEQ(maskedCoverage, b.getInt32((1u << sampleCount) - 1));
  auto *helperAtCenter =
      b.CreateAnd(b.CreateICmpEQ(maskedCoverage, b.getInt32(0)),
                  b.getInt1(sampleMask == ((1u << sampleCount) - 1)));
  auto *centroidAtCenter = b.CreateOr(b.getInt1(conservative),b.CreateOr(fullCoverage, helperAtCenter));
  Value *centroidOffset[2];
  for (unsigned axis = 0; axis < 2; ++axis)
    centroidOffset[axis] =
        b.CreateSelect(centroidAtCenter, b.getInt32(0),
                       offsetAtSample(b, centroidSample, axis));
  for (auto *call : originalCalls) {
    auto op = static_cast<OpCode>(
        cast<ConstantInt>(call->getArgOperand(0))->getZExtValue());
    bool centroidLoad = false, primitiveLoad = false, centerLoad = false, positionLoad = false;
    if (op == OpCode::LoadInput) {
      auto *id = dyn_cast<ConstantInt>(call->getArgOperand(1));
      if (id)
        for (const auto &e : dm.GetInputSignature().GetElements())
          if (e->GetID() == id->getZExtValue()) {
            centroidLoad = e->GetInterpolationMode()->IsAnyCentroid();
            centerLoad = colorReplay && !centroidLoad && !e->GetInterpolationMode()->IsAnySample() && e->GetKind() == DXIL::SemanticKind::Arbitrary &&
                e->GetInterpolationMode()->GetKind() != DXIL::InterpolationMode::Constant;
            positionLoad = colorReplay && !sampleFrequency && e->GetKind() == DXIL::SemanticKind::Position;
            primitiveLoad = e->GetKind() == DXIL::SemanticKind::PrimitiveID;
          }
    }
    if ((attachments || colorReplay) && op == OpCode::RenderTargetGetSampleCount) {
      call->replaceAllUsesWith(b.getInt32(colorReplay && !depthReplay ? 1 : sampleCount));
      call->eraseFromParent();
    } else if ((attachments || colorReplay) && op == OpCode::RenderTargetGetSamplePosition) {
      IRBuilder<> at(call);
      Value *position = UndefValue::get(call->getType());
      for (unsigned axis=0; axis<2; ++axis)
        position = at.CreateInsertValue(position,
            at.CreateFMul(at.CreateSIToFP(colorReplay && !depthReplay ? at.getInt32(0) : offsetAtSample(at,call->getArgOperand(1),axis),f32),
                ConstantFP::get(f32,1.0/16)),axis);
      call->replaceAllUsesWith(position);
      call->eraseFromParent();
    } else if (op == OpCode::EvalSampleIndex || op == OpCode::EvalCentroid ||
        centroidLoad || centerLoad) {
      IRBuilder<> at(call);
      auto *ox = op == OpCode::EvalSampleIndex
                     ? offsetAtSample(at, call->getArgOperand(4), 0)
                     : centerLoad ? b.getInt32(0) : centroidOffset[0];
      auto *oy = op == OpCode::EvalSampleIndex
                     ? offsetAtSample(at, call->getArgOperand(4), 1)
                     : centerLoad ? b.getInt32(0) : centroidOffset[1];
      auto *value = at.CreateCall(
          ops->GetOpFunc(OpCode::EvalSnapped, call->getType()),
          {at.getInt32(static_cast<unsigned>(OpCode::EvalSnapped)),
           call->getArgOperand(1), call->getArgOperand(2),
           call->getArgOperand(3), ox, oy});
      call->replaceAllUsesWith(value);
      call->eraseFromParent();
    } else if (positionLoad) {
      auto *component = dyn_cast<ConstantInt>(call->getArgOperand(3));
      if (!component) return fail("dynamic position component in forced-sample replay");
      // Metal keeps position Z/W at pixel frequency even when SampleIndex
      // selects the replay lane. Only XY needs an explicit pixel center.
      if (component->getZExtValue() < 2) {
        std::vector<Use *> users;
        for (auto &use : call->uses()) users.push_back(&use);
        IRBuilder<> at(call->getNextNode());
        auto *floor = at.CreateCall(ops->GetOpFunc(OpCode::Round_ni, f32),
            {at.getInt32(unsigned(OpCode::Round_ni)), call});
        auto *value = at.CreateFAdd(floor, ConstantFP::get(f32, 0.5));
        for (auto *use : users) use->set(value);
      }
    } else if (op == OpCode::PrimitiveID || primitiveLoad) {
      call->replaceAllUsesWith(primitiveID);
      call->eraseFromParent();
    } else if (op == OpCode::SampleIndex || op == OpCode::Coverage) {
      call->replaceAllUsesWith(op == OpCode::SampleIndex ? sample
                                                         : maskedCoverage);
      call->eraseFromParent();
    } else if (op == OpCode::Discard) {
      IRBuilder<> at(call);
      at.CreateStore(at.CreateAnd(at.CreateLoad(alive),
                                  at.CreateNot(call->getArgOperand(1))),
                     alive);
      // Keep the discard itself as an ordering boundary.
    } else if (op == OpCode::StoreOutput) {
      if (alpha && call->getArgOperand(1) == b.getInt32(alphaID) &&
          call->getArgOperand(2) == b.getInt32(alphaRow) && call->getArgOperand(3) == b.getInt8(3)) {
        IRBuilder<> at(call);
        auto *value = call->getArgOperand(4);
        if (value->getType()->isHalfTy()) value = at.CreateFPExt(value, f32);
        if (value->getType() == i32) value = at.CreateBitCast(value, f32);
        if (value->getType() != f32) return fail("8x alpha-to-coverage requires floating-point target alpha");
        at.CreateStore(value, alpha);
      }
      // SV_Coverage affects ordinary visibility even with no attachments.
      if (auto *id = dyn_cast<ConstantInt>(call->getArgOperand(1)))
        for (const auto &e : dm.GetOutputSignature().GetElements())
          if (e->GetID() == id->getZExtValue() && e->GetKind() == DXIL::SemanticKind::Coverage) {
            IRBuilder<> at(call);
            at.CreateStore(call->getArgOperand(4), outputCoverage);
          }
      if (colorReplay) {
        auto *id = dyn_cast<ConstantInt>(call->getArgOperand(1));
        auto *row = dyn_cast<ConstantInt>(call->getArgOperand(2));
        auto *column = dyn_cast<ConstantInt>(call->getArgOperand(3));
        if (!id || !row || !column) return fail("dynamic output in forced-sample replay");
        if (depthReplay && id->getZExtValue() == depthID) {
          IRBuilder<> at(call);
          at.CreateStore(call->getArgOperand(4), depthValue);
        }
        if (id->getZExtValue() == stencilID) {
          IRBuilder<> at(call);
          at.CreateStore(call->getArgOperand(4), stencilValue);
        }
        for (const auto &e : dm.GetOutputSignature().GetElements())
          if (e->GetID() == id->getZExtValue() && e->GetKind() == DXIL::SemanticKind::Target) {
            if (row->getZExtValue() >= e->GetSemanticIndexVec().size() || column->getZExtValue() >= 4)
              return fail("invalid forced-sample output signature");
            unsigned target = e->GetSemanticIndexVec()[row->getZExtValue()];
            if (target >= 8) return fail("forced-sample target index exceeds eight");
            IRBuilder<> at(call);
            Value *value = call->getArgOperand(4);
            if (value->getType()->isHalfTy()) value = at.CreateFPExt(value, f32);
            if (value->getType()->isFloatTy()) value = at.CreateBitCast(value, i32);
            if (value->getType()->isIntegerTy(16)) value = e->GetCompType().IsSIntTy()
                ? at.CreateSExt(value, i32) : at.CreateZExt(value, i32);
            if (value->getType() != i32) return fail("unsupported forced-sample output type");
            at.CreateStore(value, colorValues[target*4+column->getZExtValue()]);
          }
      }
      // This variant is used only with no color or depth/stencil attachments.
      // Outputs are discarded, but computations leading to them (including
      // UAV side effects) remain subject to the normal replay predicates.
      if (!attachments) call->eraseFromParent();
    } else if (IsWrite(op)) {
      IRBuilder<> at(call);
      PredicateWrite(call, at.CreateLoad(alive));
    }
  }
  if (colorReplay) {
    std::vector<ReturnInst *> returns;
    for (auto &block : *entry)
      if (auto *ret = dyn_cast<ReturnInst>(block.getTerminator())) returns.push_back(ret);
    for (auto *ret : returns) {
      IRBuilder<> at(ret);
      Value *finalCoverage = depthReplay ? at.CreateAnd(at.CreateLoad(outputCoverage), executionCoverage) : at.getInt32(1);
      auto *valid = at.CreateAnd(at.CreateLoad(alive),
          at.CreateICmpNE(depthReplay ? finalCoverage : at.CreateAnd(at.CreateLoad(outputCoverage), at.getInt32(1)), at.getInt32(0)));
      // A forced-sample RTV has one output sample. Use a monotonic half-alpha
      // threshold, after PS effects/discard; explicit SV_Coverage disables A2C.
      if (alpha) {
        if (depthReplay) {
          const unsigned order[8] = {0,4,2,6,1,5,3,7};
          Value *mask = at.getInt32(0);
          for (unsigned rank = 0; rank < sampleCount; ++rank) {
            const unsigned sample = sampleCount == 8 ? order[rank] : sampleCount == 4 ? (rank % 2) * 2 + rank / 2 : rank;
            mask = at.CreateOr(mask, at.CreateSelect(
                at.CreateFCmpOGE(at.CreateLoad(alpha), ConstantFP::get(f32, (rank + .5) / sampleCount)),
                at.getInt32(1u << sample), at.getInt32(0)));
          }
          finalCoverage = at.CreateAnd(finalCoverage, mask);
        } else valid = at.CreateAnd(valid,
            at.CreateFCmpOGE(at.CreateLoad(alpha), ConstantFP::get(f32, 0.5)));
      }
      auto *record = depthReplay && sampleFrequency ? at.CreateAdd(at.CreateMul(element, at.getInt32(sampleCount)), sample) : element;
      auto *base = at.CreateMul(record, at.getInt32(depthReplay ? 160 : 132));
      auto store = [&](unsigned offset, Value *v0, Value *v1, Value *v2, Value *v3, unsigned mask) {
        auto *write = at.CreateCall(ops->GetOpFunc(OpCode::BufferStore, i32),
            {at.getInt32(unsigned(OpCode::BufferStore)), visibilityHandle,
             at.CreateAdd(base, at.getInt32(offset)), UndefValue::get(i32),
             v0, v1, v2, v3, at.getInt8(mask)});
        PredicateWrite(write, valid);
        at.SetInsertPoint(ret);
      };
      for (unsigned target = 0; target < 8; ++target)
        store(4+target*16, at.CreateLoad(colorValues[target*4]), at.CreateLoad(colorValues[target*4+1]),
            at.CreateLoad(colorValues[target*4+2]), at.CreateLoad(colorValues[target*4+3]), 15);
      if (depthReplay)
        store(132, at.CreateBitCast(rasterDepth, i32), at.CreateBitCast(rasterDx, i32),
              at.CreateBitCast(rasterDy, i32), at.CreateBitCast(at.CreateLoad(depthValue), i32), 15);
      if (depthReplay)
        store(148, renderLayer, viewportIndex, at.CreateLoad(stencilValue), UndefValue::get(i32), 7);
      store(0, finalCoverage, UndefValue::get(i32), UndefValue::get(i32), UndefValue::get(i32), 1);
    }
  } else if (!attachments && earlyDepth) {
    // Insert before original shader work, so neither discard nor output
    // coverage can reduce a FORCE_EARLY_DEPTH_STENCIL query.
    IRBuilder<> at(queryStart);
    recordVisibility(at, active, at.getInt32(UINT32_MAX));
  } else if (!attachments) {
    std::vector<ReturnInst *> returns;
    for (auto &block : *entry)
      if (auto *ret = dyn_cast<ReturnInst>(block.getTerminator())) returns.push_back(ret);
    for (auto *ret : returns) {
      IRBuilder<> at(ret);
      recordVisibility(at, at.CreateLoad(alive), at.CreateLoad(outputCoverage));
    }
  }
  if (attachments) {
    // Hardware coverage is local to one four-sample group. Keep target/depth
    // outputs, and translate the logical eight-bit mask only at the OM boundary.
    unsigned coverageID = UINT32_MAX;
    for (const auto &e : dm.GetOutputSignature().GetElements())
      if (e->GetKind() == DXIL::SemanticKind::Coverage) coverageID = e->GetID();
    if (coverageID == UINT32_MAX) {
      auto e = std::make_unique<DxilSignatureElement>(DXIL::SigPointKind::PSOut);
      e->Initialize("SV_Coverage", CompType::getU32(), DXIL::InterpolationMode::Undefined, 1, 1);
      e->AppendSemanticIndex(0); e->SetKind(DXIL::SemanticKind::Coverage);
      coverageID = dm.GetOutputSignature().AppendElement(std::move(e));
    }
    std::vector<CallInst *> oldCoverage;
    for (auto &block : *entry) for (auto &inst : block)
      if (auto *call = dyn_cast<CallInst>(&inst))
        if (call->getCalledFunction() && call->getCalledFunction()->getName().startswith("dx.op.storeOutput"))
          if (auto *id = dyn_cast<ConstantInt>(call->getArgOperand(1)))
            if (id->getZExtValue() == coverageID) oldCoverage.push_back(call);
    for (auto *call : oldCoverage) call->eraseFromParent();
    for (auto &block : *entry) if (auto *ret = dyn_cast<ReturnInst>(block.getTerminator())) {
      IRBuilder<> at(ret);
      Value *logicalMask = at.CreateAnd(at.CreateLoad(outputCoverage), maskedCoverage);
      if (alpha) {
        // Nested, spatially distributed masks over all eight logical samples.
        // Ordered comparisons also map NaN to zero coverage. Do not quantize
        // alpha independently in each physical four-sample group.
        const unsigned order[8] = {0, 4, 2, 6, 1, 5, 3, 7};
        Value *alphaMask = at.getInt32(0);
        auto *value = at.CreateLoad(alpha);
        for (unsigned rank = 0; rank < 8; ++rank)
          alphaMask = at.CreateOr(alphaMask, at.CreateSelect(
              at.CreateFCmpOGE(value, ConstantFP::get(f32, (rank + 0.5) / 8.0)),
              at.getInt32(1u << order[rank]), at.getInt32(0)));
        logicalMask = at.CreateAnd(logicalMask, alphaMask);
      }
      auto *mask = at.CreateLShr(logicalMask, sampleBase);
      at.CreateCall(ops->GetOpFunc(OpCode::StoreOutput, i32),
          {at.getInt32(unsigned(OpCode::StoreOutput)),at.getInt32(coverageID),at.getInt32(0),at.getInt8(0),mask});
    }
  } else dm.GetOutputSignature().ClearElements();
  if (depthReplay) {
    dm.m_ShaderFlags.SetForceEarlyDepthStencil(false);
    dm.GetDxilFunctionProps(entry).ShaderProps.PS.EarlyDepthStencil = false;
  }
  DominatorTree dominators;
  dominators.recalculate(*entry);
  PromoteMemToReg({alive, outputCoverage}, dominators);
  if (alpha) PromoteMemToReg({alpha}, dominators);
  if (!colorValues.empty()) PromoteMemToReg(colorValues, dominators);
  if (depthValue) PromoteMemToReg({depthValue}, dominators);
  if (stencilValue) PromoteMemToReg({stencilValue}, dominators);
  dm.CollectShaderFlagsForModule();
  // DXIL rejects declarations left behind after replacing an intrinsic.
  for (auto it = module->begin(); it != module->end();) {
    auto *function = &*it++;
    if (function->isDeclaration() && function->use_empty()) {
      dm.RemoveFunction(function);
      function->eraseFromParent();
    }
  }
  if (verifyModule(*module))
    return fail("raster replay produced invalid LLVM IR");
  if (requirements) *requirements = nativeCoverage ? 0 : SCORPI_MSAA8_REPLAY_COVERAGE;
  return true;
}
namespace {

Value *CreateFramebufferFetchHandle(hlsl::DxilModule &dm, IRBuilder<> &entry,
                                    unsigned target, uint32_t space,
                                    hlsl::CompType compType, Type *scalarType) {
  using namespace hlsl;
  auto srv = std::make_unique<DxilResource>();
  srv->SetID(unsigned(dm.GetSRVs().size()));
  srv->SetRW(false);
  srv->SetKind(DXIL::ResourceKind::Texture2D);
  srv->SetCompType(compType);
  srv->SetSpaceID(space);
  srv->SetLowerBound(target);
  srv->SetRangeSize(1);
  srv->SetGlobalName("ScorpiFramebufferDestination");
  auto *resourceType = StructType::create(entry.getContext(),
      {VectorType::get(scalarType, 4)}, "ScorpiFramebufferDestination");
  srv->SetGlobalSymbol(UndefValue::get(resourceType->getPointerTo()));
  const unsigned id = dm.AddSRV(std::move(srv));
  auto *ops = dm.GetOP();
  if (dm.GetShaderModel()->GetMinor() >= 6) {
    auto &resource = dm.GetSRV(id);
    auto binding = resource_helper::loadBindingFromResourceBase(&resource);
    auto props = resource_helper::loadPropsFromResourceBase(&resource);
    auto *handle = entry.CreateCall(ops->GetOpFunc(OpCode::CreateHandleFromBinding, entry.getVoidTy()),
        {entry.getInt32(unsigned(OpCode::CreateHandleFromBinding)),
         resource_helper::getAsConstant(binding, ops->GetResourceBindingType(), *dm.GetShaderModel()),
         entry.getInt32(target), entry.getFalse()});
    return entry.CreateCall(ops->GetOpFunc(OpCode::AnnotateHandle, entry.getVoidTy()),
        {entry.getInt32(unsigned(OpCode::AnnotateHandle)), handle,
         resource_helper::getAsConstant(props, ops->GetResourcePropertiesType(), *dm.GetShaderModel())});
  }
  return entry.CreateCall(ops->GetOpFunc(OpCode::CreateHandle, entry.getVoidTy()),
      {entry.getInt32(unsigned(OpCode::CreateHandle)),
       entry.getInt8(unsigned(DXIL::ResourceClass::SRV)), entry.getInt32(id),
       entry.getInt32(target), entry.getFalse()});
}

Value *BuildLogicOp(IRBuilder<> &b, unsigned operation, Value *src, Value *dst) {
  switch (operation) {
  case 0: return b.getInt32(0);                     // CLEAR
  case 1: return b.getInt32(UINT32_MAX);            // SET
  case 2: return src;                              // COPY
  case 3: return b.CreateNot(src);                 // COPY_INVERTED
  case 4: return dst;                              // NOOP
  case 5: return b.CreateNot(dst);                 // INVERT
  case 6: return b.CreateAnd(src, dst);            // AND
  case 7: return b.CreateNot(b.CreateAnd(src, dst)); // NAND
  case 8: return b.CreateOr(src, dst);             // OR
  case 9: return b.CreateNot(b.CreateOr(src, dst)); // NOR
  case 10: return b.CreateXor(src, dst);           // XOR
  case 11: return b.CreateNot(b.CreateXor(src, dst)); // EQUIV
  case 12: return b.CreateAnd(src, b.CreateNot(dst)); // AND_REVERSE
  case 13: return b.CreateAnd(b.CreateNot(src), dst); // AND_INVERTED
  case 14: return b.CreateOr(src, b.CreateNot(dst)); // OR_REVERSE
  case 15: return b.CreateOr(b.CreateNot(src), dst); // OR_INVERTED
  }
  llvm_unreachable("validated logic operation");
}

} // namespace

bool LowerLogicOp(hlsl::DxilModule &dm, uint32_t space, uint32_t operation,
                  const uint8_t componentBits[8][4], std::string &error) {
  using namespace hlsl;
  if (!dm.GetShaderModel()->IsPS() || !dm.GetEntryFunction() || operation > 15) {
    error = "logic-op lowering requires a pixel shader and a valid operation";
    return false;
  }
  std::array<bool, 8> targets{};
  for (unsigned slot = 0; slot < targets.size(); ++slot) {
    for (unsigned component = 0; component < 4; ++component) {
      const auto bits = componentBits[slot][component];
      if (bits > 32) {
        error = "invalid UINT render-target precision";
        return false;
      }
      targets[slot] |= bits != 0;
    }
  }

  // DXIL color stores can appear on any return branch. Modify only the
  // exports. Keep shader side effects, sample coverage, and depth unchanged.
  struct Export {
    CallInst *call;
    unsigned slot;
    unsigned component;
    unsigned bits;
  };
  auto &signature = dm.GetOutputSignature().GetElements();
  std::vector<DxilSignatureElement *> affected(signature.size());
  for (auto &element : signature) {
    if (element->GetKind() != DXIL::SemanticKind::Target)
      continue;
    for (unsigned slot : element->GetSemanticIndexVec()) {
      if (slot < targets.size() && targets[slot]) {
        if (element->GetID() >= affected.size()) {
          error = "invalid logic-op output signature";
          return false;
        }
        affected[element->GetID()] = element.get();
        break;
      }
    }
  }
  std::vector<Export> exports;
  auto *entry = dm.GetEntryFunction();
  for (auto &block : *entry) {
    for (auto &instruction : block) {
      auto *call = dyn_cast<CallInst>(&instruction);
      if (!call || !call->getCalledFunction() ||
          !call->getCalledFunction()->getName().startswith("dx.op.storeOutput."))
        continue;
      auto *id = dyn_cast<ConstantInt>(call->getArgOperand(1));
      if (!id || id->getZExtValue() >= affected.size()) {
        error = "invalid logic-op output store";
        return false;
      }
      const auto *element = affected[id->getZExtValue()];
      if (!element)
        continue;
      auto *row = dyn_cast<ConstantInt>(call->getArgOperand(2));
      auto *col = dyn_cast<ConstantInt>(call->getArgOperand(3));
      const auto &indices = element->GetSemanticIndexVec();
      if (!row || !col || row->getZExtValue() >= indices.size() ||
          col->getZExtValue() >= 4) {
        error = "invalid logic-op color export";
        return false;
      }
      const unsigned slot = indices[row->getZExtValue()];
      const unsigned component = col->getZExtValue();
      const unsigned bits = slot < targets.size() ? componentBits[slot][component] : 0;
      exports.push_back({call, slot, component, bits});
    }
  }

  std::array<Value *, 8> destinations{};
  IRBuilder<> prologue(&*entry->getEntryBlock().getFirstInsertionPt());
  auto *i32 = prologue.getInt32Ty();
  auto *ops = dm.GetOP();
  for (const auto &exported : exports) {
    auto *original = exported.call;
    IRBuilder<> b(original);
    Value *src = original->getArgOperand(4);
    auto *type = src->getType();
    if (type->isFloatTy())
      src = b.CreateBitCast(src, i32);
    else if (type->isHalfTy())
      src = b.CreateZExt(b.CreateBitCast(src, b.getInt16Ty()), i32);
    else if (type->isIntegerTy(16))
      src = b.CreateZExt(src, i32);
    else if (type != i32) {
      error = "unsupported logic-op color export type";
      return false;
    }
    Value *value = src;
    if (exported.bits) {
      Value *dst = nullptr;
      if (operation >= 4) {
        auto *&loaded = destinations[exported.slot];
        if (!loaded) {
          auto *handle = CreateFramebufferFetchHandle(dm, prologue, exported.slot,
              space, CompType::getU32(), i32);
          auto *zero = prologue.getInt32(0);
          auto *undef = UndefValue::get(i32);
          loaded = prologue.CreateCall(ops->GetOpFunc(OpCode::TextureLoad, i32),
              {prologue.getInt32(unsigned(OpCode::TextureLoad)), handle,
               zero, zero, zero, undef, zero, zero, undef});
        }
        dst = b.CreateExtractValue(loaded, exported.component);
      }
      // Use the low bits of each D3D register. Truncate after the operation
      // so an inversion cannot overflow and saturate on the Metal export.
      const uint32_t mask = UINT32_MAX >> (32 - exported.bits);
      value = b.CreateAnd(BuildLogicOp(b, operation, src, dst), b.getInt32(mask));
    }
    auto *store = b.CreateCall(ops->GetOpFunc(OpCode::StoreOutput, i32),
        {original->getArgOperand(0), original->getArgOperand(1),
         original->getArgOperand(2), original->getArgOperand(3), value});
    store->setDebugLoc(original->getDebugLoc());
  }
  for (const auto &exported : exports)
    exported.call->eraseFromParent();
  for (auto *element : affected)
    if (element)
      element->SetCompType(CompType::getU32());
  dm.CollectShaderFlagsForModule();
  return true;
}

bool LowerPackedBlending(hlsl::DxilModule &dm, uint32_t space,
    const ScorpiPackedBlendTarget *targets, size_t count, std::string &error) {
  using namespace hlsl;
  using namespace llvm;
  if (!dm.GetShaderModel()->IsPS() || !count || count > 8) {
    error = "packed blending requires a pixel shader and 1..8 targets"; return false;
  }
  auto *entry = dm.GetEntryFunction();
  auto &ctx = entry->getContext();
  auto *f32 = Type::getFloatTy(ctx);
  auto *ops = dm.GetOP();
  IRBuilder<> start(&*entry->getEntryBlock().getFirstInsertionPt());
  std::array<std::array<AllocaInst *, 4>, 8> colors{};
  for (auto &color : colors) for (auto &component : color) {
    component = start.CreateAlloca(f32);
    start.CreateStore(UndefValue::get(f32), component);
  }
  auto opCall = [&](IRBuilder<> &b, DXIL::OpCode op, Type *type, std::vector<Value *> args) {
    args.insert(args.begin(), b.getInt32(unsigned(op)));
    return b.CreateCall(ops->GetOpFunc(op, type), args);
  };
  auto handleCBuffer = [&](unsigned id) -> Value * {
    auto *r = &dm.GetCBuffer(id);
    if (dm.GetShaderModel()->GetMinor() >= 6) {
      auto binding = resource_helper::loadBindingFromResourceBase(r);
      auto *value = resource_helper::getAsConstant(binding,
          ops->GetResourceBindingType(), *dm.GetShaderModel());
      auto *raw = opCall(start, DXIL::OpCode::CreateHandleFromBinding, start.getVoidTy(),
          {value, start.getInt32(r->GetLowerBound()), start.getFalse()});
      auto props = resource_helper::loadPropsFromResourceBase(r);
      return opCall(start, DXIL::OpCode::AnnotateHandle, start.getVoidTy(), {raw,
          resource_helper::getAsConstant(props, ops->GetResourcePropertiesType(), *dm.GetShaderModel())});
    }
    return opCall(start, DXIL::OpCode::CreateHandle, start.getVoidTy(),
        {start.getInt8(unsigned(DXIL::ResourceClass::CBuffer)), start.getInt32(id),
         start.getInt32(r->GetLowerBound()), start.getFalse()});
  };
  bool constant = false, dual = false;
  std::array<Value *, 8> fetch{};
  for (size_t i = 0; i < count; ++i) {
    const auto &t = targets[i];
    if (t.target >= 8 || fetch[t.target]) { error = "invalid packed blend target"; return false; }
    for (uint32_t f : {t.src, t.dst, t.src_alpha, t.dst_alpha}) {
      if (!((f >= 1 && f <= 11) || (f >= 14 && f <= 19))) {
        error = "invalid packed blend factor"; return false;
      }
    }
    if (!t.op || t.op > 5 || !t.op_alpha || t.op_alpha > 5) {
      error = "invalid packed blend operation"; return false;
    }
    const auto inspect = [&](uint32_t f) { constant |= f == 14 || f == 15; dual |= f >= 16; };
    if (t.op < 4) { inspect(t.src); inspect(t.dst); }
    if (t.op_alpha < 4) { inspect(t.src_alpha); inspect(t.dst_alpha); }
    for (auto bits : t.component_bits) if (!bits || bits > 16) {
      error = "invalid packed UNORM precision"; return false;
    }
    fetch[t.target] = CreateFramebufferFetchHandle(dm, start, t.target, space,
                                                   CompType::getF32(), f32);
  }
  Value *blendConstant = nullptr;
  if (constant) {
    auto cb = std::make_unique<DxilCBuffer>();
    cb->SetID(unsigned(dm.GetCBuffers().size())); cb->SetSpaceID(space);
    cb->SetLowerBound(0); cb->SetRangeSize(1); cb->SetSize(16);
    cb->SetGlobalName("ScorpiBlendFactor");
    cb->SetGlobalSymbol(UndefValue::get(StructType::create(ctx,
        {VectorType::get(f32, 4)}, "ScorpiBlendFactor")->getPointerTo()));
    blendConstant = handleCBuffer(dm.AddCBuffer(std::move(cb)));
  }
  // Collect original exports before adding the epilogue. Use allocas across
  // branches and early returns; mem2reg below restores SSA without GPU storage.
  struct Export { unsigned target, row, col; CallInst *call; };
  std::vector<Export> exports;
  std::vector<ReturnInst *> returns;
  for (auto &block : *entry) {
    if (auto *ret = dyn_cast<ReturnInst>(block.getTerminator())) returns.push_back(ret);
    for (auto &inst : block) if (auto *call = dyn_cast<CallInst>(&inst)) {
      if (!call->getCalledFunction() || !call->getCalledFunction()->getName().startswith("dx.op.storeOutput")) continue;
      auto *id = dyn_cast<ConstantInt>(call->getArgOperand(1));
      auto *row = dyn_cast<ConstantInt>(call->getArgOperand(2));
      auto *col = dyn_cast<ConstantInt>(call->getArgOperand(3));
      if (!id || !row || !col) { error = "dynamic packed color export"; return false; }
      for (auto &e : dm.GetOutputSignature().GetElements()) {
        if (e->GetID() != id->getZExtValue() || e->GetKind() != DXIL::SemanticKind::Target) continue;
        const unsigned r = unsigned(row->getZExtValue()), c = unsigned(col->getZExtValue());
        if (r >= e->GetSemanticIndexVec().size() || c >= 4) { error = "invalid packed color signature"; return false; }
        unsigned target = e->GetSemanticIndexVec()[r];
        if (target >= 8 || (!fetch[target] && !(dual && target == 1))) continue;
        auto *value = call->getArgOperand(4); IRBuilder<> at(call);
        if (value->getType()->isHalfTy()) value = at.CreateFPExt(value, f32);
        if (value->getType() != f32) { error = "packed blending requires float exports"; return false; }
        at.CreateStore(value, colors[target][c]);
        if (fetch[target]) e->SetCompType(CompType::getF32());
        exports.push_back({target, r, c, call});
      }
    }
  }
  for (auto *ret : returns) {
    IRBuilder<> b(ret);
    auto saturate = [&](Value *v) { return opCall(b, DXIL::OpCode::Saturate, f32, {v}); };
    auto quantize = [&](Value *v, unsigned bits) {
      auto *scale = ConstantFP::get(f32, (1u << bits) - 1);
      // FLOAT->UNORM uses round-to-nearest (ties may go either way), rather
      // than quantizing the source before the blend operation.
      return b.CreateFDiv(opCall(b, DXIL::OpCode::Round_ne, f32,
          {b.CreateFMul(saturate(v), scale)}), scale);
    };
    std::array<Value *, 4> src1{}, factors{};
    for (unsigned c = 0; c < 4; ++c) {
      if (dual) src1[c] = saturate(b.CreateLoad(colors[1][c]));
    }
    if (constant) {
      auto *loaded = opCall(b, DXIL::OpCode::CBufferLoadLegacy, f32, {blendConstant, b.getInt32(0)});
      for (unsigned c = 0; c < 4; ++c) factors[c] = saturate(b.CreateExtractValue(loaded, c));
    }
    for (size_t i = 0; i < count; ++i) {
      const auto &t = targets[i];
      std::array<Value *, 4> src{}, dst{}, result{};
      auto *loaded = opCall(b, DXIL::OpCode::TextureLoad, f32,
          {fetch[t.target], b.getInt32(0), b.getInt32(0), b.getInt32(0),
           UndefValue::get(b.getInt32Ty()), b.getInt32(0), b.getInt32(0), UndefValue::get(b.getInt32Ty())});
      for (unsigned c = 0; c < 4; ++c) {
        src[c] = saturate(b.CreateLoad(colors[t.target][c]));
        dst[c] = quantize(b.CreateExtractValue(loaded, c), t.component_bits[c]);
      }
      auto factor = [&](uint32_t f, unsigned c) -> Value * {
        Value *one = ConstantFP::get(f32, 1.0), *zero = ConstantFP::get(f32, 0.0);
        auto inverse = [&](Value *v) { return b.CreateFSub(one, v); };
        switch (f) {
        case 1: return zero; case 2: return one;
        case 3: return src[c]; case 4: return inverse(src[c]);
        case 5: return src[3]; case 6: return inverse(src[3]);
        case 7: return dst[3]; case 8: return inverse(dst[3]);
        case 9: return dst[c]; case 10: return inverse(dst[c]);
        case 11: return c == 3 ? one : opCall(b, DXIL::OpCode::FMin, f32, {src[3], inverse(dst[3])});
        case 14: return factors[c]; case 15: return inverse(factors[c]);
        case 16: return src1[c]; case 17: return inverse(src1[c]);
        case 18: return src1[3]; case 19: return inverse(src1[3]);
        }
        llvm_unreachable("validated blend factor");
      };
      for (unsigned c = 0; c < 4; ++c) {
        const auto op = c == 3 ? t.op_alpha : t.op;
        Value *v;
        if (op >= 4) v = opCall(b, op == 4 ? DXIL::OpCode::FMin : DXIL::OpCode::FMax, f32, {src[c], dst[c]});
        else {
          auto *s = b.CreateFMul(src[c], factor(c == 3 ? t.src_alpha : t.src, c));
          auto *d = b.CreateFMul(dst[c], factor(c == 3 ? t.dst_alpha : t.dst, c));
          v = op == 1 ? b.CreateFAdd(s, d) : op == 2 ? b.CreateFSub(s, d) : b.CreateFSub(d, s);
        }
        result[c] = quantize(v, t.component_bits[c]);
      }
      // One export per declared component, rather than one per original store
      // site: the captured SSA value already selects the executed branch.
      std::array<bool, 4> emitted{};
      for (const auto &e : exports) if (e.target == t.target && !emitted[e.col]) {
        emitted[e.col] = true;
        b.CreateCall(ops->GetOpFunc(DXIL::OpCode::StoreOutput, f32),
            {b.getInt32(unsigned(DXIL::OpCode::StoreOutput)), e.call->getArgOperand(1),
             b.getInt32(e.row), b.getInt8(e.col), result[e.col]});
      }
    }
  }
  for (const auto &e : exports) e.call->eraseFromParent();
  DominatorTree dominators; dominators.recalculate(*entry);
  std::vector<AllocaInst *> allocas;
  for (auto &color : colors) for (auto *v : color) allocas.push_back(v);
  PromoteMemToReg(allocas, dominators);
  for (auto it = dm.GetModule()->begin(); it != dm.GetModule()->end();) {
    auto &fn = *it++;
    if (fn.isDeclaration() && fn.getName().startswith("dx.op.") && fn.use_empty()) {
      dm.RemoveFunction(&fn); fn.eraseFromParent();
    }
  }
  dm.CollectShaderFlagsForModule();
  return true;
}

} // namespace scorpi
