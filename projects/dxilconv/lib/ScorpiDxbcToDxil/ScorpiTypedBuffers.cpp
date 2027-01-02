#include "ScorpiTypedBuffers.h"
#include "ScorpiRasterReplay.h"
#include "dxc/DXIL/DxilModule.h"
#include "dxc/DXIL/DxilOperations.h"
#include "dxc/DXIL/DxilResource.h"
#include "dxc/DXIL/DxilSampler.h"
#include "dxc/DXIL/DxilResourceBinding.h"
#include "dxc/DXIL/DxilResourceProperties.h"
#include "dxc/DXIL/DxilShaderModel.h"
#include "dxc/DXIL/DxilSignature.h"
#include "dxc/DXIL/DxilSignatureElement.h"
#include "dxc/DXIL/DxilTypeSystem.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Transforms/Scalar.h"
#include "llvm/Transforms/IPO.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <map>
#include <functional>
#include <set>
#include <stdexcept>
#include <vector>

using namespace llvm;
using namespace hlsl;
using namespace hlsl::DXIL;

namespace {
OpCode Opcode(Value *value) {
  if (!value) return OpCode::NumOpCodes;
  auto *call = dyn_cast<CallInst>(value);
  if (call && call->getCalledFunction() &&
      call->getCalledFunction()->getName().startswith("dx.op.") && call->getNumArgOperands())
    if (auto *op = dyn_cast<ConstantInt>(call->getArgOperand(0)))
      return static_cast<OpCode>(op->getZExtValue());
  return OpCode::NumOpCodes;
}

ResourceKind Kind(Value *handle, DxilModule &dm, std::set<Value *> &seen) {
  if (!seen.insert(handle).second) return ResourceKind::Invalid;
  if (auto *call = dyn_cast<CallInst>(handle)) {
    if (Opcode(call) == OpCode::AnnotateHandle)
      return resource_helper::loadPropsFromConstant(*cast<Constant>(call->getArgOperand(2))).getResourceKind();
    if (Opcode(call) == OpCode::CreateHandle) {
      auto cls = cast<ConstantInt>(call->getArgOperand(1))->getZExtValue();
      auto id = cast<ConstantInt>(call->getArgOperand(2))->getZExtValue();
      if (cls == unsigned(ResourceClass::SRV) && id < dm.GetSRVs().size()) return dm.GetSRV(id).GetKind();
      if (cls == unsigned(ResourceClass::UAV) && id < dm.GetUAVs().size()) return dm.GetUAV(id).GetKind();
    }
  }
  ResourceKind result = ResourceKind::Invalid;
  auto merge = [&](Value *v) {
    auto next = Kind(v, dm, seen);
    if (result != ResourceKind::Invalid && next != ResourceKind::Invalid && result != next)
      throw std::runtime_error("mixed typed-buffer handle kinds");
    if (next != ResourceKind::Invalid) result = next;
  };
  if (auto *phi = dyn_cast<PHINode>(handle)) for (auto &v : phi->incoming_values()) merge(v);
  if (auto *select = dyn_cast<SelectInst>(handle)) { merge(select->getTrueValue()); merge(select->getFalseValue()); }
  return result;
}
bool Gather(OpCode op){return op==OpCode::TextureGather||op==OpCode::TextureGatherCmp;}
bool Comparison(OpCode op){return op==OpCode::SampleCmp||op==OpCode::SampleCmpLevelZero||op==OpCode::TextureGatherCmp;}
bool Implicit(OpCode op){return op==OpCode::Sample||op==OpCode::SampleBias||op==OpCode::SampleCmp;}
bool ClampOperand(OpCode op){return op==OpCode::Sample||op==OpCode::SampleBias||op==OpCode::SampleGrad||op==OpCode::SampleCmp;}

uint32_t SampleOffsetAxes(CallInst *call, ResourceKind kind) {
  if (kind == ResourceKind::TextureCube || kind == ResourceKind::TextureCubeArray) return 0;
  uint32_t axes = 0;
  for (unsigned axis = 0; axis < (kind == ResourceKind::Texture3D ? 3u : 2u); ++axis) {
    auto *offset = call->getArgOperand(7 + axis);
    if (isa<UndefValue>(offset)) continue;
    auto *constant = dyn_cast<ConstantInt>(offset);
    if (!constant || !constant->isZero()) axes |= SCORPI_SAMPLING_OFFSET_ADDRESS_U << axis;
  }
  return axes;
}

static bool IsSamplingOpcode(OpCode op) {
  return op == OpCode::SampleLevel || op == OpCode::SampleGrad || Implicit(op) ||
      Gather(op) || Comparison(op);
}

// Components of the sampled color, and so of its border, that the shader uses.
// A gather selects its component and a comparison replaces the color; treat
// both, and any use of the whole result, as using every component.
static uint32_t SampledBorderComponents(CallInst *call, OpCode op) {
  if (Gather(op) || Comparison(op)) return SCORPI_SAMPLING_BORDER_COMPONENTS;
  uint32_t components = 0;
  for (auto *user : call->users()) {
    auto *extract = dyn_cast<ExtractValueInst>(user);
    if (!extract || extract->getNumIndices() != 1) return SCORPI_SAMPLING_BORDER_COMPONENTS;
    const unsigned component = *extract->idx_begin();
    if (component < 4 && !extract->use_empty()) components |= SCORPI_SAMPLING_BORDER_RED << component;
  }
  return components;
}

static bool HasFixedBinding(DxilModule &dm, Value *value, ResourceClass expected) {
  auto *handle = dyn_cast<CallInst>(value);
  if (Opcode(handle) == OpCode::AnnotateHandle)
    handle = dyn_cast<CallInst>(handle->getArgOperand(1));
  const auto opcode = Opcode(handle);
  if (opcode == OpCode::CreateHandle) {
    const auto *index = dyn_cast<ConstantInt>(handle->getArgOperand(3));
    const auto cls = cast<ConstantInt>(handle->getArgOperand(1))->getZExtValue();
    const auto id = cast<ConstantInt>(handle->getArgOperand(2))->getZExtValue();
    if (!index || cls != unsigned(expected)) return false;
    const auto *r = expected == ResourceClass::Sampler ?
        (id < dm.GetSamplers().size() ? static_cast<const DxilResourceBase *>(&dm.GetSampler(id)) : nullptr) :
        (id < dm.GetSRVs().size() ? &dm.GetSRV(id) : nullptr);
    const auto slot = index->getZExtValue();
    return r && slot >= r->GetLowerBound() && slot - r->GetLowerBound() < r->GetRangeSize();
  }
  if (opcode != OpCode::CreateHandleFromBinding) return false;
  const auto *index = dyn_cast<ConstantInt>(handle->getArgOperand(2));
  const auto binding = resource_helper::loadBindingFromConstant(*cast<Constant>(handle->getArgOperand(1)));
  return index && binding.resourceClass == unsigned(expected) &&
      index->getZExtValue() >= binding.rangeLowerBound && index->getZExtValue() <= binding.rangeUpperBound;
}

static bool HasFixedOffsetTexture(DxilModule &dm, CallInst *call, ResourceKind kind) {
  return call->getType()->getStructElementType(0)->isFloatTy() &&
      (kind == ResourceKind::Texture1D || kind == ResourceKind::Texture2D ||
       kind == ResourceKind::Texture2DArray || kind == ResourceKind::Texture3D) &&
      HasFixedBinding(dm, call->getArgOperand(1), ResourceClass::SRV);
}

// This GPU's native minimum-LOD operand is quantized to sixteenths. Exact
// native clamps stay native; only instructions requesting finer precision
// need a fallback. Dynamic clamps make this decision at the access itself.
bool NeedsClampPrecision(CallInst *call) {
  auto op = Opcode(call);
  if (!ClampOperand(op)) return false;
  unsigned at = op == OpCode::SampleGrad ? 16 : (op == OpCode::SampleBias || op == OpCode::SampleCmp) ? 11 : 10;
  auto *value = call->getArgOperand(at);
  if (isa<UndefValue>(value)) return false;
  if (auto *constant = dyn_cast<ConstantFP>(value)) {
    double scaled = static_cast<double>(constant->getValueAPF().convertToFloat()) * 16;
    return scaled > 0 && std::isfinite(scaled) && scaled != std::floor(scaled);
  }
  return true;
}

// Only derivatives need quad-uniform execution before the mode branch. Keep
// dimensions, cube projection and anisotropic footprint algebra off the native
// path; a regular hardware sample must not pay for its software fallback.
std::vector<Instruction *> FootprintInstructions(Instruction *anchor, Instruction *end) {
  std::vector<Instruction *> result;
  // A sample can be the first instruction of a conditional block; its
  // operands/handles may all dominate it from another block.
  for (auto *i = anchor ? anchor->getNextNode() : &end->getParent()->front();
       i != end; i = i->getNextNode())
    if (Opcode(i) != OpCode::DerivCoarseX && Opcode(i) != OpCode::DerivCoarseY)
      result.push_back(i);
  return result;
}
void SinkFootprint(const std::vector<Instruction *> &instructions, BasicBlock *destination) {
  for (auto *i : instructions) {
    i->removeFromParent();
    destination->getInstList().push_back(i);
  }
}

// Keep a single copy of the expensive addressing/residency/seam machinery per
// mip. Emitting it once per tap balloons ordinary shaders even when runtime
// descriptors select the native path. Scalar PHIs also avoid AIR aggregate-PHI
// serialization limitations. The loop preserves the original accumulation order.
class SampleTapLoop {
  BasicBlock *body, *exit;
  PHINode *values[5];
  unsigned count;
public:
  PHINode *index;
  SampleTapLoop(IRBuilder<> &b, Value *&result, unsigned taps, BasicBlock *after)
      : count(taps) {
    auto *before = b.GetInsertBlock();
    body = BasicBlock::Create(before->getContext(), "scorpi.tap.loop", before->getParent(), after);
    exit = BasicBlock::Create(before->getContext(), "scorpi.tap.end", before->getParent(), after);
    Value *initial[5];
    for (unsigned c = 0; c < 5; ++c)
      initial[c] = isa<UndefValue>(result) ?
          (c == 4 ? static_cast<Value *>(b.getInt32(1)) : Constant::getNullValue(result->getType()->getStructElementType(c))) :
          b.CreateExtractValue(result, c);
    b.CreateBr(body); b.SetInsertPoint(body);
    index = b.CreatePHI(b.getInt32Ty(), 2, "scorpi.tap.index");
    index->addIncoming(b.getInt32(0), before);
    for (unsigned c = 0; c < 5; ++c) {
      values[c] = b.CreatePHI(initial[c]->getType(), 2, "scorpi.tap.value");
      values[c]->addIncoming(initial[c], before);
    }
    for (unsigned c = 0; c < 5; ++c) result = b.CreateInsertValue(result, values[c], c);
  }
  void End(IRBuilder<> &b, Value *result) {
    auto *latch = b.GetInsertBlock();
    auto *next = b.CreateAdd(index, b.getInt32(1));
    index->addIncoming(next, latch);
    for (unsigned c = 0; c < 5; ++c) values[c]->addIncoming(b.CreateExtractValue(result, c), latch);
    auto *branch = b.CreateCondBr(b.CreateICmpULT(next, b.getInt32(count)), body, exit);
    auto &context = branch->getContext();
    auto *disable = MDNode::get(context, MDString::get(context, "llvm.loop.unroll.disable"));
    auto *loop = MDNode::get(context, {nullptr, disable});
    loop->replaceOperandWith(0, loop);
    branch->setMetadata("llvm.loop", loop);
    b.SetInsertPoint(exit);
  }
};

unsigned StructuredStride(Value *handle, DxilModule &dm, std::set<Value *> &seen) {
  if (!seen.insert(handle).second) return 0;
  if (auto *call = dyn_cast<CallInst>(handle)) {
    if (Opcode(call) == OpCode::AnnotateHandle)
      return resource_helper::loadPropsFromConstant(*cast<Constant>(call->getArgOperand(2))).getElementStride();
    if (Opcode(call) == OpCode::CreateHandle) {
      auto cls = cast<ConstantInt>(call->getArgOperand(1))->getZExtValue();
      auto id = cast<ConstantInt>(call->getArgOperand(2))->getZExtValue();
      if (cls == unsigned(ResourceClass::SRV) && id < dm.GetSRVs().size()) return dm.GetSRV(id).GetElementStride();
      if (cls == unsigned(ResourceClass::UAV) && id < dm.GetUAVs().size()) return dm.GetUAV(id).GetElementStride();
    }
  }
  unsigned result = 0;
  auto merge = [&](Value *v) {
    unsigned next = StructuredStride(v, dm, seen);
    if (result && next && result != next) throw std::runtime_error("mixed structured-buffer strides");
    if (next) result = next;
  };
  if (auto *phi = dyn_cast<PHINode>(handle)) for (auto &v : phi->incoming_values()) merge(v);
  if (auto *select = dyn_cast<SelectInst>(handle)) { merge(select->getTrueValue()); merge(select->getFalseValue()); }
  return result;
}

// Resolve the union of semantic requirements reachable by this handle. A
// dynamic array index affects its declared range, never an unrelated range.
// PHI cycles contribute no new binding; unknown producers are conservative.
uint32_t SamplingRequirements(DxilModule &dm, Value *handle,
    const ScorpiSamplingRequirement *policy, size_t count, std::set<Value *> &seen) {
  if (!seen.insert(handle).second) return 0;
  if (auto *phi = dyn_cast<PHINode>(handle)) {
    uint32_t result = 0;
    for (auto &v : phi->incoming_values()) result |= SamplingRequirements(dm, v, policy, count, seen);
    return result;
  }
  if (auto *s = dyn_cast<SelectInst>(handle))
    return SamplingRequirements(dm, s->getTrueValue(), policy, count, seen) |
        SamplingRequirements(dm, s->getFalseValue(), policy, count, seen);
  auto *call = dyn_cast<CallInst>(handle);
  if (!call) return UINT32_MAX;
  if (Opcode(call) == OpCode::AnnotateHandle)
    return SamplingRequirements(dm, call->getArgOperand(1), policy, count, seen);
  uint32_t cls, space;
  uint64_t first, end;
  Value *index;
  if (Opcode(call) == OpCode::CreateHandle) {
    cls = cast<ConstantInt>(call->getArgOperand(1))->getZExtValue();
    auto id = cast<ConstantInt>(call->getArgOperand(2))->getZExtValue();
    if (cls != unsigned(ResourceClass::SRV) && cls != unsigned(ResourceClass::UAV) && cls != unsigned(ResourceClass::Sampler)) return UINT32_MAX;
    const DxilResourceBase &r = cls == unsigned(ResourceClass::Sampler) ?
        static_cast<const DxilResourceBase &>(dm.GetSampler(id)) : cls == unsigned(ResourceClass::SRV) ? dm.GetSRV(id) : dm.GetUAV(id);
    space = r.GetSpaceID(); first = r.GetLowerBound(); end = first + r.GetRangeSize();
    index = call->getArgOperand(3);
  } else if (Opcode(call) == OpCode::CreateHandleFromBinding) {
    auto r = resource_helper::loadBindingFromConstant(*cast<Constant>(call->getArgOperand(1)));
    cls = r.resourceClass; space = r.spaceID; first = r.rangeLowerBound;
    end = uint64_t(r.rangeUpperBound) + 1; index = call->getArgOperand(2);
  } else if (Opcode(call) == OpCode::CreateHandleFromHeap) {
    const bool sampler = !cast<ConstantInt>(call->getArgOperand(2))->isZero();
    const auto *slot = dyn_cast<ConstantInt>(call->getArgOperand(1));
    uint32_t result = 0;
    for (size_t i = 0; i < count; ++i) {
      const auto &r = policy[i];
      if (r.space == SCORPI_DIRECT_HEAP_REGISTER_SPACE &&
          (r.resource_class == unsigned(ResourceClass::Sampler)) == sampler &&
          (!slot || (slot->getZExtValue() >= r.base_register &&
                    slot->getZExtValue() - r.base_register < r.count)))
        result |= r.requirements;
    }
    return result;
  } else return UINT32_MAX;
  if (auto *constant = dyn_cast<ConstantInt>(index)) {
    auto reg = constant->getZExtValue();
    if (reg < first || reg >= end) return UINT32_MAX;
    first = reg; end = reg + 1;
  }
  uint32_t result = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto &r = policy[i];
    if (r.resource_class == cls && r.space == space &&
        uint64_t(r.base_register) < end && first < uint64_t(r.base_register) + r.count)
      result |= r.requirements;
  }
  return result;
}

class Lowering {
  DxilModule &dm;
  const ScorpiTypedBufferBinding *bindings;
  size_t count;
  uint32_t space, resourceID;
  uint32_t descriptorResourceIDs[2];
  bool minmaxFiltering;
  bool nativeTextures;
  bool nativeLinearBorder;
  bool bindingPolicy, specializeSamplers, nativeComparisonLevel;
  const ScorpiSamplingRequirement *policy;
  size_t policyCount;
  std::map<Function *, Value *> metadataHandles;
  std::map<Function *, Value *> pointHandles;
  uint32_t pointID = UINT32_MAX;
  std::map<std::pair<Value *, unsigned>, Value *> words;

  CallInst *Call(IRBuilder<> &b, OpCode opcode, Type *type, std::vector<Value *> args) {
    args.insert(args.begin(), b.getInt32(unsigned(opcode)));
    if (opcode == OpCode::GetDimensions) type = b.getVoidTy();
    return b.CreateCall(dm.GetOP()->GetOpFunc(opcode, type), args);
  }
  Value *MetadataHandle(Function *f) {
    auto found = metadataHandles.find(f);
    if (found != metadataHandles.end()) return found->second;
    IRBuilder<> b(&*f->getEntryBlock().getFirstInsertionPt());
    Value *handle;
    auto &resource = dm.GetSRV(resourceID);
    if (dm.GetShaderModel()->GetMinor() >= 6) {
      auto binding = resource_helper::loadBindingFromResourceBase(&resource);
      auto *value = resource_helper::getAsConstant(binding, dm.GetOP()->GetResourceBindingType(), *dm.GetShaderModel());
      auto *raw = Call(b, OpCode::CreateHandleFromBinding, b.getVoidTy(), {value, b.getInt32(0), b.getFalse()});
      auto props = resource_helper::loadPropsFromResourceBase(&resource);
      auto *properties = resource_helper::getAsConstant(props, dm.GetOP()->GetResourcePropertiesType(), *dm.GetShaderModel());
      handle = Call(b, OpCode::AnnotateHandle, b.getVoidTy(), {raw, properties});
    } else {
      handle = Call(b, OpCode::CreateHandle, b.getVoidTy(),
          {b.getInt8(unsigned(ResourceClass::SRV)), b.getInt32(resourceID), b.getInt32(0), b.getFalse()});
    }
    metadataHandles[f] = handle;
    return handle;
  }
  unsigned MetadataResource(std::unique_ptr<DxilResource> resource) {
    for (const auto &existing : dm.GetSRVs())
      if (existing->GetSpaceID() == resource->GetSpaceID() &&
          existing->GetLowerBound() == resource->GetLowerBound() &&
          existing->GetGlobalName() == resource->GetGlobalName()) return existing->GetID();
    return dm.AddSRV(std::move(resource));
  }
  Value *Load(IRBuilder<> &b, Value *handle, Value *offset) {
    return b.CreateExtractValue(Call(b, OpCode::BufferLoad, b.getInt32Ty(),
        {handle, offset, UndefValue::get(b.getInt32Ty())}), 0);
  }
  Value *PointSampler(Function *fn) {
    if(pointHandles.count(fn))return pointHandles[fn];
    if(pointID==UINT32_MAX){
      auto sampler=std::make_unique<DxilSampler>();
      sampler->SetID(dm.GetSamplers().size());sampler->SetKind(ResourceKind::Sampler);
      sampler->SetSamplerKind(SamplerKind::Default);sampler->SetSpaceID(space);
      sampler->SetLowerBound(0);sampler->SetRangeSize(1);sampler->SetGlobalName("ScorpiCubePointSampler");
      sampler->SetGlobalSymbol(UndefValue::get(StructType::create(fn->getContext(),{Type::getInt32Ty(fn->getContext())},"ScorpiCubePointSampler")->getPointerTo()));
      pointID=dm.AddSampler(std::move(sampler));
    }
    IRBuilder<> b(&*fn->getEntryBlock().getFirstInsertionPt());
    auto &sampler=dm.GetSampler(pointID);Value *handle;
    if(dm.GetShaderModel()->GetMinor()>=6){
      auto binding=resource_helper::loadBindingFromResourceBase(&sampler);
      auto *value=resource_helper::getAsConstant(binding,dm.GetOP()->GetResourceBindingType(),*dm.GetShaderModel());
      auto *raw=Call(b,OpCode::CreateHandleFromBinding,b.getVoidTy(),{value,b.getInt32(0),b.getFalse()});
      auto props=resource_helper::loadPropsFromResourceBase(&sampler);
      handle=Call(b,OpCode::AnnotateHandle,b.getVoidTy(),{raw,resource_helper::getAsConstant(props,dm.GetOP()->GetResourcePropertiesType(),*dm.GetShaderModel())});
    }else handle=Call(b,OpCode::CreateHandle,b.getVoidTy(),{b.getInt8(unsigned(ResourceClass::Sampler)),b.getInt32(pointID),b.getInt32(0),b.getFalse()});
    return pointHandles[fn]=handle;
  }
public:
  Lowering(DxilModule &module, const ScorpiTypedBufferBinding *ranges,
      size_t n, uint32_t s, uint32_t self, uint32_t options,
      const ScorpiSamplingRequirement *p, size_t pn) : dm(module), bindings(ranges), count(n), space(s),
      minmaxFiltering(!(options & (SCORPI_SHADER_NO_MINMAX_FILTERING | SCORPI_SHADER_NATIVE_TEXTURES))),
      nativeTextures(options & SCORPI_SHADER_NATIVE_TEXTURES),
      nativeLinearBorder(options & SCORPI_SHADER_NATIVE_LINEAR_BORDER),
      bindingPolicy(options & SCORPI_SHADER_BINDING_POLICY),
      specializeSamplers(options & SCORPI_SHADER_SPECIALIZE_SAMPLERS),
      nativeComparisonLevel(options & SCORPI_SHADER_NATIVE_COMPARISON_LEVEL),
      policy(p), policyCount(pn) {
    (void)self; // ABI v3 never subtracts GPU addresses.
    auto &ctx = dm.GetModule()->getContext();
    auto resource = std::make_unique<DxilResource>();
    resource->SetID(dm.GetSRVs().size()); resource->SetRW(false);
    resource->SetKind(ResourceKind::RawBuffer); resource->SetSpaceID(space);
    resource->SetLowerBound(0); resource->SetRangeSize(1);
    resource->SetGlobalName("ScorpiTypedBufferMetadata");
    resource->SetGlobalSymbol(UndefValue::get(StructType::create(ctx,
        {Type::getInt32Ty(ctx)}, "ScorpiTypedBufferMetadata")->getPointerTo()));
    resourceID = MetadataResource(std::move(resource));
    for (unsigned i = 0; i != 2; ++i) {
      auto descriptors = std::make_unique<DxilResource>();
      descriptors->SetID(dm.GetSRVs().size()); descriptors->SetRW(false);
      descriptors->SetKind(ResourceKind::RawBuffer); descriptors->SetSpaceID(space);
      descriptors->SetLowerBound(i ? SCORPI_METADATA_SAMPLER_REGISTER : SCORPI_METADATA_RESOURCE_REGISTER);
      descriptors->SetRangeSize(i ? SCORPI_METADATA_SAMPLER_DESCRIPTORS : SCORPI_METADATA_RESOURCE_DESCRIPTORS);
      descriptors->SetGlobalName(i ? "ScorpiSamplerMetadata" : "ScorpiResourceMetadata");
      auto *element = StructType::create(ctx,
          {Type::getInt32Ty(ctx)}, "ScorpiDescriptorMetadata");
      descriptors->SetGlobalSymbol(UndefValue::get(
          ArrayType::get(element, descriptors->GetRangeSize())->getPointerTo()));
      descriptorResourceIDs[i] = MetadataResource(std::move(descriptors));
    }
  }

  Value *DescriptorMetadataHandle(IRBuilder<> &b, Value *slot, bool sampler) {
    auto &resource = dm.GetSRV(descriptorResourceIDs[sampler]);
    auto *index = b.CreateAdd(slot, b.getInt32(resource.GetLowerBound()));
    if (dm.GetShaderModel()->GetMinor() >= 6) {
      auto binding = resource_helper::loadBindingFromResourceBase(&resource);
      auto *value = resource_helper::getAsConstant(binding, dm.GetOP()->GetResourceBindingType(), *dm.GetShaderModel());
      auto *raw = Call(b, OpCode::CreateHandleFromBinding, b.getVoidTy(), {value, index, b.getTrue()});
      auto props = resource_helper::loadPropsFromResourceBase(&resource);
      return Call(b, OpCode::AnnotateHandle, b.getVoidTy(), {raw,
          resource_helper::getAsConstant(props, dm.GetOP()->GetResourcePropertiesType(), *dm.GetShaderModel())});
    }
    return Call(b, OpCode::CreateHandle, b.getVoidTy(), {b.getInt8(unsigned(ResourceClass::SRV)),
        b.getInt32(resource.GetID()), index, b.getTrue()});
  }

  // Word 7 returns the metadata buffer handle, used for view-local feedback.
  Value *Word(Value *handle, unsigned word, bool atomicOrigin = false, bool rawWord = false) {
    auto key = std::make_pair(handle, word * 4 + unsigned(atomicOrigin) * 2 + unsigned(rawWord));
    auto found = words.find(key);
    if (found != words.end()) return found->second;
    if (auto *phi = dyn_cast<PHINode>(handle)) {
      auto *value = PHINode::Create(word == 7 && !atomicOrigin && !rawWord ? dm.GetOP()->GetHandleType() : Type::getInt32Ty(phi->getContext()), phi->getNumIncomingValues(),
          "scorpi.view.prefix", phi);
      words[key] = value;
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i)
        value->addIncoming(Word(phi->getIncomingValue(i), word, atomicOrigin, rawWord), phi->getIncomingBlock(i));
      return value;
    }
    if (auto *select = dyn_cast<SelectInst>(handle)) {
      auto *a = Word(select->getTrueValue(), word, atomicOrigin, rawWord), *b = Word(select->getFalseValue(), word, atomicOrigin, rawWord);
      IRBuilder<> builder(select->getNextNode());
      return words[key] = builder.CreateSelect(select->getCondition(), a, b);
    }
    auto *call = dyn_cast<CallInst>(handle);
    if (!call) throw std::runtime_error("unsupported typed-buffer handle");
    if (Opcode(call) == OpCode::AnnotateHandle) return words[key] = Word(call->getArgOperand(1), word, atomicOrigin, rawWord);
    const bool directHeap = Opcode(call) == OpCode::CreateHandleFromHeap;
    uint32_t cls, resourceSpace = 0, lower = 0;
    Value *index;
    if (Opcode(call) == OpCode::CreateHandle) {
      cls = cast<ConstantInt>(call->getArgOperand(1))->getZExtValue();
      unsigned id = cast<ConstantInt>(call->getArgOperand(2))->getZExtValue();
      const DxilResourceBase &resource = cls == unsigned(ResourceClass::Sampler) ?
          static_cast<const DxilResourceBase &>(dm.GetSampler(id)) :
          cls == unsigned(ResourceClass::SRV) ? dm.GetSRV(id) : dm.GetUAV(id);
      resourceSpace = resource.GetSpaceID(); lower = resource.GetLowerBound(); index = call->getArgOperand(3);
    } else if (Opcode(call) == OpCode::CreateHandleFromBinding) {
      auto binding = resource_helper::loadBindingFromConstant(*cast<Constant>(call->getArgOperand(1)));
      cls = binding.resourceClass; resourceSpace = binding.spaceID; lower = binding.rangeLowerBound;
      index = call->getArgOperand(2);
    } else if (directHeap) {
      cls = cast<ConstantInt>(call->getArgOperand(2))->isZero() ?
          unsigned(ResourceClass::SRV) : unsigned(ResourceClass::Sampler);
      index = call->getArgOperand(1);
    } else throw std::runtime_error("unsupported typed-buffer binding");
    // The selected native variant proves that all reachable SRV textures are
    // non-sparse and have zero resource MinLOD. Carry that proof into accesses
    // retained for instruction clamps or status consumers: otherwise their
    // dead software filter bodies survive into the Metal compiler. Do not
    // apply this to UAVs (not covered by the native SRV binding policy).
    if (!directHeap && cls == unsigned(ResourceClass::SRV) && (word == 0 || word == 4)) {
      std::set<Value *> seen;
      const uint32_t needed = word == 0 ? SCORPI_SAMPLING_SPARSE : SCORPI_SAMPLING_RESOURCE_MIN_LOD;
      if (bindingPolicy ? !(SamplingRequirements(dm, handle, policy, policyCount, seen) & needed) : nativeTextures)
        return words[key] = ConstantInt::get(Type::getInt32Ty(call->getContext()), 0);
    }
    const ScorpiTypedBufferBinding *range = nullptr;
    for (size_t i = 0; !directHeap && i < count; ++i) {
      const auto &r = bindings[i];
      if (cls == r.resource_class && resourceSpace == r.space && lower >= r.base_register &&
          uint64_t(lower) - r.base_register < r.count) { range = &r; break; }
    }
    if (!directHeap && !range) throw std::runtime_error("typed buffer not covered by a visible descriptor-table range");
    IRBuilder<> b(call->getNextNode());
    Value *metadata;
    Value *offset = b.getInt32(0);
    const bool table = directHeap || range->table_offset != UINT32_MAX;
    if (directHeap) {
      metadata = DescriptorMetadataHandle(b, index, cls == unsigned(ResourceClass::Sampler));
    } else {
      metadata = MetadataHandle(call->getParent()->getParent());
      offset = b.getInt32(range->feedback_offset);
    }
    if (table && !directHeap) {
      auto *base = Load(b, metadata, offset);
      auto *slot = b.CreateAdd(base, b.CreateAdd(b.CreateSub(index, b.getInt32(range->base_register)),
          b.getInt32(range->table_offset)));
      metadata = DescriptorMetadataHandle(b, slot, cls == unsigned(ResourceClass::Sampler));
      offset = b.getInt32(0);
    }
    if (word == 7 && !atomicOrigin && !rawWord) return words[key] = metadata;
    if (atomicOrigin && table) {
      auto *dimensions = Call(b,OpCode::GetDimensions,b.getInt32Ty(),{metadata,b.getInt32(0)});
      auto *present = b.CreateICmpUGE(b.CreateExtractValue(dimensions,0),b.getInt32(SCORPI_METADATA_RECORD_BYTES));
      auto *before = b.GetInsertBlock();
      auto *after = before->splitBasicBlock(b.GetInsertPoint(),"scorpi.atomic.origin.end");
      before->getTerminator()->eraseFromParent();
      auto *load = BasicBlock::Create(call->getContext(),"scorpi.atomic.origin.load",before->getParent(),after);
      b.SetInsertPoint(before);b.CreateCondBr(present,load,after);
      b.SetInsertPoint(load);
      auto *value = Load(b,metadata,b.CreateAdd(offset,b.getInt32(word*4)));
      b.CreateBr(after);b.SetInsertPoint(&*after->begin());
      auto *result = b.CreatePHI(b.getInt32Ty(),2);
      result->addIncoming(b.getInt32(0),before);result->addIncoming(value,load);
      return words[key] = result;
    }
    return words[key] = Load(b, metadata, b.CreateAdd(offset, b.getInt32(word * 4)));
  }

  void RewriteRootBufferDimensions(CallInst *call) {
    auto *handle = call->getArgOperand(1);
    auto *low = Word(handle, SCORPI_ROOT_BUFFER_LENGTH_WORD, false, true);
    auto *high = Word(handle, SCORPI_ROOT_BUFFER_LENGTH_WORD + 1, false, true);
    IRBuilder<> b(call);
    auto *bytes = b.CreateOr(b.CreateZExt(low, b.getInt64Ty()),
        b.CreateShl(b.CreateZExt(high, b.getInt64Ty()), b.getInt64(32)));
    std::set<Value *> seen;
    Value *count = bytes;
    if (Kind(handle, dm, seen) == ResourceKind::StructuredBuffer) {
      seen.clear();
      const auto stride = StructuredStride(handle, dm, seen);
      if (!stride) throw std::runtime_error("root-buffer dimension query has no structure stride");
      count = b.CreateUDiv(bytes, b.getInt64(stride));
    }
    auto *dimensions = b.CreateInsertValue(UndefValue::get(call->getType()),
        b.CreateTrunc(count, b.getInt32Ty()), 0);
    call->replaceAllUsesWith(dimensions);
    call->eraseFromParent();
  }

  void RewriteLogicalSampleCount(ExtractValueInst *count) {
    auto *query = cast<CallInst>(count->getAggregateOperand());
    // D3D11 can bind single-sample storage to a multisampled shader view.
    // The native texture query uses the shader's declared texture type.
    Value *samples = Word(query->getArgOperand(1), SCORPI_TEXTURE_SAMPLE_COUNT_WORD);
    const auto *mip = dyn_cast<ConstantInt>(query->getArgOperand(2));
    // The center flag stays in a pattern query: no standard pattern matches it.
    if (!mip || !mip->equalsInt(scorpi::SamplePatternQuery)) {
      IRBuilder<> b(count);
      samples = b.CreateAnd(samples, b.getInt32(~SCORPI_TEXTURE_CENTER_SAMPLES));
    }
    count->replaceAllUsesWith(samples);
    count->eraseFromParent();
  }

  void Rewrite(CallInst *call, bool mayBeRGB32, bool extendedPrefix, bool nativeAddressing,
      bool viewRelative) {
    auto *handle = call->getArgOperand(1);
    auto *word = Word(handle, 5);
    IRBuilder<> b(call);
    Value *prefix = b.CreateAnd(word, b.getInt32(255), "scorpi.view.prefix");
    // A view-relative converter already removes the 8-bit descriptor prefix
    // from GetDimensions. Restore the texture-buffer width the bounds use.
    Value *nativePrefix = viewRelative ? prefix : b.getInt32(0);
    Value *scale = b.getInt32(1), *extra = b.getInt32(0);
    if (mayBeRGB32) scale = b.CreateSelect(b.CreateICmpNE(b.CreateAnd(word,b.getInt32(1u<<30)),b.getInt32(0)),b.getInt32(3),b.getInt32(1));
    if (extendedPrefix) {
      auto *high = b.CreateAnd(b.CreateLShr(word,b.getInt32(16)),b.getInt32(0x3fff));
      extra = b.CreateMul(high,b.CreateSelect(b.CreateICmpEQ(scale,b.getInt32(3)),b.getInt32(1),b.getInt32(256)));
      prefix = b.CreateAdd(prefix,b.CreateMul(extra,scale));
    }
    if (Opcode(call) == OpCode::GetDimensions) {
      b.SetInsertPoint(call->getNextNode());
      auto *width = cast<Instruction>(b.CreateExtractValue(call, 0));
      // RGB32 is represented by three scalar texture-buffer texels. Older
      // converters return the full texture width, including the prefix.
      Value *length = b.CreateSub(b.CreateAdd(width, nativePrefix), prefix);
      if (mayBeRGB32) {
        length = b.CreateUDiv(length, scale);
      }
      auto *fixed = cast<Instruction>(b.CreateInsertValue(call, length, 0));
      call->replaceAllUsesWith(fixed);
      width->setOperand(0, call); fixed->setOperand(0, call);
      return;
    }
    unsigned indexOperand = Opcode(call) == OpCode::AtomicBinOp ? 3 : 2;
    auto *index = call->getArgOperand(indexOperand);
    auto *dimensions = Call(b, OpCode::GetDimensions, b.getInt32Ty(), {handle, b.getInt32(0)});
    auto *width = b.CreateAdd(b.CreateExtractValue(dimensions, 0), nativePrefix);
    auto *length = b.CreateUDiv(b.CreateSub(width, prefix),scale);
    auto *valid = b.CreateICmpULT(index, length);
    // Only a reachable extended sparse prefix adds this small index fixup.
    // Ordinary accesses and native loads/stores/atomics retain their bodies.
    Value *bounded = b.CreateSelect(valid, index, length);
    Value *offset = nativeAddressing ? extra : prefix;
    if (viewRelative && mayBeRGB32) {
      // A view-relative converter loads RGB32 from the descriptor GPU address,
      // which is the view start: no prefix applies and no texture bounds the
      // load. Read element 0 instead and return the zeros D3D requires.
      auto *rgb32 = b.CreateICmpEQ(scale, b.getInt32(3));
      offset = b.CreateSelect(rgb32, b.getInt32(0), offset);
      bounded = b.CreateSelect(b.CreateAnd(rgb32, b.CreateNot(valid)), b.getInt32(0), bounded);
      if (Opcode(call) == OpCode::BufferLoad) ZeroInvalidLoad(call, b.CreateOr(valid, b.CreateNot(rgb32)));
    }
    call->setArgOperand(indexOperand, b.CreateAdd(bounded, offset));
    if (mayBeRGB32 && Opcode(call) == OpCode::BufferLoad)
      ReadRGB32LoadAsXYZ(call, b.CreateICmpEQ(scale, b.getInt32(3)), valid);
  }

  // The native RGB32 addressing covers only a load read as exactly x, y and
  // z. DXBC declares four-component views, so a w read, or a partial read,
  // otherwise falls back to one scalar texel. RGB32 has no w channel: D3D
  // returns 1 there, or 0 out of bounds. Another format bound to the same
  // register reads its native w from a separate load.
  static void ReadRGB32LoadAsXYZ(CallInst *call, Value *rgb32, Value *valid) {
    std::array<std::vector<ExtractValueInst *>, 4> components;
    for (auto *user : call->users()) {
      auto *extract = dyn_cast<ExtractValueInst>(user);
      if (!extract || extract->getNumIndices() != 1) return;
      if (*extract->idx_begin() < 4) components[*extract->idx_begin()].push_back(extract);
    }
    IRBuilder<> b(call->getNextNode());
    for (unsigned c = 0; c < 3; ++c)
      if (components[c].empty()) b.CreateExtractValue(call, c);
    if (components[3].empty()) return;
    auto *native = cast<CallInst>(call->clone());
    native->insertAfter(call);
    b.SetInsertPoint(native->getNextNode());
    Type *type = components[3].front()->getType();
    Constant *one = type->isFloatingPointTy() ? ConstantFP::get(type, 1.0) : ConstantInt::get(type, 1);
    Value *w = b.CreateSelect(rgb32, b.CreateSelect(valid, one, Constant::getNullValue(type)),
        b.CreateExtractValue(native, 3));
    for (auto *extract : components[3]) {
      extract->replaceAllUsesWith(w);
      extract->eraseFromParent();
    }
  }

  // Replaces the loaded value components with zero where keep is false. The
  // status component remains the native residency result.
  static void ZeroInvalidLoad(CallInst *call, Value *keep) {
    std::vector<ExtractValueInst *> values;
    for (auto *user : call->users())
      if (auto *extract = dyn_cast<ExtractValueInst>(user))
        if (extract->getNumIndices() == 1 && *extract->idx_begin() < 4) values.push_back(extract);
    for (auto *extract : values) {
      IRBuilder<> b(extract->getNextNode());
      auto *zero = Constant::getNullValue(extract->getType());
      auto *selected = cast<Instruction>(b.CreateSelect(keep, extract, zero));
      extract->replaceAllUsesWith(selected);
      selected->setOperand(1, extract);
    }
  }

  Value *TextureResident(IRBuilder<> &b,Value *texture,Value *mip,Value *x,Value *y,Value *slice) {
    auto *offset=Word(texture,0);auto *sparse=b.CreateICmpNE(offset,b.getInt32(0));
    auto *handle=Word(texture,7);
    auto read=[&](Value *word)->Value*{
      auto *address=b.CreateSelect(sparse,b.CreateAdd(offset,b.CreateMul(word,b.getInt32(4))),b.getInt32(0));
      return Load(b,handle,address);
    };
    auto constant=[&](unsigned word){return read(b.getInt32(word));};
    auto safeDivisor=[&](Value *v){return b.CreateSelect(b.CreateICmpEQ(v,b.getInt32(0)),b.getInt32(1),v);};
    auto *validMip=b.CreateICmpULT(mip,constant(0));
    auto *record=b.CreateAdd(b.getInt32(8),b.CreateMul(b.CreateSelect(validMip,mip,b.getInt32(0)),b.getInt32(5)));
    auto field=[&](unsigned n){return read(b.CreateAdd(record,b.getInt32(n)));};
    auto *valid=b.CreateAnd(validMip,b.CreateAnd(b.CreateICmpULT(x,field(2)),b.CreateAnd(b.CreateICmpULT(y,field(3)),b.CreateICmpULT(slice,constant(5)))));
    auto *tile=b.CreateAdd(field(0),b.CreateAdd(b.CreateUDiv(x,safeDivisor(constant(1))),b.CreateMul(b.CreateUDiv(y,safeDivisor(constant(2))),field(1))));
    tile=b.CreateAdd(tile,b.CreateMul(b.CreateAdd(slice,constant(6)),constant(3)));
    tile=b.CreateSelect(b.CreateAnd(sparse,valid),tile,b.getInt32(0));
    auto *bits=read(b.CreateAdd(constant(4),b.CreateUDiv(tile,b.getInt32(32))));
    auto *mapped=b.CreateICmpNE(b.CreateAnd(b.CreateLShr(bits,b.CreateAnd(tile,b.getInt32(31))),b.getInt32(1)),b.getInt32(0));
    mapped=b.CreateSelect(b.CreateICmpEQ(field(4),b.getInt32(UINT32_MAX)),mapped,b.CreateICmpNE(field(4),b.getInt32(0)));
    return b.CreateOr(b.CreateNot(sparse),b.CreateOr(b.CreateNot(valid),mapped));
  }

  static void ReplaceStatus(CallInst *call, Value *mapped) {
    IRBuilder<> b(call);
    std::vector<ExtractValueInst*> statuses;
    for(auto *user:call->users())if(auto *extract=dyn_cast<ExtractValueInst>(user))
      if(extract->getNumIndices()==1 && *extract->idx_begin()==4)statuses.push_back(extract);
    for(auto *extract:statuses){extract->replaceAllUsesWith(b.CreateZExt(mapped,b.getInt32Ty()));extract->eraseFromParent();}
  }

  void RewriteBufferStatus(CallInst *call) {
    bool used=false;for(auto *u:call->users())if(auto *e=dyn_cast<ExtractValueInst>(u))used|=e->getNumIndices()==1&&*e->idx_begin()==4;
    if(!used)return;
    auto *buffer=call->getArgOperand(1);auto *offset=Word(buffer,6);IRBuilder<> b(call);
    auto *sparse=b.CreateICmpNE(offset,b.getInt32(0));auto *metadata=Word(buffer,7);
    auto read=[&](Value *word){return Load(b,metadata,b.CreateSelect(sparse,b.CreateAdd(offset,b.CreateMul(word,b.getInt32(4))),b.getInt32(0)));};
    auto word=[&](unsigned n){return read(b.getInt32(n));};
    auto u64=[&](Value *v){return b.CreateZExt(v,b.getInt64Ty());};
    auto pair=[&](unsigned n){return b.CreateOr(u64(word(n)),b.CreateShl(u64(word(n+1)),b.getInt64(32)));};
    auto *size=pair(0),*viewOffset=pair(2);std::set<Value*> seen;auto kind=Kind(buffer,dm,seen);
    Value *position=u64(call->getArgOperand(2));
    if(kind==ResourceKind::TypedBuffer)position=b.CreateMul(position,u64(word(4)));
    if(kind==ResourceKind::StructuredBuffer){
      // Root descriptors have no stride in their descriptor metadata. DXIL
      // carries the structured element size for both table and root handles.
      seen.clear();unsigned stride=StructuredStride(buffer,dm,seen);
      if(!stride)throw std::runtime_error("missing structured-buffer feedback stride");
      position=b.CreateMul(position,b.getInt64(stride));
    }
    if(kind==ResourceKind::StructuredBuffer&&!isa<UndefValue>(call->getArgOperand(3)))position=b.CreateAdd(position,u64(call->getArgOperand(3)));
    unsigned mask=0;
    if(Opcode(call)==OpCode::RawBufferLoad)mask=cast<ConstantInt>(call->getArgOperand(4))->getZExtValue();
    else for(auto *u:call->users())if(auto *e=dyn_cast<ExtractValueInst>(u))if(e->getNumIndices()==1&&*e->idx_begin()<4)mask|=1u<<*e->idx_begin();
    if(!mask)mask=1;
    const unsigned componentBytes=call->getType()->getStructElementType(0)->getPrimitiveSizeInBits()/8;
    Value *mapped=b.getTrue();
    for(unsigned c=0;c<(kind==ResourceKind::TypedBuffer?1u:4u);++c){
      if(kind!=ResourceKind::TypedBuffer&&!(mask&(1u<<c)))continue;
      auto *start=b.CreateAdd(position,b.getInt64(c*componentBytes));
      Value *bytes=kind==ResourceKind::TypedBuffer?u64(word(4)):b.getInt64(componentBytes);
      auto *valid=b.CreateAnd(b.CreateICmpULT(start,size),b.CreateICmpULE(bytes,b.CreateSub(size,start)));
      auto *absolute=b.CreateAdd(viewOffset,start),*end=b.CreateAdd(absolute,b.CreateSub(bytes,b.getInt64(1)));
      // Each returned component/typed texel spans at most two 64-KiB pages.
      for(auto *address:{absolute,end}){
        auto *tile=b.CreateTrunc(b.CreateLShr(address,b.getInt64(16)),b.getInt32Ty());
        tile=b.CreateSelect(b.CreateAnd(sparse,valid),tile,b.getInt32(0));
        auto *bits=read(b.CreateAdd(b.getInt32(8),b.CreateLShr(tile,b.getInt32(5))));
        auto *present=b.CreateICmpNE(b.CreateAnd(b.CreateLShr(bits,b.CreateAnd(tile,b.getInt32(31))),b.getInt32(1)),b.getInt32(0));
        mapped=b.CreateAnd(mapped,b.CreateOr(b.CreateNot(b.CreateAnd(sparse,valid)),present));
      }
    }
    ReplaceStatus(call,mapped);
  }

  Value *Compare(IRBuilder<> &b,Value *state,Value *reference,Value *value) {
    auto *function=b.CreateAnd(b.CreateLShr(state,b.getInt32(24)),b.getInt32(15));
    Value *tests[]={b.getFalse(),b.getFalse(),b.CreateFCmpOLT(reference,value),b.CreateFCmpOEQ(reference,value),
      b.CreateFCmpOLE(reference,value),b.CreateFCmpOGT(reference,value),b.CreateFCmpUNE(reference,value),b.CreateFCmpOGE(reference,value),b.getTrue()};
    Value *result=b.getFalse();for(unsigned i=2;i<=8;++i)result=b.CreateSelect(b.CreateICmpEQ(function,b.getInt32(i)),tests[i],result);
    return b.CreateUIToFP(result,value->getType());
  }

  void CubeFootprint(IRBuilder<> &b, Value **coord, Value *gradient[2][3], Value *width, Value **length) {
    auto f = [&](double x) { return ConstantFP::get(b.getFloatTy(), x); };
    auto op = [&](OpCode code, Value *x) { return Call(b, code, b.getFloatTy(), {x}); };
    auto max = [&](Value *x, Value *y) { return Call(b, OpCode::FMax, b.getFloatTy(), {x, y}); };
    auto *ax = op(OpCode::FAbs, coord[0]), *ay = op(OpCode::FAbs, coord[1]), *az = op(OpCode::FAbs, coord[2]);
    auto *z = b.CreateAnd(b.CreateFCmpOGE(az, ax), b.CreateFCmpOGE(az, ay));
    auto *y = b.CreateAnd(b.CreateNot(z), b.CreateFCmpOGE(ay, ax));
    auto choose = [&](Value **v) { return b.CreateSelect(z, v[2], b.CreateSelect(y, v[1], v[0])); };
    auto *major = op(OpCode::FAbs, choose(coord));
    auto *sign = b.CreateSelect(b.CreateFCmpOLT(choose(coord), f(0)), f(-1), f(1));
    Value *uv[2] = {b.CreateSelect(b.CreateOr(z, y), coord[0], coord[2]), b.CreateSelect(y, coord[2], coord[1])};
    auto *scale = b.CreateFMul(b.CreateUIToFP(width, b.getFloatTy()), f(.5));
    auto *denominator = max(b.CreateFMul(major, major), f(1e-30));
    for (unsigned axis = 0; axis < 2; ++axis) {
      auto *dm = b.CreateFMul(choose(gradient[axis]), sign);
      Value *g[2] = {b.CreateSelect(b.CreateOr(z, y), gradient[axis][0], gradient[axis][2]),
                     b.CreateSelect(y, gradient[axis][2], gradient[axis][1])};
      for (unsigned c = 0; c < 2; ++c) {
        auto *d = b.CreateFMul(
            scale, b.CreateFDiv(b.CreateFSub(b.CreateFMul(g[c], major), b.CreateFMul(uv[c], dm)), denominator));
        length[axis] = b.CreateFAdd(length[axis], b.CreateFMul(d, d));
      }
    }
  }

  // Metal's texture LOD query is fragment-only. Keep the workaround local to
  // CalculateLOD in compute: native quad derivatives and texture dimensions
  // form the footprint, while the existing sampler metadata supplies D3D's
  // bias, clamps and mip-filter rounding. Ordinary sample instructions stay
  // native and shaders without this query acquire no extra instructions.
  void RewriteComputeLOD(CallInst *call, ResourceKind kind) {
    auto *texture = call->getArgOperand(1);
    auto *sampler = call->getArgOperand(2);
    auto *state = Word(sampler, 2);
    auto *bias = Word(sampler, 4);
    IRBuilder<> b(call);
    auto f = [&](double x) { return ConstantFP::get(b.getFloatTy(), x); };
    auto op = [&](OpCode code, Value *x) { return Call(b, code, b.getFloatTy(), {x}); };
    auto max = [&](Value *x, Value *y) { return Call(b, OpCode::FMax, b.getFloatTy(), {x, y}); };
    auto min = [&](Value *x, Value *y) { return Call(b, OpCode::FMin, b.getFloatTy(), {x, y}); };
    auto *dimensions = Call(b, OpCode::GetDimensions, b.getVoidTy(), {texture, b.getInt32(0)});
    const bool cube = kind == ResourceKind::TextureCube || kind == ResourceKind::TextureCubeArray;
    const unsigned axes = cube || kind == ResourceKind::Texture3D                                   ? 3
                          : kind == ResourceKind::Texture1D || kind == ResourceKind::Texture1DArray ? 1
                                                                                                    : 2;
    Value *coord[3]{}, *gradient[2][3]{};
    for (unsigned c = 0; c < axes; ++c) {
      coord[c] = call->getArgOperand(3 + c);
      gradient[0][c] = op(OpCode::DerivCoarseX, coord[c]);
      gradient[1][c] = op(OpCode::DerivCoarseY, coord[c]);
    }
    Value *length[2] = {f(0), f(0)};
    Value *scaled[2][3] = {{f(0), f(0), f(0)}, {f(0), f(0), f(0)}};
    if (cube) {
      CubeFootprint(b, coord, gradient, b.CreateExtractValue(dimensions, 0), length);
    } else {
      for (unsigned axis = 0; axis < 2; ++axis)
        for (unsigned c = 0; c < axes; ++c) {
          auto *size = b.CreateUIToFP(b.CreateExtractValue(dimensions, c), b.getFloatTy());
          auto *d = b.CreateFMul(gradient[axis][c], size);
          scaled[axis][c] = d;
          length[axis] = b.CreateFAdd(length[axis], b.CreateFMul(d, d));
        }
    }
    Value *squaredFootprint = max(length[0], length[1]);
    if (!cube) {
      // The eigenvalues of J*J^T are the squared principal ellipse axes.
      // This also covers nonorthogonal and volume gradients without changing
      // native sample filtering. Cube anisotropy may use trilinear LOD.
      Value *dot = f(0);
      for (unsigned c = 0; c < 3; ++c)
        dot = b.CreateFAdd(dot, b.CreateFMul(scaled[0][c], scaled[1][c]));
      auto *delta = b.CreateFSub(length[0], length[1]);
      auto *discriminant =
          op(OpCode::Sqrt, b.CreateFAdd(b.CreateFMul(delta, delta), b.CreateFMul(f(4), b.CreateFMul(dot, dot))));
      auto *sum = b.CreateFAdd(length[0], length[1]);
      auto *major = b.CreateFMul(f(.5), b.CreateFAdd(sum, discriminant));
      auto *minor = max(f(0), b.CreateFMul(f(.5), b.CreateFSub(sum, discriminant)));
      auto *anisotropy = b.CreateUIToFP(
          b.CreateAdd(b.CreateAnd(b.CreateLShr(state, b.getInt32(20)), b.getInt32(15)), b.getInt32(1)), b.getFloatTy());
      auto *anisoFootprint = max(minor, b.CreateFDiv(major, b.CreateFMul(anisotropy, anisotropy)));
      squaredFootprint = b.CreateSelect(b.CreateICmpNE(b.CreateAnd(state, b.getInt32(0x40)), b.getInt32(0)),
                                        anisoFootprint, squaredFootprint);
    }
    Value *rawLOD =
        b.CreateFAdd(b.CreateFMul(op(OpCode::Log, squaredFootprint), f(.5)), b.CreateBitCast(bias, b.getFloatTy()));
    FinishLOD(b, call, rawLOD, dimensions);
  }

  // The native fragment LOD query omits the sampler's MipLODBias, which the
  // converter applies only inside sample instructions. Bias the native
  // unclamped LOD, then clamp it like the compute query. Queries whose bound
  // sampler has no bias stay native.
  void RewriteBiasedLOD(CallInst *call) {
    IRBuilder<> b(call);
    auto *unclamped = cast<CallInst>(call->clone());
    unclamped->setArgOperand(6, b.getFalse());
    b.Insert(unclamped);
    auto *bias = b.CreateBitCast(Word(call->getArgOperand(2), 4), b.getFloatTy());
    auto *dimensions = Call(b, OpCode::GetDimensions, b.getVoidTy(), {call->getArgOperand(1), b.getInt32(0)});
    FinishLOD(b, call, b.CreateFAdd(unclamped, bias), dimensions);
  }

  // D3D's clamped LOD: sampler MaxLOD/MinLOD, resource MinLOD and the mip
  // range, then point-mip rounding. The unclamped query returns rawLOD.
  void FinishLOD(IRBuilder<> &b, CallInst *call, Value *rawLOD, Value *dimensions) {
    auto *texture = call->getArgOperand(1);
    auto *sampler = call->getArgOperand(2);
    auto *state = Word(sampler, 2);
    auto *maximum = Word(sampler, 3);
    auto *minimum = Word(sampler, 5);
    auto *resourceMinimum = Word(texture, 4);
    auto f = [&](double x) { return ConstantFP::get(b.getFloatTy(), x); };
    auto op = [&](OpCode code, Value *x) { return Call(b, code, b.getFloatTy(), {x}); };
    auto max = [&](Value *x, Value *y) { return Call(b, OpCode::FMax, b.getFloatTy(), {x, y}); };
    auto min = [&](Value *x, Value *y) { return Call(b, OpCode::FMin, b.getFloatTy(), {x, y}); };
    Value *lod = rawLOD;
    auto *clamped = call->getArgOperand(6);
    auto *last = b.CreateUIToFP(b.CreateSub(b.CreateExtractValue(dimensions, 3), b.getInt32(1)), b.getFloatTy());
    auto *limited =
        min(max(max(min(lod, b.CreateBitCast(maximum, b.getFloatTy())), b.CreateBitCast(minimum, b.getFloatTy())),
                b.CreateBitCast(resourceMinimum, b.getFloatTy())),
            last);
    lod = max(limited, f(0));
    auto *mipLinear = b.CreateICmpNE(b.CreateAnd(state, b.getInt32(1)), b.getInt32(0));
    lod = b.CreateSelect(mipLinear, lod, op(OpCode::Round_ni, b.CreateFAdd(lod, f(.5))));
    auto *empty = b.CreateFCmpOGT(b.CreateBitCast(resourceMinimum, b.getFloatTy()), last);
    lod = b.CreateSelect(empty, f(0), lod);
    lod = b.CreateSelect(clamped, lod, rawLOD);
    lod = b.CreateSelect(b.CreateICmpEQ(b.CreateExtractValue(dimensions, 0), b.getInt32(0)), f(0), lod);
    call->replaceAllUsesWith(lod);
    call->eraseFromParent();
  }

  void RewriteGradientBias(CallInst *call) {
    auto *bias = Word(call->getArgOperand(2), 4);
    IRBuilder<> b(call);
    auto *scale = Call(b, OpCode::Exp, b.getFloatTy(),
        {b.CreateBitCast(bias, b.getFloatTy())});
    // Multiplying both gradients by 2^bias shifts the computed LOD while
    // preserving anisotropy. Metal still performs the original native sample.
    for (unsigned i = 10; i < 16; ++i)
      if (!isa<UndefValue>(call->getArgOperand(i)))
        call->setArgOperand(i, b.CreateFMul(call->getArgOperand(i), scale));
  }

  void RewriteTextureLoad(CallInst *call) {
    auto *texture = call->getArgOperand(1);
    std::vector<ExtractValueInst*> statuses;
    for (auto *user : call->users())
      if (auto *extract = dyn_cast<ExtractValueInst>(user))
        if (extract->getNumIndices() == 1 && *extract->idx_begin() == 4 && !extract->use_empty())
          statuses.push_back(extract);
    std::set<Value*> seen;
    const auto requirements = bindingPolicy ?
        SamplingRequirements(dm, texture, policy, policyCount, seen) :
        (nativeTextures ? 0u : UINT32_MAX);
    if(isa<UndefValue>(call->getArgOperand(2))){
      if (statuses.empty()) return;
      IRBuilder<> b(call);seen.clear();auto kind=Kind(texture,dm,seen);
      ReplaceStatus(call,TextureResident(b,texture,b.getInt32(0),call->getArgOperand(3),call->getArgOperand(4),
          kind==ResourceKind::Texture2DArray?call->getArgOperand(5):b.getInt32(0)));
      return;
    }
    IRBuilder<> b(call);
    // Sparse residency and resource MinLOD are independent requirements.
    // A status-only rewrite must not alter the application's texture address.
    if (requirements & SCORPI_SAMPLING_RESOURCE_MIN_LOD) {
      auto *minimum = Word(texture,4);
      auto *clamp = b.CreateBitCast(minimum,b.getFloatTy());
      auto *dims = Call(b,OpCode::GetDimensions,b.getInt32Ty(),{texture,b.getInt32(0)});
      auto *last = b.CreateUIToFP(b.CreateSub(b.CreateExtractValue(dims,3),b.getInt32(1)),b.getFloatTy());
      auto *first = Call(b,OpCode::Round_ni,b.getFloatTy(),{clamp});
      auto *mip = b.CreateUIToFP(call->getArgOperand(2),b.getFloatTy());
      auto *valid = b.CreateAnd(b.CreateFCmpOLE(clamp,last),b.CreateFCmpOGE(mip,first));
      // Preserve the native out-of-bounds format defaults and SRV swizzle.
      Value *outside = b.getInt32(UINT32_MAX);
      if (!isa<UndefValue>(call->getArgOperand(6)))
        outside = b.CreateSub(outside,call->getArgOperand(6));
      call->setArgOperand(3,b.CreateSelect(valid,call->getArgOperand(3),outside));
    }
    // Do not generate page-table reads whose result the shader never consumes.
    if (statuses.empty()) return;
    seen.clear();auto kind=Kind(texture,dm,seen);
    Value *coord[3];for(unsigned i=0;i<3;++i){coord[i]=call->getArgOperand(3+i);if(isa<UndefValue>(coord[i]))coord[i]=b.getInt32(0);if(!isa<UndefValue>(call->getArgOperand(6+i)))coord[i]=b.CreateAdd(coord[i],call->getArgOperand(6+i));}
    auto *resident=TextureResident(b,texture,call->getArgOperand(2),coord[0],coord[1],kind==ResourceKind::Texture2DArray?coord[2]:b.getInt32(0));
    for(auto *extract:statuses){extract->replaceAllUsesWith(b.CreateZExt(resident,b.getInt32Ty()));extract->eraseFromParent();}
  }

  void RewriteCubePointSample(CallInst *call, bool mipLinear) {
    auto *texture = call->getArgOperand(1), *sampler = call->getArgOperand(2);
    auto *minimum = Word(sampler, 5);
    auto *maximum = Word(sampler, 3);
    auto *bias = Word(sampler, 4);
    auto *fn = call->getParent()->getParent();
    auto *point = PointSampler(fn);
    IRBuilder<> b(call);
    auto f = [&](double n) { return ConstantFP::get(b.getFloatTy(), n); };
    auto unary = [&](OpCode op, Value *v) { return Call(b, op, b.getFloatTy(), {v}); };
    auto min = [&](Value *a, Value *c) { return Call(b, OpCode::FMin, b.getFloatTy(), {a, c}); };
    auto max = [&](Value *a, Value *c) { return Call(b, OpCode::FMax, b.getFloatTy(), {a, c}); };

    auto dimensions = [&] {
      return Call(b, OpCode::GetDimensions, b.getInt32Ty(), {texture, b.getInt32(0)});
    };
    Value *d[3] = {call->getArgOperand(3), call->getArgOperand(4), call->getArgOperand(5)};
    const auto opcode = Opcode(call);
    Value *dims = nullptr;
    Value *lod = call->getArgOperand(10);
    if (Implicit(opcode)) {
      // Use the guest cube face's projected derivatives for implicit LOD.
      // Compute them before branching to repair the point sample direction.
      dims = dimensions();
      Value *gradient[2][3];
      for (unsigned axis = 0; axis < 3; ++axis) {
        gradient[0][axis] = unary(OpCode::DerivCoarseX, d[axis]);
        gradient[1][axis] = unary(OpCode::DerivCoarseY, d[axis]);
      }
      Value *length[2] = {f(0), f(0)};
      CubeFootprint(b, d, gradient, b.CreateExtractValue(dims, 0), length);
      auto *squared = max(max(length[0], length[1]), f(1e-30));
      lod = b.CreateFMul(unary(OpCode::Log, squared), f(.5));
      if (opcode == OpCode::SampleBias) lod = b.CreateFAdd(lod, call->getArgOperand(10));
    }
    lod = b.CreateFAdd(lod, b.CreateBitCast(bias, b.getFloatTy()));
    lod = max(min(lod, b.CreateBitCast(maximum, b.getFloatTy())), b.CreateBitCast(minimum, b.getFloatTy()));
    // The integer mip read clamps to the texture's last level. Limit the
    // arithmetic before conversion even for very large explicit LOD inputs.
    lod = min(max(lod, f(0)), f(32));
    lod = b.CreateFMul(unary(OpCode::Round_ne, b.CreateFMul(lod, f(65536))), f(1.0 / 65536));
    auto lastMip = [&](Value *dims) {
      auto *levels = b.CreateExtractValue(dims, 3);
      return b.CreateSelect(b.CreateICmpUGT(levels, b.getInt32(0)),
                            b.CreateSub(levels, b.getInt32(1)), b.getInt32(0));
    };
    Value *last = dims ? lastMip(dims) : nullptr;
    Value *mip[2]{};
    Value *weight = nullptr;
    if (mipLinear) {
      if (!dims) {
        dims = dimensions();
        last = lastMip(dims);
      }
      lod = min(lod, b.CreateUIToFP(last, b.getFloatTy()));
      mip[0] = unary(OpCode::Round_ni, lod);
      mip[1] = b.CreateFAdd(mip[0], f(1));
      weight = b.CreateFSub(lod, mip[0]);
    } else {
      mip[0] = unary(OpCode::Round_ni, b.CreateFAdd(lod, f(.5)));
    }
    if (Implicit(opcode)) {
      std::vector<Value *> operands;
      operands.reserve(10);
      for (unsigned i = 1; i < 10; ++i) operands.push_back(call->getArgOperand(i));
      operands.push_back(mip[0]);
      auto *explicitSample = Call(b, OpCode::SampleLevel, b.getFloatTy(), std::move(operands));
      call->replaceAllUsesWith(explicitSample);
      call->eraseFromParent();
      call = explicitSample;
      b.SetInsertPoint(call);
    }
    auto *ax = unary(OpCode::FAbs, d[0]), *ay = unary(OpCode::FAbs, d[1]), *az = unary(OpCode::FAbs, d[2]);
    auto *major = max(ax, max(ay, az));
    auto *z = b.CreateFCmpOEQ(az, major);
    auto *y = b.CreateFCmpOEQ(ay, major);
    auto *x = b.CreateFCmpOEQ(ax, major);
    auto *tie = b.CreateOr(b.CreateAnd(x, b.CreateOr(y, z)), b.CreateAnd(y, z));
    auto *finite = b.CreateAnd(b.CreateFCmpOGT(major, f(0)),
                              b.CreateFCmpOLT(major, ConstantFP::getInfinity(b.getFloatTy())));

    auto *initial = call->getParent();
    auto *joined = initial->splitBasicBlock(call, "scorpi.cube.point.sample");
    auto *center = BasicBlock::Create(call->getContext(), "scorpi.cube.point.center", fn, joined);
    initial->getTerminator()->eraseFromParent();
    b.SetInsertPoint(initial);
    b.CreateCondBr(b.CreateAnd(tie, finite), center, joined);
    b.SetInsertPoint(center);
    if (!dims) {
      dims = dimensions();
      last = lastMip(dims);
    }
    auto *width = b.CreateExtractValue(dims, 0);
    // A tie selects Z or Y in D3D. Reconstruct the exact center on that
    // face so hardware coordinate rounding cannot cross either seam.
    auto *face = b.CreateSelect(z, d[2], d[1]);
    auto *sign = b.CreateSelect(b.CreateFCmpOLT(face, f(0)), f(-1), f(1));
    auto *s = b.CreateSelect(z, b.CreateFMul(sign, d[0]), d[0]);
    auto *t = b.CreateSelect(z, b.CreateFNeg(d[1]), b.CreateFMul(sign, d[2]));
    const unsigned mipCount = mipLinear ? 2 : 1;
    Value *coordinates[2][3]{};
    for (unsigned i = 0; i < mipCount; ++i) {
      auto *requested = b.CreateFPToUI(mip[i], b.getInt32Ty());
      auto *shift = b.CreateSelect(b.CreateICmpULT(last, requested), last, requested);
      shift = b.CreateSelect(b.CreateICmpULT(shift, b.getInt32(32)), shift, b.getInt32(31));
      auto *n = max(b.CreateUIToFP(b.CreateLShr(width, shift), b.getFloatTy()), f(1));
      auto coordinate = [&](Value *v) {
        auto *scaled = b.CreateFMul(b.CreateFAdd(b.CreateFDiv(v, major), f(1)), b.CreateFMul(n, f(.5)));
        auto *index = min(max(unary(OpCode::Round_ni, scaled), f(0)), b.CreateFSub(n, f(1)));
        return b.CreateFSub(b.CreateFMul(b.CreateFAdd(index, f(.5)), b.CreateFDiv(f(2), n)), f(1));
      };
      auto *u = coordinate(s);
      auto *v = coordinate(t);
      coordinates[i][0] = b.CreateSelect(z, b.CreateFMul(sign, u), u);
      coordinates[i][1] = b.CreateSelect(z, b.CreateFNeg(v), sign);
      coordinates[i][2] = b.CreateSelect(z, sign, b.CreateFMul(sign, v));
    }
    b.CreateBr(joined);
    for (unsigned i = 0; i < mipCount; ++i) {
      for (unsigned axis = 0; axis < 3; ++axis) {
        auto *coord = PHINode::Create(b.getFloatTy(), 2, "scorpi.cube.point.coord", call);
        coord->addIncoming(d[axis], initial);
        coord->addIncoming(coordinates[i][axis], center);
        coordinates[i][axis] = coord;
      }
    }
    for (unsigned axis = 0; axis < 3; ++axis) call->setArgOperand(3 + axis, coordinates[0][axis]);
    call->setArgOperand(2, point);
    call->setArgOperand(10, mip[0]);
    if (!mipLinear) return;

    // Blend at D3D's LOD precision using native point reads at each exact
    // level. Skip the second fetch when its weight is zero.
    std::vector<User *> originalUsers(call->user_begin(), call->user_end());
    auto *after = joined->splitBasicBlock(call->getNextNode(), "scorpi.cube.point.end");
    auto *second = BasicBlock::Create(call->getContext(), "scorpi.cube.point.next", fn, after);
    joined->getTerminator()->eraseFromParent();
    b.SetInsertPoint(joined);
    b.CreateCondBr(b.CreateFCmpOGT(weight, f(0)), second, after);
    b.SetInsertPoint(second);
    auto *next = cast<CallInst>(call->clone());
    b.Insert(next);
    for (unsigned axis = 0; axis < 3; ++axis) next->setArgOperand(3 + axis, coordinates[1][axis]);
    next->setArgOperand(10, mip[1]);
    auto *firstWeight = b.CreateFSub(f(1), weight);
    Value *blended = call;
    for (unsigned c = 0; c < 4; ++c) {
      auto *first = b.CreateFMul(b.CreateExtractValue(call, c), firstWeight);
      auto *other = b.CreateFMul(b.CreateExtractValue(next, c), weight);
      blended = b.CreateInsertValue(blended, b.CreateFAdd(first, other), c);
    }
    b.CreateBr(after);
    auto *result = PHINode::Create(call->getType(), 2, "scorpi.cube.point.result", &*after->begin());
    result->addIncoming(call, joined);
    result->addIncoming(blended, second);
    for (auto *user : originalUsers) user->replaceUsesOfWith(call, result);
  }

  void RewriteCubeSample(CallInst *call, ResourceKind kind, uint32_t mipZeroFilter) {
    std::set<Value *> seen;
    const bool minmaxFiltering = bindingPolicy ?
        (SamplingRequirements(dm, call->getArgOperand(2), policy, policyCount, seen) & SCORPI_SAMPLING_REDUCTION) != 0 : this->minmaxFiltering;
    std::vector<User*> originalUsers(call->user_begin(),call->user_end());
    const auto opcode=Opcode(call);
    const bool implicit=Implicit(opcode),gather=Gather(opcode),comparison=Comparison(opcode);
    const bool mipZero = mipZeroFilter != 0;
    const bool pointAtMipZero = mipZeroFilter == SCORPI_SAMPLING_CUBE_COMPARE_MIP0_POINT;
    // Keep the exact gradient and comparison paths. Resource and sampler
    // fallbacks use their original cube footprint without a second mip selection.
    const bool seams = !gather && (opcode == OpCode::SampleGrad || comparison) &&
        call->getType()->getStructElementType(0)->isFloatTy();
    auto *texture=call->getArgOperand(1),*sampler=call->getArgOperand(2);
    auto *state=Word(sampler,2);
    auto *minimum=mipZero ? nullptr : Word(sampler,5);
    auto *maximum=mipZero ? nullptr : Word(sampler,3);
    auto *bias=mipZero ? nullptr : Word(sampler,4);
    auto *resourceMinimum=mipZero ? ConstantInt::get(Type::getInt32Ty(call->getContext()),0) : Word(texture,4);
    auto *mapping=mipZero ? nullptr : Word(texture,5);
    // Cube sampling needs D3D's face and mip rules as well as sparse
    // residency and explicit LOD clamps.
    const bool comparisonSample = opcode == OpCode::SampleCmp || opcode == OpCode::SampleCmpLevelZero;
    const bool preciseClamp = NeedsClampPrecision(call);
    const bool nativeColor = !seams && !preciseClamp && !comparisonSample && !minmaxFiltering && isa<ConstantInt>(resourceMinimum) && cast<ConstantInt>(resourceMinimum)->isZero();
    auto *low=Word(texture,2),*high=Word(texture,3);
    auto *fn=call->getParent()->getParent();auto *point=PointSampler(fn);
    auto *footprintAnchor=call->getPrevNode();
    IRBuilder<> b(call);
    auto f=[&](double n){return ConstantFP::get(b.getFloatTy(),n);};
    auto unary=[&](OpCode op,Value *v){return Call(b,op,b.getFloatTy(),{v});};
    auto min=[&](Value *a,Value *z){return Call(b,OpCode::FMin,b.getFloatTy(),{a,z});};
    auto max=[&](Value *a,Value *z){return Call(b,OpCode::FMax,b.getFloatTy(),{a,z});};
    // Face basis: normal, horizontal and vertical, in D3D's +X,-X,+Y,-Y,+Z,-Z order.
    const int basis[6][3][3]={{{1,0,0},{0,0,-1},{0,-1,0}},{{-1,0,0},{0,0,1},{0,-1,0}},
      {{0,1,0},{1,0,0},{0,0,1}},{{0,-1,0},{1,0,0},{0,0,-1}},
      {{0,0,1},{1,0,0},{0,-1,0}},{{0,0,-1},{-1,0,0},{0,-1,0}}};
    auto basisValue=[&](Value *face,unsigned vector,unsigned axis)->Value*{
      Value *v=f(basis[5][vector][axis]);for(int i=4;i>=0;--i)v=b.CreateSelect(b.CreateICmpEQ(face,b.getInt32(i)),f(basis[i][vector][axis]),v);return v;
    };
    auto faceOf=[&](Value **d)->Value*{
      Value *ax=unary(OpCode::FAbs,d[0]),*ay=unary(OpCode::FAbs,d[1]),*az=unary(OpCode::FAbs,d[2]);
      auto *z=b.CreateAnd(b.CreateFCmpOGE(az,ax),b.CreateFCmpOGE(az,ay));auto *y=b.CreateFCmpOGE(ay,ax);
      auto *axis=b.CreateSelect(z,b.getInt32(2),b.CreateSelect(y,b.getInt32(1),b.getInt32(0)));
      auto *major=b.CreateSelect(z,d[2],b.CreateSelect(y,d[1],d[0]));
      return b.CreateAdd(b.CreateMul(axis,b.getInt32(2)),b.CreateZExt(b.CreateFCmpOLT(major,f(0)),b.getInt32Ty()));
    };
    auto dot=[&](Value *face,unsigned vector,Value **d)->Value*{
      Value *v=f(0);for(unsigned a=0;a<3;++a)v=b.CreateFAdd(v,b.CreateFMul(basisValue(face,vector,a),d[a]));return v;
    };
    auto direction=[&](Value *face,Value *s,Value *t,Value **d){for(unsigned a=0;a<3;++a)d[a]=b.CreateFAdd(basisValue(face,0,a),b.CreateFAdd(b.CreateFMul(s,basisValue(face,1,a)),b.CreateFMul(t,basisValue(face,2,a))));};
    Value *d[3]={call->getArgOperand(3),call->getArgOperand(4),call->getArgOperand(5)};
    auto *face=faceOf(d);auto *ma=max(dot(face,0,d),f(1e-20));auto *sc=dot(face,1,d),*tc=dot(face,2,d);
    Value *uv[2]={b.CreateFMul(b.CreateFAdd(b.CreateFDiv(sc,ma),f(1)),f(.5)),b.CreateFMul(b.CreateFAdd(b.CreateFDiv(tc,ma),f(1)),f(.5))};
    auto *dims=Call(b,OpCode::GetDimensions,b.getInt32Ty(),{texture,b.getInt32(0)});
    Value *lod=(gather||comparison)?f(0):call->getArgOperand(10);
    if(!mipZero && (opcode==OpCode::SampleGrad || implicit)){
      Value *length[2];auto *scale=b.CreateFMul(b.CreateUIToFP(b.CreateExtractValue(dims,0),b.getFloatTy()),f(.5));
      for(unsigned axis=0;axis<2;++axis){
        Value *g[3];for(unsigned c=0;c<3;++c)g[c]=implicit?static_cast<Value*>(unary(axis?OpCode::DerivCoarseY:OpCode::DerivCoarseX,d[c])):call->getArgOperand(10+axis*3+c);
        auto *dm=dot(face,0,g);Value *grad[2];Value *numerators[2]={sc,tc};
        for(unsigned c=0;c<2;++c)grad[c]=b.CreateFMul(b.CreateFDiv(b.CreateFSub(b.CreateFMul(dot(face,c+1,g),ma),b.CreateFMul(numerators[c],dm)),b.CreateFMul(ma,ma)),scale);
        length[axis]=b.CreateFAdd(b.CreateFMul(grad[0],grad[0]),b.CreateFMul(grad[1],grad[1]));
      }
      // Cube anisotropy may use trilinear quality (D3D functional spec 7.18.11).
      lod=b.CreateFMul(unary(OpCode::Log,max(max(length[0],length[1]),f(1e-30))),f(.5));
      if(opcode==OpCode::SampleBias)lod=b.CreateFAdd(lod,call->getArgOperand(10));
    }
    const auto footprint=FootprintInstructions(footprintAnchor,call);
    auto *before=call->getParent();auto *after=before->splitBasicBlock(call->getNextNode(),"scorpi.cube.end");
    auto *normal=BasicBlock::Create(call->getContext(),"scorpi.cube.native",fn,after);
    auto *reduce=BasicBlock::Create(call->getContext(),"scorpi.cube.reduce",fn,after);
    auto *present=BasicBlock::Create(call->getContext(),"scorpi.cube.present",fn,after);
    auto *missing=BasicBlock::Create(call->getContext(),"scorpi.cube.null",fn,after);
    before->getTerminator()->eraseFromParent();
    if(!implicit&&!gather&&!nativeColor){call->removeFromParent();normal->getInstList().push_back(call);}
    b.SetInsertPoint(before);b.CreateCondBr(b.CreateICmpNE(b.CreateOr(low,high),b.getInt32(0)),present,missing);
    b.SetInsertPoint(missing);b.CreateBr(after);
    b.SetInsertPoint(normal);b.CreateBr(after);
    b.SetInsertPoint(present);
    Value *ordinary=(!minmaxFiltering||comparison||gather)?b.getTrue():b.CreateICmpEQ(b.CreateAnd(state,b.getInt32(0x180)),b.getInt32(0));
    auto *resMin=b.CreateBitCast(resourceMinimum,b.getFloatTy());Value *accessMin=resMin;
    if(ClampOperand(opcode)){unsigned at=opcode==OpCode::SampleGrad?16:(opcode==OpCode::SampleBias||opcode==OpCode::SampleCmp)?11:10;if(!isa<UndefValue>(call->getArgOperand(at)))accessMin=max(accessMin,call->getArgOperand(at));}
    auto *viewDims=pointAtMipZero ? nullptr : Call(b,OpCode::GetDimensions,b.getInt32Ty(),{texture,b.getInt32(0)});
    auto *last=mipZero ? f(0) : b.CreateUIToFP(b.CreateSub(b.CreateExtractValue(viewDims,3),b.getInt32(1)),b.getFloatTy());
    auto *empty=mipZero ? b.getFalse() : b.CreateFCmpOGT(accessMin,last);
    if(gather)empty=b.CreateOr(empty,b.CreateFCmpOGE(accessMin,f(1)));
    Value *precision = b.getFalse();
    if (preciseClamp) { auto *scaled=b.CreateFMul(accessMin,f(16)); precision=b.CreateAnd(b.CreateFCmpOGT(accessMin,f(0)),b.CreateFCmpONE(scaled,unary(OpCode::Round_ni,scaled))); }
    auto *otherFallback=mipZero ? b.getFalse() : b.CreateOr(precision,b.CreateOr(b.CreateAnd(ordinary,b.CreateOr(b.CreateFCmpOGT(resMin,f(0)),b.CreateICmpNE(Word(texture,0),b.getInt32(0)))),minmaxFiltering?b.CreateICmpNE(b.CreateAnd(state,b.getInt32(0x100)),b.getInt32(0)):b.getFalse()));
    if(!mipZero&&seams&&comparison){
      auto *modes=b.CreateAnd(state,b.getInt32(0x14));
      auto *mixed=b.CreateOr(b.CreateICmpEQ(modes,b.getInt32(4)),b.CreateICmpEQ(modes,b.getInt32(16)));
      otherFallback=b.CreateOr(otherFallback,b.CreateOr(mixed,b.CreateOr(b.CreateICmpNE(bias,b.getInt32(0)),b.CreateICmpUGT(b.CreateExtractValue(viewDims,3),b.getInt32(1)))));
    }
    Value *tie=b.getFalse();
    auto *calculate=reduce;
    if(seams){
      // Metal's cube face tie order differs from D3D's Z/Y/X order. Its
      // linear edge/corner rules also depend on guest addressing modes.
      // Single-mip point interiors skip projection/LOD work; linear interiors retain
      // native filtering after checking their widest contributing footprint.
      auto *ax=unary(OpCode::FAbs,d[0]),*ay=unary(OpCode::FAbs,d[1]),*az=unary(OpCode::FAbs,d[2]);
      auto *major=max(ax,max(ay,az));
      auto *x=b.CreateFCmpOEQ(ax,major),*y=b.CreateFCmpOEQ(ay,major),*z=b.CreateFCmpOEQ(az,major);
      tie=b.CreateOr(b.CreateAnd(x,b.CreateOr(y,z)),b.CreateAnd(y,z));
      calculate=BasicBlock::Create(call->getContext(),"scorpi.cube.footprint",fn,reduce);
      if (pointAtMipZero) b.CreateCondBr(tie,calculate,normal);
      else if (mipZero) {
        // A bilinear footprint fits when the next-largest component projects
        // at least half a texel inside the face. Leave a small rounding margin
        // and defer face projection until an edge actually needs correction.
        auto *minor=max(min(ax,ay),min(max(ax,ay),az));
        auto *width=b.CreateUIToFP(b.CreateExtractValue(viewDims,0),b.getFloatTy());
        auto *margin=b.CreateFMul(major,b.CreateFDiv(f(1.000244140625),width));
        auto *interior=b.CreateFCmpOGT(b.CreateFSub(major,minor),margin);
        b.CreateCondBr(interior,normal,calculate);
      } else {
        auto *mayLinear=b.CreateICmpNE(b.CreateAnd(state,b.getInt32(0x14)),b.getInt32(0));
        auto *mipChain=b.CreateICmpUGT(b.CreateExtractValue(viewDims,3),b.getInt32(1));
        b.CreateCondBr(b.CreateOr(otherFallback,b.CreateOr(mipChain,b.CreateOr(mayLinear,tie))),calculate,normal);
      }
    }else b.CreateCondBr(otherFallback,calculate,normal);
    SinkFootprint(footprint,calculate);
    b.SetInsertPoint(calculate);
    if (!mipZero) {
      lod=b.CreateFAdd(lod,b.CreateBitCast(bias,b.getFloatTy()));
      lod=max(max(min(lod,b.CreateBitCast(maximum,b.getFloatTy())),b.CreateBitCast(minimum,b.getFloatTy())),accessMin);
      // D3D samples with fixed-point LOD precision (at least 8 fraction bits).
      // Use 16 bits so derivative noise cannot flip exact filter/mip boundaries.
      lod=b.CreateFMul(unary(OpCode::Round_ne,b.CreateFMul(lod,f(65536))),f(1.0/65536));
    }
    auto *filterLod=lod;
    lod=min(max(lod,f(0)),last);
    if(gather)lod=f(0);
    Value *mipLinear=gather?b.getFalse():b.CreateICmpNE(b.CreateAnd(state,b.getInt32(1)),b.getInt32(0));
    Value *linear=mipZero ? b.getInt1(!pointAtMipZero) : gather?b.getTrue():b.CreateICmpNE(b.CreateAnd(state,b.CreateSelect(b.CreateFCmpOGT(filterLod,f(0)),b.getInt32(16),b.getInt32(4))),b.getInt32(0));
    auto *isMin=b.CreateICmpEQ(b.CreateAnd(state,b.getInt32(0x180)),b.getInt32(0x100));
    auto *base=unary(OpCode::Round_ni,lod);auto *mf=b.CreateSelect(mipLinear,b.CreateFSub(lod,base),f(0));
    Value *mip0=mipZero?b.getInt32(0):b.CreateFPToUI(b.CreateSelect(mipLinear,base,unary(OpCode::Round_ni,b.CreateFAdd(lod,f(.5)))),b.getInt32Ty());
    if (mipZero) mf=f(0);
    auto *more=b.CreateFCmpOGT(mf,f(0));
    if(mipZero){
      b.CreateBr(reduce);
      b.SetInsertPoint(reduce);
    }else if(seams){
      auto *coarse=b.CreateAdd(mip0,b.CreateZExt(more,b.getInt32Ty()));
      auto *size=Call(b,OpCode::GetDimensions,b.getInt32Ty(),{texture,coarse});
      auto *n=b.CreateUIToFP(b.CreateExtractValue(size,0),b.getFloatTy());
      Value *edge=b.getFalse();
      for(unsigned a=0;a<2;++a){auto *u=b.CreateFMul(uv[a],n);edge=b.CreateOr(edge,b.CreateOr(b.CreateFCmpOLT(u,f(.5)),b.CreateFCmpOGT(u,b.CreateFSub(n,f(.5)))));}
      auto *adapt=b.CreateOr(b.CreateAnd(linear,edge),b.CreateAnd(b.CreateNot(linear),tie));
      if(!comparison){
        // Integer native reads must not be moved back between mip levels by
        // sampler clamps. Mixed min/mag modes also require the footprint
        // path when minification fetches image 0 (native level 0 uses mag).
        auto *first=b.CreateUIToFP(mip0,b.getFloatTy()),*lastImage=b.CreateUIToFP(coarse,b.getFloatTy());
        auto *bounded=b.CreateAnd(b.CreateFCmpOLE(b.CreateBitCast(minimum,b.getFloatTy()),first),b.CreateFCmpOGE(b.CreateBitCast(maximum,b.getFloatTy()),lastImage));
        auto *modes=b.CreateAnd(state,b.getInt32(0x14));
        auto *mixed=b.CreateOr(b.CreateICmpEQ(modes,b.getInt32(4)),b.CreateICmpEQ(modes,b.getInt32(16)));
        auto *image0=b.CreateAnd(mixed,b.CreateAnd(b.CreateFCmpOGT(filterLod,f(0)),b.CreateICmpEQ(mip0,b.getInt32(0))));
        adapt=b.CreateOr(adapt,b.CreateOr(b.CreateNot(bounded),image0));
      }
      b.CreateCondBr(b.CreateOr(otherFallback,adapt),reduce,normal);
      b.SetInsertPoint(reduce);
    }
    auto *element=call->getType()->getStructElementType(0);
    auto combine=[&](Value *a,Value *z)->Value*{return b.CreateSelect(isMin,Call(b,OpCode::FMin,element,{a,z}),Call(b,OpCode::FMax,element,{a,z}));};
    Value *result=UndefValue::get(call->getType());
    for(unsigned m=0;m<(gather||mipZero?1u:2u);++m){
      auto *level=m?b.CreateAdd(mip0,b.CreateZExt(more,b.getInt32Ty())):mip0;
      auto *size=mipZero ? dims : Call(b,OpCode::GetDimensions,b.getInt32Ty(),{texture,level});auto *n=b.CreateUIToFP(b.CreateExtractValue(size,0),b.getFloatTy());
      Value *start[2],*fraction[2];for(unsigned a=0;a<2;++a){auto *coord=b.CreateFSub(b.CreateFMul(uv[a],n),b.CreateSelect(linear,f(.5),f(0)));start[a]=unary(OpCode::Round_ni,coord);fraction[a]=b.CreateSelect(linear,b.CreateFSub(coord,start[a]),f(0));
        // Point sampling clamps to the selected primary face. Only linear
        // footprints spill into adjacent faces.
        start[a]=b.CreateSelect(linear,start[a],min(max(start[a],f(0)),b.CreateFSub(n,f(1))));}
      // Read exact texel centers through a private point sampler. Guest
      // addressing, mip bias and clamps must not be applied a second time.
      auto sample=[&](Value *sampleFace,Value **dir)->Value*{
        auto *denom=max(dot(sampleFace,0,dir),f(1e-20));Value *st[2],*indices[2];
        for(unsigned a=0;a<2;++a){auto *coord=b.CreateFMul(b.CreateFAdd(b.CreateFDiv(dot(sampleFace,a+1,dir),denom),f(1)),b.CreateFMul(n,f(.5)));
          auto *index=min(max(unary(OpCode::Round_ni,coord),f(0)),b.CreateFSub(n,f(1)));if(!mipZero)indices[a]=b.CreateFPToUI(index,b.getInt32Ty());st[a]=b.CreateFSub(b.CreateFDiv(b.CreateFMul(b.CreateFAdd(index,f(.5)),f(2)),n),f(1));}
        Value *center[3];direction(sampleFace,st[0],st[1],center);
        Value *layer=kind==ResourceKind::TextureCubeArray?call->getArgOperand(6):UndefValue::get(b.getFloatTy());
        Value *value=(gather||nativeColor)?static_cast<Value*>(UndefValue::get(call->getType())):Call(b,OpCode::SampleLevel,element,{texture,point,center[0],center[1],center[2],layer,
          UndefValue::get(b.getInt32Ty()),UndefValue::get(b.getInt32Ty()),UndefValue::get(b.getInt32Ty()),b.CreateUIToFP(level,b.getFloatTy())});
        if (mipZero) return b.CreateInsertValue(value,b.getInt32(1),4);
        Value *slice=sampleFace;
        if(kind==ResourceKind::TextureCubeArray){auto *lastCube=b.CreateUIToFP(b.CreateSub(b.CreateExtractValue(dims,2),b.getInt32(1)),b.getFloatTy());auto *cube=b.CreateFPToUI(min(max(unary(OpCode::Round_ne,layer),f(0)),lastCube),b.getInt32Ty());slice=b.CreateAdd(slice,b.CreateMul(cube,b.getInt32(6)));}
        return b.CreateInsertValue(value,b.CreateZExt(TextureResident(b,texture,level,indices[0],indices[1],slice),b.getInt32Ty()),4);
      };
      if (pointAtMipZero) {
        auto *selected = sample(face,d);
        auto *depth = b.CreateExtractValue(selected,0);
        auto *compared = Compare(b,state,call->getArgOperand(10),depth);
        for (unsigned c=0;c<4;++c) result=b.CreateInsertValue(result,compared,c);
        result=b.CreateInsertValue(result,b.CreateExtractValue(selected,4),4);
      } else {
        SampleTapLoop taps(b,result,4,after);
        auto *tap=taps.index;
        Value *index[2],*outside[2],*st[2],*sign[2];Value *weight=m?static_cast<Value*>(mf):b.CreateFSub(f(1),mf);
        for(unsigned a=0;a<2;++a){auto *highTap=b.CreateICmpNE(b.CreateAnd(tap,b.getInt32(1u<<a)),b.getInt32(0));index[a]=b.CreateFAdd(start[a],b.CreateSelect(highTap,f(1),f(0)));outside[a]=b.CreateOr(b.CreateFCmpOLT(index[a],f(0)),b.CreateFCmpOGE(index[a],n));
          sign[a]=b.CreateSelect(b.CreateFCmpOLT(index[a],f(0)),f(-1),f(1));
          st[a]=b.CreateSelect(outside[a],sign[a],b.CreateFSub(b.CreateFDiv(b.CreateFMul(b.CreateFAdd(index[a],f(.5)),f(2)),n),f(1)));
          weight=b.CreateFMul(weight,b.CreateSelect(highTap,fraction[a],b.CreateFSub(f(1),fraction[a])));}
        Value *active=gather?b.getTrue():b.CreateFCmpOGT(weight,f(0));auto *corner=b.CreateAnd(outside[0],outside[1]);
        Value *edge[3],*nx[3],*ny[3];direction(face,st[0],st[1],edge);
        for(unsigned a=0;a<3;++a){nx[a]=b.CreateFMul(sign[0],basisValue(face,1,a));ny[a]=b.CreateFMul(sign[1],basisValue(face,2,a));}
        auto *fx=faceOf(nx),*fy=faceOf(ny);auto *selected=b.CreateSelect(corner,face,b.CreateSelect(outside[0],fx,b.CreateSelect(outside[1],fy,face)));
        auto *v=sample(selected,edge);
        if (mipZero) {
          auto compareDepth = [&](Value *depth) { return Compare(b,state,call->getArgOperand(10),b.CreateExtractValue(depth,0)); };
          auto *value=compareDepth(v);
          auto *nonCorner=b.GetInsertBlock();
          auto *cornerBlock=BasicBlock::Create(call->getContext(),"scorpi.cube.corner",fn,after);
          auto *weightedBlock=BasicBlock::Create(call->getContext(),"scorpi.cube.weight",fn,after);
          b.CreateCondBr(corner,cornerBlock,weightedBlock);
          b.SetInsertPoint(cornerBlock);
          auto *x=compareDepth(sample(fx,edge)),*y=compareDepth(sample(fy,edge));
          auto *average=b.CreateFDiv(b.CreateFAdd(value,b.CreateFAdd(x,y)),f(3));
          b.CreateBr(weightedBlock);
          b.SetInsertPoint(weightedBlock);
          auto *texel=b.CreatePHI(b.getFloatTy(),2);
          texel->addIncoming(value,nonCorner);
          texel->addIncoming(average,cornerBlock);
          auto *weighted=b.CreateFMul(texel,weight);
          auto *previous=b.CreateExtractValue(result,0);
          auto *sum=b.CreateFAdd(previous,weighted);
          auto *updated=b.CreateSelect(active,sum,previous);
          updated=b.CreateSelect(b.CreateICmpEQ(tap,b.getInt32(0)),weighted,updated);
          result=b.CreateInsertValue(result,updated,0);
          taps.End(b,result);
          auto *compared=b.CreateExtractValue(result,0);
          for (unsigned c=1;c<4;++c) result=b.CreateInsertValue(result,compared,c);
          result=b.CreateInsertValue(result,b.getInt32(1),4);
          continue;
        }
        auto *x=sample(fx,edge),*y=sample(fy,edge);
        for(unsigned c=0;c<4;++c){
          if(gather||nativeColor){result=b.CreateInsertValue(result,b.CreateExtractValue(call,c),c);continue;}
          Value *value=b.CreateExtractValue(v,c),*xc=b.CreateExtractValue(x,c),*yc=b.CreateExtractValue(y,c);
          if(comparison){value=Compare(b,state,call->getArgOperand(10),b.CreateExtractValue(v,0));xc=Compare(b,state,call->getArgOperand(10),b.CreateExtractValue(x,0));yc=Compare(b,state,call->getArgOperand(10),b.CreateExtractValue(y,0));}
          auto *cornerValue=b.CreateSelect(ordinary,b.CreateFDiv(b.CreateFAdd(value,b.CreateFAdd(xc,yc)),f(3)),combine(value,combine(xc,yc)));
          value=b.CreateSelect(corner,cornerValue,value);
          auto *weighted=b.CreateFMul(value,weight);
          auto *first=b.CreateSelect(ordinary,weighted,value);
          auto *old=b.CreateExtractValue(result,c);value=b.CreateSelect(active,b.CreateSelect(ordinary,b.CreateFAdd(old,weighted),combine(old,value)),old);
          if(!m)value=b.CreateSelect(b.CreateICmpEQ(tap,b.getInt32(0)),first,value);
          result=b.CreateInsertValue(result,value,c);
        }
        auto *resident=b.CreateAnd(b.CreateExtractValue(v,4),b.CreateSelect(corner,b.CreateAnd(b.CreateExtractValue(x,4),b.CreateExtractValue(y,4)),b.getInt32(1)));
        auto *old=b.CreateExtractValue(result,4);
        result=b.CreateInsertValue(result,b.CreateAnd(old,b.CreateSelect(active,resident,b.getInt32(1))),4);
        taps.End(b,result);
      }
    }
    auto emptyValue = [&](IRBuilder<> &builder, unsigned component) -> Value * {
      if(gather)component=cast<ConstantInt>(call->getArgOperand(9))->getZExtValue();
      auto *selector = builder.CreateAnd(builder.CreateLShr(mapping,builder.getInt32(component*3)),builder.getInt32(7));
      Value *one = element->isIntegerTy() ? static_cast<Value *>(ConstantInt::get(element,1)) : ConstantFP::get(element,1);
      auto *value = builder.CreateSelect(builder.CreateICmpEQ(selector,builder.getInt32(5)),one,Constant::getNullValue(element));
      return comparison ? Compare(builder,state,call->getArgOperand(10),value) : value;
    };
    if (!mipZero) {
      Value *emptyComparison = comparison ? emptyValue(b,0) : nullptr;
      for(unsigned c=0;c<4;++c){auto *defaultValue=comparison?emptyComparison:emptyValue(b,c);result=b.CreateInsertValue(result,b.CreateSelect(empty,defaultValue,b.CreateExtractValue(result,c)),c);}
    }
    auto *reducedExit=b.GetInsertBlock();
    b.CreateBr(after);
    b.SetInsertPoint(reducedExit->getTerminator());
    IRBuilder<> normalResult(normal->getTerminator()),merged(&*after->begin());Value *assembled=UndefValue::get(call->getType());
    Value *native=call;auto *nativeExit=normal;
    if(seams&&!comparison){
      // Native cube gradients and fractional LOD precision differ from D3D.
      // Keep each interior mip's filtering in the texture unit and blend the
      // two integer levels ourselves. Point/whole-LOD reads issue one sample.
      auto phi=[&](Value *value,Value *fast,const char *name){auto *p=PHINode::Create(value->getType(),2,name,&normal->front());p->addIncoming(fast,present);p->addIncoming(value,calculate);return p;};
      auto *level=phi(mip0,b.getInt32(0),"scorpi.cube.native.level");
      auto *fraction=phi(mf,f(0),"scorpi.cube.native.fraction");
      auto *next=phi(more,b.getFalse(),"scorpi.cube.native.more");
      // LOD selection already included sampler bias. Cancel the bias that
      // the native SampleLevel lowering applies to these integer mip reads.
      auto sample=[&](IRBuilder<> &builder,Value *image){return Call(builder,OpCode::SampleLevel,b.getFloatTy(),
          {texture,sampler,d[0],d[1],d[2],kind==ResourceKind::TextureCubeArray?call->getArgOperand(6):UndefValue::get(b.getFloatTy()),
           UndefValue::get(b.getInt32Ty()),UndefValue::get(b.getInt32Ty()),UndefValue::get(b.getInt32Ty()),builder.CreateFSub(builder.CreateUIToFP(image,b.getFloatTy()),builder.CreateBitCast(bias,b.getFloatTy()))});};
      auto *first=sample(normalResult,level);
      auto *second=BasicBlock::Create(call->getContext(),"scorpi.cube.native.mip1",fn,after);
      nativeExit=BasicBlock::Create(call->getContext(),"scorpi.cube.native.filtered",fn,after);
      normal->getTerminator()->eraseFromParent();IRBuilder<> start(normal);start.CreateCondBr(next,second,nativeExit);
      normalResult.SetInsertPoint(normal->getTerminator());
      IRBuilder<> blend(second);auto *last=sample(blend,blend.CreateAdd(level,blend.getInt32(1)));
      Value *values[4];for(unsigned c=0;c<4;++c)values[c]=blend.CreateFAdd(blend.CreateFMul(blend.CreateExtractValue(first,c),blend.CreateFSub(f(1),fraction)),blend.CreateFMul(blend.CreateExtractValue(last,c),fraction));
      blend.CreateBr(nativeExit);IRBuilder<> joined(nativeExit);PHINode *components[4];
      for(unsigned c=0;c<4;++c){components[c]=joined.CreatePHI(b.getFloatTy(),2);components[c]->addIncoming(normalResult.CreateExtractValue(first,c),normal);components[c]->addIncoming(values[c],second);}
      native=UndefValue::get(call->getType());for(unsigned c=0;c<4;++c)native=joined.CreateInsertValue(native,components[c],c);native=joined.CreateInsertValue(native,joined.getInt32(1),4);joined.CreateBr(after);
      normalResult.SetInsertPoint(nativeExit->getTerminator());
    }
    Value *normalEmptyComparison = comparison && !mipZero ? emptyValue(normalResult,0) : nullptr;
    for(unsigned c=0;c<5;++c){auto *type=call->getType()->getStructElementType(c);auto *phi=PHINode::Create(type,3,"scorpi.cube.component",&*after->begin());
      Value *normalValue=normalResult.getInt32(1);
      if(c<4 && mipZero) normalValue=normalResult.CreateExtractValue(native,c);
      else if(c<4){auto *defaultValue=comparison?normalEmptyComparison:emptyValue(normalResult,c);
        normalValue=normalResult.CreateSelect(empty,defaultValue,normalResult.CreateExtractValue(native,c));}
      phi->addIncoming(normalValue,nativeExit);phi->addIncoming(c==4?b.CreateSelect(empty,b.getInt32(1),b.CreateExtractValue(result,c)):b.CreateExtractValue(result,c),reducedExit);phi->addIncoming(c==4?static_cast<Value*>(b.getInt32(1)):Constant::getNullValue(type),missing);assembled=merged.CreateInsertValue(assembled,phi,c);}
    for(auto *user:originalUsers)user->replaceUsesOfWith(call,assembled);
    if(native!=call)call->eraseFromParent();
  }

  // Software reduction uses integer texture reads, so every addressing mode,
  // zero-weight exclusion and mip clamp is independent of native sampler
  // reduction support. Unclamped ordinary sampling keeps the original instruction.
  void RewriteSample(CallInst *call, ResourceKind kind) {
    std::set<Value *> policySeen;
    const uint32_t samplerRequirements = bindingPolicy ?
        SamplingRequirements(dm, call->getArgOperand(2), policy, policyCount, policySeen) : 0;
    const bool minmaxFiltering = bindingPolicy ?
        (samplerRequirements & SCORPI_SAMPLING_REDUCTION) != 0 : this->minmaxFiltering;
    const bool customBorder = samplerRequirements & SCORPI_SAMPLING_CUSTOM_BORDER;
    const bool pixelCoordinates = samplerRequirements & SCORPI_SAMPLING_PIXEL_COORDINATES;
    if(kind==ResourceKind::TextureCube || kind==ResourceKind::TextureCubeArray){
      uint32_t filter = samplerRequirements & SCORPI_SAMPLING_CUBE_COMPARE_MIP0_FILTER;
      const auto op = Opcode(call);
      if (filter && filter != SCORPI_SAMPLING_CUBE_COMPARE_MIP0_FILTER && specializeSamplers &&
          (op == OpCode::SampleCmp || op == OpCode::SampleCmpLevelZero) &&
          call->getType()->getStructElementType(0)->isFloatTy() &&
          HasFixedBinding(dm, call->getArgOperand(1), ResourceClass::SRV) &&
          HasFixedBinding(dm, call->getArgOperand(2), ResourceClass::Sampler)) {
        policySeen.clear();
        const auto textureRequirements = SamplingRequirements(dm, call->getArgOperand(1), policy, policyCount, policySeen);
        const auto *clamp = op == OpCode::SampleCmp ? call->getArgOperand(11) : nullptr;
        const auto *constant = dyn_cast_or_null<ConstantFP>(clamp);
        const bool zeroClamp = !clamp || isa<UndefValue>(clamp) || (constant && constant->isZero());
        const bool readsStatus = std::any_of(call->user_begin(), call->user_end(), [](User *user) {
          const auto *extract = dyn_cast<ExtractValueInst>(user);
          return !extract || (*extract->idx_begin() == 4 && !extract->use_empty());
        });
        const bool mipZero = op == OpCode::SampleCmpLevelZero ||
            (textureRequirements & SCORPI_SAMPLING_CUBE_COMPARE_SINGLE_MIP);
        if (zeroClamp && !readsStatus && mipZero && !customBorder && !pixelCoordinates &&
            !(textureRequirements & (SCORPI_SAMPLING_RESOURCE_MIN_LOD | SCORPI_SAMPLING_SPARSE))) {
          RewriteCubeSample(call,kind,filter);
          return;
        }
      }
      RewriteCubeSample(call,kind,0);
      return;
    }
    std::vector<User*> originalUsers(call->user_begin(),call->user_end());
    const auto opcode = Opcode(call);
    const bool implicit = Implicit(opcode),gather=Gather(opcode),comparison=Comparison(opcode);
    auto *texture = call->getArgOperand(1), *sampler = call->getArgOperand(2);
    const bool comparisonLevelZero = opcode == OpCode::SampleCmpLevelZero && specializeSamplers &&
        (samplerRequirements & SCORPI_SAMPLING_COMPARISON_ZERO_LOD);
    if (nativeComparisonLevel && comparisonLevelZero && kind == ResourceKind::Texture2D &&
        !(samplerRequirements & SCORPI_SAMPLING_COMPARISON_LEVEL_SOFTWARE) &&
        call->getType()->getStructElementType(0)->isFloatTy() &&
        !minmaxFiltering && !customBorder && !pixelCoordinates && !SampleOffsetAxes(call, kind)) {
      policySeen.clear();
      const auto textureRequirements = SamplingRequirements(dm, texture, policy, policyCount, policySeen);
      const bool usesStatus = std::any_of(originalUsers.begin(), originalUsers.end(), [](User *user) {
        auto *extract = dyn_cast<ExtractValueInst>(user);
        return !extract || (extract->getNumIndices() == 1 && *extract->idx_begin() == 4 && !extract->use_empty());
      });
      if (!usesStatus && !(textureRequirements & (SCORPI_SAMPLING_RESOURCE_MIN_LOD | SCORPI_SAMPLING_SPARSE))) {
        IRBuilder<> b(call);
        auto *minimum = b.CreateBitCast(Word(sampler, 5), b.getFloatTy());
        auto *maximum = b.CreateBitCast(Word(sampler, 3), b.getFloatTy());
        auto *bias = b.CreateBitCast(Word(sampler, 4), b.getFloatTy());
        auto *lod = Call(b, OpCode::FMin, b.getFloatTy(), {bias, maximum});
        lod = Call(b, OpCode::FMax, b.getFloatTy(), {lod, minimum});
        std::vector<Value *> operands;
        for (unsigned operand = 1; operand < call->getNumArgOperands(); ++operand)
          operands.push_back(call->getArgOperand(operand));
        // Metal Shader Converter applies the bound sampler bias to the
        // native comparison operation. The clamped LOD already includes it.
        operands.push_back(b.CreateFSub(lod, bias));
        auto *native = Call(b, OpCode::SampleCmpLevel, b.getFloatTy(), std::move(operands));
        call->replaceAllUsesWith(native);
        call->eraseFromParent();
        return;
      }
    }
    auto *state = Word(sampler, 2), *minimum = Word(sampler, 5), *maximum = Word(sampler, 3);
    auto *bias = Word(sampler, 4);
    auto *resourceMinimum = Word(texture, 4);
    const bool preciseClamp = NeedsClampPrecision(call);
    const uint32_t specialization = specializeSamplers ? samplerRequirements : UINT32_MAX;
    bool offsetAddressing = (SampleOffsetAxes(call, kind) & specialization) != 0;
    if (offsetAddressing && bindingPolicy && HasFixedOffsetTexture(dm, call, kind)) {
      policySeen.clear();
      const auto textureRequirements = SamplingRequirements(dm, texture, policy, policyCount, policySeen);
      if (textureRequirements != UINT32_MAX && (textureRequirements & SCORPI_SAMPLING_NATIVE_POW2_OFFSETS))
        offsetAddressing = false;
    }
    const bool nativeColor = !comparisonLevelZero && !offsetAddressing && !customBorder && !preciseClamp && !minmaxFiltering && isa<ConstantInt>(resourceMinimum) && cast<ConstantInt>(resourceMinimum)->isZero();
    auto *borderMapping = Word(texture, 5);
    Value *customColor[4] = {};
    if (customBorder) {
      constexpr unsigned words[] = {0, 1, 6, 7};
      for (unsigned c = 0; c < 4; ++c) customColor[c] = Word(sampler, words[c], false, true);
    }
    auto *textureLow = Word(texture, 2), *textureHigh = Word(texture, 3);
    auto *footprintAnchor = call->getPrevNode();
    const unsigned axes = kind == ResourceKind::Texture3D ? 3 : 2;
    Value *sourceLod = (gather||comparison)?ConstantFP::get(Type::getFloatTy(call->getContext()),0):call->getArgOperand(10);
    Value *anisoSteps = nullptr, *anisoDirection[2] = {};
    if (opcode == OpCode::SampleGrad || implicit) {
      IRBuilder<> b(call);
      auto *size = Call(b, OpCode::GetDimensions, b.getInt32Ty(), {texture,b.getInt32(0)});
      Value *dx2 = ConstantFP::get(b.getFloatTy(),0), *dy2 = dx2;
      Value *gradientX[3], *gradientY[3];
      for (unsigned axis=0;axis<axes;++axis) {
        auto *n = b.CreateUIToFP(b.CreateExtractValue(size,axis),b.getFloatTy());
        if (pixelCoordinates) n = b.CreateSelect(b.CreateICmpNE(b.CreateAnd(state,b.getInt32(SCORPI_SAMPLER_NON_NORMALIZED_BIT)),b.getInt32(0)),
            ConstantFP::get(b.getFloatTy(),1), n);
        // Derivatives must execute before the sampler-mode branch: descriptor
        // indexing can make that branch non-uniform within a pixel quad.
        auto *gx = implicit ? Call(b,OpCode::DerivCoarseX,b.getFloatTy(),{call->getArgOperand(3+axis)}) : call->getArgOperand(10+axis);
        auto *gy = implicit ? Call(b,OpCode::DerivCoarseY,b.getFloatTy(),{call->getArgOperand(3+axis)}) : call->getArgOperand(13+axis);
        auto *dx = b.CreateFMul(gx,n);
        auto *dy = b.CreateFMul(gy,n);
        gradientX[axis]=dx; gradientY[axis]=dy;
        dx2 = b.CreateFAdd(dx2,b.CreateFMul(dx,dx));
        dy2 = b.CreateFAdd(dy2,b.CreateFMul(dy,dy));
      }
      auto *rho2 = Call(b,OpCode::FMax,b.getFloatTy(),{dx2,dy2});
      sourceLod = b.CreateFMul(Call(b,OpCode::Log,b.getFloatTy(),{rho2}),ConstantFP::get(b.getFloatTy(),.5));
      if (axes == 2) {
        auto f = [&](double v) { return ConstantFP::get(b.getFloatTy(),v); };
        auto min = [&](Value *a,Value *z) -> Value * { return Call(b,OpCode::FMin,b.getFloatTy(),{a,z}); };
        auto max = [&](Value *a,Value *z) -> Value * { return Call(b,OpCode::FMax,b.getFloatTy(),{a,z}); };
        auto sqrt = [&](Value *v) -> Value * { return Call(b,OpCode::Sqrt,b.getFloatTy(),{v}); };
        // Principal axes of J*J^T, not merely the longer screen derivative:
        // skewed footprints need orthogonalization before choosing mip/taps.
        Value *g[4]={gradientX[0],gradientX[1],gradientY[0],gradientY[1]};
        for(auto &v:g)v=min(max(v,f(-65536)),f(65536));
        auto *xx=b.CreateFAdd(b.CreateFMul(g[0],g[0]),b.CreateFMul(g[2],g[2]));
        auto *yy=b.CreateFAdd(b.CreateFMul(g[1],g[1]),b.CreateFMul(g[3],g[3]));
        auto *xy=b.CreateFAdd(b.CreateFMul(g[0],g[1]),b.CreateFMul(g[2],g[3]));
        auto *difference=b.CreateFSub(xx,yy);
        auto *delta=sqrt(b.CreateFAdd(b.CreateFMul(difference,difference),b.CreateFMul(f(4),b.CreateFMul(xy,xy))));
        auto *major2=max(b.CreateFMul(b.CreateFAdd(b.CreateFAdd(xx,yy),delta),f(.5)),f(1e-30));
        auto *major=sqrt(major2);
        auto *limit=b.CreateUIToFP(b.CreateAdd(b.CreateAnd(b.CreateLShr(state,b.getInt32(20)),b.getInt32(15)),b.getInt32(1)),b.getFloatTy());
        auto *minor=max(sqrt(max(b.CreateFMul(b.CreateFSub(b.CreateFAdd(xx,yy),delta),f(.5)),f(0))),b.CreateFDiv(major,limit));
        auto *enabled=b.CreateICmpNE(b.CreateAnd(state,b.getInt32(0x40)),b.getInt32(0));
        auto *ratio=min(limit,max(f(1),b.CreateFDiv(major,max(minor,f(1)))));
        // sqrt/log approximations must not turn an exact 4:1 footprint into
        // five probes. This tolerance is much finer than D3D's 8-bit weights.
        anisoSteps=b.CreateFPToUI(b.CreateSelect(enabled,Call(b,OpCode::Round_pi,b.getFloatTy(),{max(f(1),b.CreateFSub(ratio,f(1e-5)))}),f(1)),b.getInt32Ty());
        sourceLod=b.CreateSelect(enabled,Call(b,OpCode::Log,b.getFloatTy(),{minor}),sourceLod);
        Value *vx=b.CreateFSub(major2,yy), *vy=xy;
        auto *norm=sqrt(b.CreateFAdd(b.CreateFMul(vx,vx),b.CreateFMul(vy,vy)));
        auto *nonzero=b.CreateFCmpOGT(norm,f(1e-15));
        vx=b.CreateSelect(nonzero,b.CreateFDiv(vx,max(norm,f(1e-15))),f(0));
        vy=b.CreateSelect(nonzero,b.CreateFDiv(vy,max(norm,f(1e-15))),f(1));
        Value *direction[2]={vx,vy};
        for(unsigned axis=0;axis<2;++axis)
          anisoDirection[axis]=b.CreateFDiv(b.CreateFMul(direction[axis],major),
              max(b.CreateUIToFP(b.CreateExtractValue(size,axis),b.getFloatTy()),f(1)));
      }
      if (opcode == OpCode::SampleBias) sourceLod = b.CreateFAdd(sourceLod,call->getArgOperand(10));
    }
    const auto footprint = FootprintInstructions(footprintAnchor, call);
    auto *before = call->getParent();
    auto *fn = before->getParent();
    auto *after = before->splitBasicBlock(call->getNextNode(), "scorpi.sample.end");
    auto *normal = BasicBlock::Create(call->getContext(), "scorpi.sample.native", fn, after);
    auto *reduce = BasicBlock::Create(call->getContext(), "scorpi.sample.reduce", fn, after);
    auto *present = BasicBlock::Create(call->getContext(), "scorpi.sample.present", fn, after);
    auto *missing = BasicBlock::Create(call->getContext(), "scorpi.sample.null", fn, after);
    auto *bounded = BasicBlock::Create(call->getContext(), "scorpi.sample.bounded", fn, after);
    auto *empty = BasicBlock::Create(call->getContext(), "scorpi.sample.empty", fn, after);
    before->getTerminator()->eraseFromParent();
    // Keep native implicit derivatives in the original control-flow context.
    if (!implicit&&!gather&&!nativeColor) { call->removeFromParent(); normal->getInstList().push_back(call); }
    IRBuilder<> nb(normal); nb.CreateBr(after);
    IRBuilder<> pre(before);
    // A null SRV must not enter footprint math (dimensions are zero, which
    // would otherwise lead to integer modulo/division by zero).
    pre.CreateCondBr(pre.CreateICmpNE(pre.CreateOr(textureLow,textureHigh),pre.getInt32(0)),present,missing);
    IRBuilder<> zero(missing); zero.CreateBr(after);
    pre.SetInsertPoint(present);
    auto *dims = Call(pre, OpCode::GetDimensions, pre.getInt32Ty(), {texture, pre.getInt32(0)});
    auto *lastMip = pre.CreateUIToFP(pre.CreateSub(pre.CreateExtractValue(dims,3),pre.getInt32(1)),pre.getFloatTy());
    Value *accessMinimum = pre.CreateBitCast(resourceMinimum,pre.getFloatTy());
    if (ClampOperand(opcode)) {
      const unsigned clamp = opcode == OpCode::SampleGrad ? 16 : (opcode == OpCode::SampleBias||opcode==OpCode::SampleCmp) ? 11 : 10;
      if (!isa<UndefValue>(call->getArgOperand(clamp)))
        accessMinimum = Call(pre,OpCode::FMax,pre.getFloatTy(),{accessMinimum,call->getArgOperand(clamp)});
    }
    // Unlike sampler clamps, resource/instruction clamps can empty the view.
    // Even a fractional clamp past its last mip is out of bounds. Use a real
    // out-of-bounds load to retain the view's missing-component defaults.
    auto *emptyView = pre.CreateFCmpOGT(accessMinimum,lastMip);
    // Gathers retain mip 0 for fractional clamps below 1 (D3D11.3 5.8.4),
    // except when the clamp is already beyond the view's last mip (5.8.5).
    if(gather)emptyView=pre.CreateOr(emptyView,pre.CreateFCmpOGE(accessMinimum,ConstantFP::get(pre.getFloatTy(),1)));
    pre.CreateCondBr(emptyView,empty,bounded);
    auto *elementType = call->getType()->getStructElementType(0);
    IRBuilder<> out(empty);
    Value *emptyResult = Call(out,OpCode::TextureLoad,elementType,
        {texture,out.getInt32(0),out.getInt32(UINT32_MAX),out.getInt32(0),out.getInt32(0),
         out.getInt32(0),out.getInt32(0),axes == 3 ? static_cast<Value *>(out.getInt32(0)) : UndefValue::get(out.getInt32Ty())});
    // Empty-set comparison sampling compares against the OOB texel value;
    // returning that raw value skips the sampler's comparison function.
    // A gather returns its selected channel for all four OOB taps.
    if (comparison || gather) {
      const unsigned component = comparison ? 0 : cast<ConstantInt>(call->getArgOperand(9))->getZExtValue();
      Value *value = out.CreateExtractValue(emptyResult,component);
      if(comparison)value=Compare(out,state,call->getArgOperand(10),value);
      for (unsigned c=0;c<4;++c) emptyResult = out.CreateInsertValue(emptyResult,value,c);
    }
    out.CreateBr(after);
    pre.SetInsertPoint(bounded);
    Value *ordinary = (!minmaxFiltering||gather||comparison)?pre.getTrue():pre.CreateICmpEQ(pre.CreateAnd(state,pre.getInt32(0x180)),pre.getInt32(0));
    // The converter ignores resource MinLOD for SampleLevel. Use the same
    // footprint machinery with weighted taps for clamped sampling.
    // Unclamped ordinary sampling, including its native precision, is intact.
    auto *clampedOrdinary = pre.CreateAnd(ordinary,pre.CreateOr(pre.CreateICmpNE(Word(texture,0),pre.getInt32(0)),
        pre.CreateFCmpOGT(pre.CreateBitCast(resourceMinimum,pre.getFloatTy()),ConstantFP::get(pre.getFloatTy(),0))));
    Value *precision = pre.getFalse();
    if (preciseClamp) {
      auto *scaled = pre.CreateFMul(accessMinimum,ConstantFP::get(pre.getFloatTy(),16));
      precision = pre.CreateAnd(pre.CreateFCmpOGT(accessMinimum,ConstantFP::get(pre.getFloatTy(),0)),
          pre.CreateFCmpONE(scaled,Call(pre,OpCode::Round_ni,pre.getFloatTy(),{scaled})));
    }
    auto *otherFallback = pre.CreateOr(precision,pre.CreateOr(clampedOrdinary,
        minmaxFiltering?pre.CreateICmpNE(pre.CreateAnd(state,pre.getInt32(0x100)),pre.getInt32(0)):pre.getFalse()));
    // SampleCmpLevelZero starts at LOD 0 but still applies sampler bias and
    // clamps. Native lowering ignores them, including their min/mag choice.
    if (comparisonLevelZero)
      otherFallback = pre.CreateOr(otherFallback,pre.CreateOr(pre.CreateICmpNE(bias,pre.getInt32(0)),
          pre.CreateFCmpOGT(pre.CreateBitCast(minimum,pre.getFloatTy()),ConstantFP::get(pre.getFloatTy(),0))));
    // Native Metal sampling drops integer offsets for repeat and mirror
    // addressing. Apply the offset in texel space before those address modes;
    // clamp/border modes retain their native instruction and filtering.
    if (offsetAddressing) for (unsigned axis = 0; axis < axes; ++axis) {
      auto *offset = call->getArgOperand(7 + axis);
      if (isa<UndefValue>(offset)) continue;
      auto *mode = pre.CreateAnd(pre.CreateLShr(state,pre.getInt32(9+axis*3)),pre.getInt32(7));
      auto *address = pre.CreateOr(pre.CreateICmpEQ(mode,pre.getInt32(1)),
          pre.CreateOr(pre.CreateICmpEQ(mode,pre.getInt32(2)),pre.CreateICmpEQ(mode,pre.getInt32(5))));
      otherFallback = pre.CreateOr(otherFallback,pre.CreateAnd(address,pre.CreateICmpNE(offset,pre.getInt32(0))));
    }
    Value *custom = customBorder ? pre.CreateICmpNE(pre.CreateAnd(state,pre.getInt32(SCORPI_SAMPLER_CUSTOM_BORDER_BIT)),pre.getInt32(0)) : pre.getFalse();
    pre.CreateCondBr(pre.CreateOr(otherFallback,custom),reduce,normal);
    SinkFootprint(footprint, reduce);
    IRBuilder<> b(reduce);
    auto f = [&](double n) { return ConstantFP::get(b.getFloatTy(), n); };
    auto unary = [&](OpCode op, Value *v) -> Value * { return Call(b, op, b.getFloatTy(), {v}); };
    auto min = [&](Value *a, Value *z) -> Value * { return Call(b, OpCode::FMin, b.getFloatTy(), {a,z}); };
    auto max = [&](Value *a, Value *z) -> Value * { return Call(b, OpCode::FMax, b.getFloatTy(), {a,z}); };
    Value *lod = b.CreateFAdd(sourceLod,b.CreateBitCast(bias,b.getFloatTy()));
    // D3D gives MinLOD precedence even when it exceeds MaxLOD.
    lod = max(min(lod, b.CreateBitCast(maximum, b.getFloatTy())), b.CreateBitCast(minimum, b.getFloatTy()));
    // Sampler/resource clamps select minification versus magnification;
    // the resource's last mip only bounds which image is fetched. A one-mip
    // texture can still be minified and must not always use the mag filter.
    lod = max(lod, accessMinimum);
    lod = b.CreateFMul(unary(OpCode::Round_ne,b.CreateFMul(lod,f(65536))),f(1.0/65536));
    auto *filterLod = lod;
    lod = min(max(lod, f(0)), lastMip);
    if(anisoSteps) {
      auto *nearest=unary(OpCode::Round_ne,lod);
      lod=b.CreateSelect(b.CreateFCmpOLT(unary(OpCode::FAbs,b.CreateFSub(lod,nearest)),f(1e-5)),nearest,lod);
    }
    if(gather)lod=f(0);
    Value *mipLinear = gather?b.getFalse():b.CreateICmpNE(b.CreateAnd(state, b.getInt32(1)), b.getInt32(0));
    Value *linear = gather?b.getTrue():b.CreateICmpNE(b.CreateAnd(state,
        b.CreateSelect(b.CreateFCmpOGT(filterLod, f(0)), b.getInt32(0x10), b.getInt32(4))), b.getInt32(0));
    auto *isMin = b.CreateICmpEQ(b.CreateAnd(state, b.getInt32(0x180)), b.getInt32(0x100));
    auto *base = unary(OpCode::Round_ni, lod);
    auto *mipFraction = b.CreateSelect(mipLinear,b.CreateFSub(lod,base),f(0));
    auto *mip0 = b.CreateFPToUI(b.CreateSelect(mipLinear, base, unary(OpCode::Round_ni, b.CreateFAdd(lod,f(.5)))), b.getInt32Ty());
    auto *useMip1 = b.CreateAnd(mipLinear, b.CreateFCmpONE(lod, base));
    const bool array = kind == ResourceKind::Texture2DArray;
    if (customBorder) {
      auto *range = b.CreateAnd(borderMapping, b.getInt32(SCORPI_TEXTURE_BORDER_UNORM | SCORPI_TEXTURE_BORDER_SNORM));
      auto *normalized = b.CreateICmpNE(range, b.getInt32(0));
      auto *lower = b.CreateSelect(b.CreateICmpEQ(range, b.getInt32(SCORPI_TEXTURE_BORDER_SNORM)), f(-1), f(0));
      for (auto &component : customColor) {
        auto *raw = b.CreateBitCast(component, b.getFloatTy());
        auto *finiteOrInfinity = b.CreateSelect(b.CreateFCmpORD(raw, raw), raw, f(0));
        auto *clamped = min(max(finiteOrInfinity, lower), f(1));
        component = b.CreateSelect(normalized, clamped, raw);
      }
    }
    BasicBlock *borderFilterExit = nullptr;
    Value *borderFilterResult = nullptr;
    // Ordinary linear filtering is linear in the border color as well as in
    // the texels. Keep each mip's filtering in the texture unit and add only
    // the custom border's weighted contribution. The native custom-color
    // sampler uses transparent black; format defaults and SRV swizzles must
    // be applied to both that color and the requested color.
    //
    // Sample the integer mips separately: native fractional-LOD precision
    // must not disagree with the software border-weight blend. Keep the
    // existing path for sparse views, pixel coordinates, nonzero bias, mixed
    // min/mag modes and sampler clamps that could alter those integer levels.
    auto *sparse = Word(texture, 0);
    if (nativeLinearBorder && customBorder && opcode == OpCode::SampleLevel && !pixelCoordinates &&
        (kind == ResourceKind::Texture2D || kind == ResourceKind::Texture2DArray ||
         kind == ResourceKind::Texture3D) &&
        !minmaxFiltering && isa<ConstantInt>(sparse) &&
        cast<ConstantInt>(sparse)->isZero()) {
      auto *eligible = b.CreateAnd(custom, b.CreateNot(otherFallback));
      eligible = b.CreateAnd(eligible, b.CreateICmpEQ(
          b.CreateAnd(state, b.getInt32(0x1d4)), b.getInt32(0x14)));
      eligible = b.CreateAnd(eligible, b.CreateFCmpOEQ(
          b.CreateBitCast(bias, b.getFloatTy()), f(0)));
      eligible = b.CreateAnd(eligible, b.CreateFCmpOLE(
          b.CreateBitCast(minimum, b.getFloatTy()), f(0)));
      eligible = b.CreateAnd(eligible, b.CreateFCmpOGE(
          b.CreateBitCast(maximum, b.getFloatTy()), lastMip));
      auto *filtered = BasicBlock::Create(call->getContext(),
          "scorpi.sample.border.filtered", fn, after);
      auto *fallback = BasicBlock::Create(call->getContext(),
          "scorpi.sample.border.fallback", fn, after);
      b.CreateCondBr(eligible, filtered, fallback);
      b.SetInsertPoint(filtered);

      Value *delta[4];
      for (unsigned c = 0; c < 4; ++c) {
        auto *selector = b.CreateAnd(b.CreateLShr(borderMapping,
            b.getInt32(c * 3)), b.getInt32(7));
        Value *color = f(0);
        for (unsigned component = 0; component < 4; ++component)
          color = b.CreateSelect(b.CreateICmpEQ(selector, b.getInt32(component)),
              customColor[component], color);
        // Constant-zero/one components are the same for either border.
        delta[c] = b.CreateFPCast(color, elementType);
      }
      auto filterMip = [&](Value *level) -> Value * {
        auto *size = Call(b, OpCode::GetDimensions, b.getInt32Ty(), {texture, level});
        Value *inside = f(1);
        Value *coordinates[3] = {};
        for (unsigned axis = 0; axis < axes; ++axis) {
          auto *n = b.CreateUIToFP(b.CreateExtractValue(size, axis), b.getFloatTy());
          auto *coordinate = b.CreateFSub(
              b.CreateFMul(call->getArgOperand(3 + axis), n), f(.5));
          Value *offset = f(0);
          if (!isa<UndefValue>(call->getArgOperand(7 + axis))) {
            offset = b.CreateSIToFP(call->getArgOperand(7 + axis), b.getFloatTy());
            coordinate = b.CreateFAdd(coordinate, offset);
          }
          // Snap both coverage and the native sampling position, not just
          // coverage: a half-subtexel tie must select the same footprint.
          coordinate = b.CreateFMul(unary(OpCode::Round_ne,
              b.CreateFMul(coordinate, f(256))), f(1.0 / 256));
          auto *coverage = min(max(min(b.CreateFAdd(coordinate, f(1)),
              b.CreateFSub(n, coordinate)), f(0)), f(1));
          auto *mode = b.CreateAnd(b.CreateLShr(state,
              b.getInt32(9 + axis * 3)), b.getInt32(7));
          auto *borderAxis = b.CreateICmpEQ(mode, b.getInt32(4));
          inside = b.CreateFMul(inside, b.CreateSelect(
              borderAxis, coverage, f(1)));
          coordinates[axis] = b.CreateSelect(borderAxis,
              b.CreateFDiv(b.CreateFSub(b.CreateFAdd(coordinate, f(.5)), offset), n),
              call->getArgOperand(3 + axis));
        }
        auto *sample = cast<CallInst>(call->clone());
        sample->setArgOperand(10, b.CreateUIToFP(level, b.getFloatTy()));
        for (unsigned axis = 0; axis < axes; ++axis)
          sample->setArgOperand(3 + axis, coordinates[axis]);
        b.Insert(sample);
        auto *weight = b.CreateFPCast(b.CreateFSub(f(1), inside), elementType);
        Value *value = UndefValue::get(call->getType());
        for (unsigned c = 0; c < 4; ++c)
          value = b.CreateInsertValue(value, b.CreateFAdd(
              b.CreateExtractValue(sample, c), b.CreateFMul(weight, delta[c])), c);
        return b.CreateInsertValue(value, b.getInt32(1), 4);
      };
      auto *first = filterMip(mip0);
      auto *firstExit = b.GetInsertBlock();
      auto *second = BasicBlock::Create(call->getContext(),
          "scorpi.sample.border.mip1", fn, after);
      borderFilterExit = BasicBlock::Create(call->getContext(),
          "scorpi.sample.border.filtered.end", fn, after);
      b.CreateCondBr(useMip1, second, borderFilterExit);
      b.SetInsertPoint(second);
      auto *next = filterMip(b.CreateAdd(mip0, b.getInt32(1)));
      Value *blend = UndefValue::get(call->getType());
      auto *fraction = b.CreateFPCast(mipFraction, elementType);
      for (unsigned c = 0; c < 4; ++c) {
        auto *a = b.CreateExtractValue(first, c);
        auto *z = b.CreateExtractValue(next, c);
        blend = b.CreateInsertValue(blend, b.CreateFAdd(a,
            b.CreateFMul(b.CreateFSub(z, a), fraction)), c);
      }
      blend = b.CreateInsertValue(blend, b.getInt32(1), 4);
      auto *secondExit = b.GetInsertBlock();
      b.CreateBr(borderFilterExit);
      b.SetInsertPoint(borderFilterExit);
      borderFilterResult = UndefValue::get(call->getType());
      PHINode *filteredComponents[5];
      for (unsigned c = 0; c < 5; ++c) {
        auto *phi = b.CreatePHI(call->getType()->getStructElementType(c), 2);
        IRBuilder<> firstResult(firstExit->getTerminator()), secondResult(secondExit->getTerminator());
        phi->addIncoming(firstResult.CreateExtractValue(first, c), firstExit);
        phi->addIncoming(secondResult.CreateExtractValue(blend, c), secondExit);
        filteredComponents[c] = phi;
      }
      for (unsigned c = 0; c < 5; ++c)
        borderFilterResult = b.CreateInsertValue(borderFilterResult, filteredComponents[c], c);
      b.CreateBr(after);
      b.SetInsertPoint(fallback);
    }
    BasicBlock *interiorMipExit = nullptr;
    Value *interiorMipResult = nullptr;
    if (customBorder) {
      // Ordinary interior samples keep native texture filtering. Check both
      // contributing mip footprints, including integer offsets and half-texel
      // edge blends. Anisotropic footprints retain the existing full fallback.
      Value *interior = b.CreateNot(otherFallback);
      interior = b.CreateAnd(interior,b.CreateICmpEQ(b.CreateAnd(state,b.getInt32(0x40)),b.getInt32(0)));
      const bool nativePointMip = !gather && !comparison && !pixelCoordinates && elementType->isFloatTy();
      if (nativePointMip) {
        auto *image=b.CreateUIToFP(mip0,b.getFloatTy());
        auto *bounded=b.CreateAnd(b.CreateFCmpOLE(b.CreateBitCast(minimum,b.getFloatTy()),image),
            b.CreateFCmpOGE(b.CreateBitCast(maximum,b.getFloatTy()),image));
        auto *modes=b.CreateAnd(state,b.getInt32(0x14));
        auto *mixed=b.CreateOr(b.CreateICmpEQ(modes,b.getInt32(4)),b.CreateICmpEQ(modes,b.getInt32(16)));
        auto *wrongFilter=b.CreateAnd(mixed,b.CreateAnd(b.CreateFCmpOGT(filterLod,f(0)),b.CreateICmpEQ(mip0,b.getInt32(0))));
        interior=b.CreateAnd(interior,b.CreateOr(mipLinear,b.CreateAnd(bounded,b.CreateNot(wrongFilter))));
      } else if (comparison && !gather) {
        // Comparison has no explicit-LOD instruction at these shader models.
        // Reconstruct point-mip footprints rather than using Metal's ties.
        interior=b.CreateAnd(interior,b.CreateOr(mipLinear,b.CreateICmpEQ(b.CreateExtractValue(dims,3),b.getInt32(1))));
        auto *modes = b.CreateAnd(state, b.getInt32(0x14));
        auto *mixed = b.CreateOr(b.CreateICmpEQ(modes, b.getInt32(4)),
            b.CreateICmpEQ(modes, b.getInt32(16)));
        // The footprint uses D3D's rounded LOD, so a native min/mag tie
        // can select a different filter and reach the custom border.
        auto *filterTie = b.CreateAnd(mixed, b.CreateFCmpOEQ(filterLod, f(0)));
        interior = b.CreateAnd(interior, b.CreateNot(filterTie));
      }
      for (unsigned mip = 0; mip < (gather ? 1u : 2u); ++mip) {
        auto *level = mip == 0 ? mip0 : b.CreateAdd(mip0,b.CreateZExt(useMip1,b.getInt32Ty()));
        auto *size = Call(b,OpCode::GetDimensions,b.getInt32Ty(),{texture,level});
        Value *valid = b.getTrue();
        for (unsigned axis = 0; axis < axes; ++axis) {
          auto *n = b.CreateUIToFP(b.CreateExtractValue(size,axis),b.getFloatTy());
          Value *scale = n;
          if (pixelCoordinates) scale = b.CreateSelect(b.CreateICmpNE(b.CreateAnd(state,b.getInt32(SCORPI_SAMPLER_NON_NORMALIZED_BIT)),b.getInt32(0)), f(1), n);
          auto *coordinate = b.CreateFSub(b.CreateFMul(call->getArgOperand(3+axis),scale),b.CreateSelect(linear,f(.5),f(0)));
          if (!isa<UndefValue>(call->getArgOperand(7+axis)))
            coordinate=b.CreateFAdd(coordinate,b.CreateSIToFP(call->getArgOperand(7+axis),b.getFloatTy()));
          auto *first = unary(OpCode::Round_ni,coordinate);
          auto *last = b.CreateFAdd(first,b.CreateSelect(b.CreateAnd(linear,
              gather ? static_cast<Value *>(b.getTrue()) : b.CreateFCmpONE(coordinate,first)),f(1),f(0)));
          auto *mode = b.CreateAnd(b.CreateLShr(state,b.getInt32(9+axis*3)),b.getInt32(7));
          valid=b.CreateAnd(valid,b.CreateOr(b.CreateICmpNE(mode,b.getInt32(4)),
              b.CreateAnd(b.CreateFCmpOGE(first,f(0)),b.CreateFCmpOLT(last,n))));
        }
        if (mip) valid=b.CreateOr(b.CreateNot(useMip1),valid);
        interior=b.CreateAnd(interior,valid);
      }
      auto *edge = BasicBlock::Create(call->getContext(),"scorpi.sample.border",fn,after);
      auto *selected = nativePointMip ? BasicBlock::Create(call->getContext(),"scorpi.sample.interior",fn,after) : normal;
      b.CreateCondBr(interior,selected,edge);
      if (nativePointMip) {
        b.SetInsertPoint(selected);
        interiorMipExit=BasicBlock::Create(call->getContext(),"scorpi.sample.interior.mip",fn,after);
        b.CreateCondBr(mipLinear,normal,interiorMipExit);
        b.SetInsertPoint(interiorMipExit);
        // Preserve native spatial filtering but fetch D3D's selected integer
        // mip. The sampler bias has already been consumed by LOD selection.
        std::vector<Value *> args={texture,sampler};
        for(unsigned i=3;i<10;++i)args.push_back(call->getArgOperand(i));
        args.push_back(b.CreateFSub(b.CreateUIToFP(mip0,b.getFloatTy()),b.CreateBitCast(bias,b.getFloatTy())));
        interiorMipResult=Call(b,OpCode::SampleLevel,elementType,args);
        b.CreateBr(after);
      }
      b.SetInsertPoint(edge);
    }
    Value *result = UndefValue::get(call->getType());
    PHINode *iteration=nullptr, *accumulators[5]={};
    BasicBlock *loopHeader=nullptr, *loopExit=nullptr;
    Value *loopResult=nullptr, *anisoPosition=nullptr;
    if (anisoSteps) {
      loopHeader=BasicBlock::Create(call->getContext(),"scorpi.aniso.loop",fn,after);
      auto *body=BasicBlock::Create(call->getContext(),"scorpi.aniso.tap",fn,after);
      loopExit=BasicBlock::Create(call->getContext(),"scorpi.aniso.end",fn,after);
      auto *loopEntry=b.GetInsertBlock();
      b.CreateBr(loopHeader);b.SetInsertPoint(loopHeader);
      iteration=b.CreatePHI(b.getInt32Ty(),2,"scorpi.aniso.index");iteration->addIncoming(b.getInt32(0),loopEntry);
      for(unsigned c=0;c<5;++c) {
        auto *type=call->getType()->getStructElementType(c);
        accumulators[c]=b.CreatePHI(type,2,"scorpi.aniso.value");
        accumulators[c]->addIncoming(c==4?static_cast<Value*>(b.getInt32(1)):Constant::getNullValue(type),loopEntry);
      }
      for(unsigned c=0;c<5;++c)result=b.CreateInsertValue(result,accumulators[c],c);
      loopResult=result;
      b.CreateCondBr(b.CreateICmpULT(iteration,anisoSteps),body,loopExit);b.SetInsertPoint(body);
      anisoPosition=b.CreateFSub(b.CreateFDiv(b.CreateFAdd(b.CreateUIToFP(iteration,b.getFloatTy()),f(.5)),
          b.CreateUIToFP(anisoSteps,b.getFloatTy())),f(.5));
    }
    auto combine = [&](Value *a, Value *z) -> Value * {
      return b.CreateSelect(isMin, Call(b, OpCode::FMin, elementType, {a,z}), Call(b, OpCode::FMax, elementType, {a,z}));
    };
    for (unsigned mip = 0; mip < (gather?1u:2u); ++mip) {
      auto *level = mip == 0 ? mip0 : b.CreateAdd(mip0, b.CreateZExt(useMip1, b.getInt32Ty()));
      auto *size = Call(b, OpCode::GetDimensions, b.getInt32Ty(), {texture, level});
      Value *length[3], *start[3], *upper[3], *fraction[3];
      for (unsigned axis = 0; axis < axes; ++axis) {
        length[axis] = b.CreateExtractValue(size, axis);
        Value *normalized=call->getArgOperand(3+axis);
        if(anisoPosition)normalized=b.CreateFAdd(normalized,b.CreateFMul(anisoPosition,anisoDirection[axis]));
        Value *scale = b.CreateUIToFP(length[axis], b.getFloatTy());
        if (pixelCoordinates) scale = b.CreateSelect(b.CreateICmpNE(b.CreateAnd(state,b.getInt32(SCORPI_SAMPLER_NON_NORMALIZED_BIT)),b.getInt32(0)), f(1), scale);
        auto *coord = b.CreateFMul(normalized, scale);
        coord = b.CreateFSub(coord, b.CreateSelect(linear, f(.5), f(0)));
        auto *floor = unary(OpCode::Round_ni, coord);
        fraction[axis] = b.CreateSelect(linear,b.CreateFSub(coord,floor),f(0));
        start[axis] = b.CreateFPToSI(floor, b.getInt32Ty());
        if (!isa<UndefValue>(call->getArgOperand(7+axis)))
          start[axis] = b.CreateAdd(start[axis], call->getArgOperand(7+axis));
        upper[axis] = b.CreateAnd(linear, b.CreateFCmpONE(coord, floor));
      }
      {
        SampleTapLoop taps(b,result,1u << axes,after);
        auto *tap=taps.index;
        Value *active = mip == 0 ? b.getTrue() : useMip1;
        Value *weight = mip == 0 ? b.CreateFSub(f(1),mipFraction) : mipFraction;
        if(anisoSteps)weight=b.CreateFDiv(weight,b.CreateUIToFP(anisoSteps,b.getFloatTy()));
        Value *outside = b.getFalse();
        Value *coords[3] = {UndefValue::get(b.getInt32Ty()),UndefValue::get(b.getInt32Ty()),UndefValue::get(b.getInt32Ty())};
        for (unsigned axis = 0; axis < axes; ++axis) {
          auto *high = b.CreateICmpNE(b.CreateAnd(tap,b.getInt32(1u << axis)),b.getInt32(0));
          weight = b.CreateFMul(weight,b.CreateSelect(high,fraction[axis],b.CreateFSub(f(1),fraction[axis])));
          if (!gather) active = b.CreateAnd(active, b.CreateOr(b.CreateNot(high),upper[axis]));
          auto *index = b.CreateAdd(start[axis],b.CreateZExt(high,b.getInt32Ty()));
          auto *n = length[axis];
          auto *last = b.CreateSub(n,b.getInt32(1));
          auto clamp = [&](Value *v) -> Value * {
            v = b.CreateSelect(b.CreateICmpSLT(v,b.getInt32(0)),b.getInt32(0),v);
            return b.CreateSelect(b.CreateICmpSGT(v,last),last,v);
          };
          auto wrap = [&](Value *v, Value *period) -> Value * {
            auto *r = b.CreateSRem(v,period);
            return b.CreateSelect(b.CreateICmpSLT(r,b.getInt32(0)),b.CreateAdd(r,period),r);
          };
          auto *mode = b.CreateAnd(b.CreateLShr(state,b.getInt32(9+axis*3)),b.getInt32(7));
          auto *period = b.CreateMul(n,b.getInt32(2));
          auto *mirror = wrap(index,period);
          mirror = b.CreateSelect(b.CreateICmpSGE(mirror,n),b.CreateSub(b.CreateSub(period,b.getInt32(1)),mirror),mirror);
          auto *once = clamp(b.CreateSelect(b.CreateICmpSLT(index,b.getInt32(0)),b.CreateSub(b.getInt32(-1),index),index));
          coords[axis] = b.CreateSelect(b.CreateICmpEQ(mode,b.getInt32(1)),wrap(index,n),
              b.CreateSelect(b.CreateICmpEQ(mode,b.getInt32(2)),mirror,
              b.CreateSelect(b.CreateICmpEQ(mode,b.getInt32(5)),once,clamp(index))));
          outside = b.CreateOr(outside,b.CreateAnd(b.CreateICmpEQ(mode,b.getInt32(4)),b.CreateICmpUGE(index,n)));
        }
        if (array) {
          auto *layer = b.CreateFPToSI(unary(OpCode::Round_ne,call->getArgOperand(5)),b.getInt32Ty());
          auto *last = b.CreateSub(b.CreateExtractValue(size,2),b.getInt32(1));
          layer = b.CreateSelect(b.CreateICmpSLT(layer,b.getInt32(0)),b.getInt32(0),layer);
          coords[2] = b.CreateSelect(b.CreateICmpSGT(layer,last),last,layer);
        }
        Value *loaded = ((gather && !customBorder && !offsetAddressing) || nativeColor) ? static_cast<Value *>(UndefValue::get(call->getType())) : Call(b,OpCode::TextureLoad,elementType,
            {texture,level,coords[0],coords[1],coords[2],b.getInt32(0),b.getInt32(0),
             axes == 3 ? static_cast<Value *>(b.getInt32(0)) : UndefValue::get(b.getInt32Ty())});
        auto *border = b.CreateAnd(b.CreateLShr(state,b.getInt32(18)),b.getInt32(3));
        for (unsigned c = 0; c < 4; ++c) {
          if((gather && !customBorder && !offsetAddressing)||nativeColor){result=b.CreateInsertValue(result,b.CreateExtractValue(call,c),c);continue;}
          const unsigned channel = comparison ? 0 : gather ? cast<ConstantInt>(call->getArgOperand(9))->getZExtValue() : c;
          auto *selector = b.CreateAnd(b.CreateLShr(borderMapping,b.getInt32(channel*3)),b.getInt32(7));
          auto *colorOne = b.CreateOr(b.CreateICmpEQ(border,b.getInt32(2)),
              b.CreateAnd(b.CreateICmpEQ(border,b.getInt32(1)),b.CreateICmpEQ(selector,b.getInt32(3))));
          auto *isOne = b.CreateOr(b.CreateICmpEQ(selector,b.getInt32(5)),
              b.CreateAnd(b.CreateICmpULT(selector,b.getInt32(4)),colorOne));
          auto *borderValue = b.CreateSelect(isOne,
              elementType->isIntegerTy() ? static_cast<Constant *>(ConstantInt::get(elementType,1)) : ConstantFP::get(elementType,1),
              Constant::getNullValue(elementType));
          if (customBorder) {
            Value *mapped = ConstantFP::get(b.getFloatTy(),0);
            for (unsigned component = 0; component < 4; ++component)
              mapped=b.CreateSelect(b.CreateICmpEQ(selector,b.getInt32(component)),customColor[component],mapped);
            mapped=b.CreateSelect(b.CreateICmpEQ(selector,b.getInt32(5)),f(1),mapped);
            auto *typed = elementType->isIntegerTy() ? b.CreateBitCast(mapped,elementType) : b.CreateFPCast(mapped,elementType);
            borderValue=b.CreateSelect(custom,typed,borderValue);
          }
          auto *value = b.CreateSelect(outside,borderValue,b.CreateExtractValue(loaded,channel));
          if(comparison)value=Compare(b,state,call->getArgOperand(10),b.CreateSelect(outside,borderValue,b.CreateExtractValue(loaded,0)));
          if (gather && (customBorder || offsetAddressing)) {
            // Gather order is lower-left, lower-right, upper-right, upper-left.
            auto *x=b.CreateAnd(tap,b.getInt32(1));
            auto *component=b.CreateSelect(b.CreateICmpNE(b.CreateAnd(tap,b.getInt32(2)),b.getInt32(0)),x,b.CreateSub(b.getInt32(3),x));
            result=b.CreateInsertValue(result,b.CreateSelect(b.CreateICmpEQ(component,b.getInt32(c)),value,b.CreateExtractValue(result,c)),c);
            continue;
          }
          auto *weighted = b.CreateFMul(value,b.CreateFPCast(weight,elementType));
          auto *first=b.CreateSelect(ordinary,weighted,value);
          auto *old=b.CreateExtractValue(result,c);
          value=b.CreateSelect(active,b.CreateSelect(ordinary,b.CreateFAdd(old,weighted),combine(old,value)),old);
          if (!mip) {
            Value *initial=b.CreateICmpEQ(tap,b.getInt32(0));
            if(iteration) initial=b.CreateAnd(initial,b.CreateICmpEQ(iteration,b.getInt32(0)));
            value=b.CreateSelect(initial,first,value);
          }
          result = b.CreateInsertValue(result,value,c);
        }
        auto *resident=TextureResident(b,texture,level,coords[0],coords[1],array?coords[2]:b.getInt32(0));
        auto *contributes=b.CreateAnd(active,b.CreateNot(outside));
        Value *old=b.CreateExtractValue(result,4);
        result=b.CreateInsertValue(result,b.CreateAnd(old,b.CreateZExt(b.CreateOr(b.CreateNot(contributes),resident),b.getInt32Ty())),4);
        taps.End(b,result);
      }
    }
    if(iteration) {
      auto *body=b.GetInsertBlock();
      iteration->addIncoming(b.CreateAdd(iteration,b.getInt32(1)),body);
      for(unsigned c=0;c<5;++c)accumulators[c]->addIncoming(b.CreateExtractValue(result,c),body);
      b.CreateBr(loopHeader);b.SetInsertPoint(loopExit);result=loopResult;
    }
    auto *reducedExit=b.GetInsertBlock();
    b.CreateBr(after);
    // Keep PHIs scalar. The converter's AIR serializer cannot reliably encode
    // an aggregate sample-result PHI with a zero/undef constant incoming edge.
    IRBuilder<> nativeResult(normal->getTerminator()), reducedResult(reducedExit->getTerminator()), outResult(empty->getTerminator());
    IRBuilder<> merged(&*after->begin());
    Value *assembled = UndefValue::get(call->getType());
    for (unsigned c=0;c<5;++c) {
      auto *type = call->getType()->getStructElementType(c);
      auto *phi = PHINode::Create(type,4,"scorpi.sample.component",&*after->begin());
      phi->addIncoming(c==4?nativeResult.getInt32(1):nativeResult.CreateExtractValue(call,c),normal);
      phi->addIncoming(reducedResult.CreateExtractValue(nativeColor && c < 4 ? static_cast<Value *>(call) : result,c),reducedExit);
      phi->addIncoming(c==4?static_cast<Value*>(b.getInt32(1)):Constant::getNullValue(type),missing);
      phi->addIncoming(c==4?outResult.getInt32(1):outResult.CreateExtractValue(emptyResult,c),empty);
      if (borderFilterExit) {
        IRBuilder<> filteredResult(borderFilterExit->getTerminator());
        phi->addIncoming(filteredResult.CreateExtractValue(borderFilterResult,c),borderFilterExit);
      }
      if (interiorMipExit) {
        IRBuilder<> interiorResult(interiorMipExit->getTerminator());
        phi->addIncoming(c==4?interiorResult.getInt32(1):interiorResult.CreateExtractValue(interiorMipResult,c),interiorMipExit);
      }
      assembled = merged.CreateInsertValue(assembled,phi,c);
    }
    for (auto *user : originalUsers) user->replaceUsesOfWith(call,assembled);
  }
};
}

// Root buffer descriptors have no view length and cannot use GetDimensions.
// Only table/heap descriptors carry the bounds required by this correction.
static bool RawHandleHasBounds(DxilModule &dm, Value *handle,
    const ScorpiTypedBufferBinding *bindings, size_t count, std::set<Value *> &seen,
    bool *rootDescriptor = nullptr) {
  if (!seen.insert(handle).second) return true;
  if (auto *phi = dyn_cast<PHINode>(handle)) {
    bool bounded = true;
    for (auto &v : phi->incoming_values())
      bounded = RawHandleHasBounds(dm, v, bindings, count, seen, rootDescriptor) && bounded;
    return bounded;
  }
  if (auto *select = dyn_cast<SelectInst>(handle)) {
    const bool a = RawHandleHasBounds(dm, select->getTrueValue(), bindings, count, seen, rootDescriptor);
    const bool b = RawHandleHasBounds(dm, select->getFalseValue(), bindings, count, seen, rootDescriptor);
    return a && b;
  }
  auto *call = dyn_cast<CallInst>(handle);
  if (!call) return false;
  if (Opcode(call) == OpCode::AnnotateHandle)
    return RawHandleHasBounds(dm, call->getArgOperand(1), bindings, count, seen, rootDescriptor);
  if (Opcode(call) == OpCode::CreateHandleFromHeap) return true;
  unsigned cls, space, lower;
  if (Opcode(call) == OpCode::CreateHandle) {
    cls = cast<ConstantInt>(call->getArgOperand(1))->getZExtValue();
    unsigned id = cast<ConstantInt>(call->getArgOperand(2))->getZExtValue();
    const auto &resource = cls == unsigned(ResourceClass::SRV) ? dm.GetSRV(id) : dm.GetUAV(id);
    space = resource.GetSpaceID(); lower = resource.GetLowerBound();
  } else if (Opcode(call) == OpCode::CreateHandleFromBinding) {
    auto binding = resource_helper::loadBindingFromConstant(*cast<Constant>(call->getArgOperand(1)));
    cls = binding.resourceClass; space = binding.spaceID; lower = binding.rangeLowerBound;
  } else return false;
  for (size_t i = 0; i < count; ++i) {
    const auto &range = bindings[i];
    if (cls == range.resource_class && space == range.space && lower >= range.base_register &&
        uint64_t(lower) - range.base_register < range.count) {
      if (rootDescriptor && range.table_offset == UINT32_MAX) *rootDescriptor = true;
      return range.table_offset != UINT32_MAX;
    }
  }
  return false;
}

// Keep counter updates outside the bounds guard: overflowing Append still
// increments the hidden counter, but must not publish an out-of-view store.
static void GuardBufferAccess(CallInst *call, Value *condition) {
  auto *before = call->getParent();
  auto *after = before->splitBasicBlock(call->getNextNode(), "scorpi.buffer.end");
  before->getTerminator()->eraseFromParent();
  auto *access = BasicBlock::Create(call->getContext(), "scorpi.buffer.access",
      before->getParent(), after);
  call->removeFromParent();
  access->getInstList().push_back(call);
  BranchInst::Create(after, access);
  BranchInst::Create(access, after, condition, before);
  if (!call->getType()->isVoidTy()) {
    auto *result = PHINode::Create(call->getType(), 2, "scorpi.buffer.result", &*after->begin());
    call->replaceAllUsesWith(result);
    result->addIncoming(call, access);
    result->addIncoming(Constant::getNullValue(call->getType()), before);
  }
}

// Native buffer bounds checks cover the base address, but not the trailing
// components of a vector raw load. Preserve that native load and mask only
// live trailing results; scalar loads and all other resource kinds stay native.
static unsigned RawLoadComponentMask(CallInst *call) {
  unsigned mask = 0;
  std::vector<User *> users(call->user_begin(), call->user_end());
  for (auto *user : users) {
    auto *extract = dyn_cast<ExtractValueInst>(user);
    if (!extract || extract->getNumIndices() != 1) { mask = 14; break; }
    unsigned component = *extract->idx_begin();
    if (component > 0 && component < 4 && !extract->use_empty())
      mask |= 1u << component;
  }
  return mask;
}

// Fixed table slots have an exact descriptor observation in the pipeline key.
// A vector wholly inside a 16-byte block cannot straddle an aligned view end.
static bool RawLoadFitsAlignedBlock(DxilModule &dm, CallInst *call, unsigned mask) {
  if (!mask) return false;
  const unsigned laneBytes =
      call->getType()->getStructElementType(0)->getPrimitiveSizeInBits() / 8;
  if (!laneBytes || laneBytes * 4 > 16) return false;
  auto *handle = dyn_cast<CallInst>(call->getArgOperand(1));
  if (Opcode(handle) == OpCode::AnnotateHandle)
    handle = dyn_cast<CallInst>(handle->getArgOperand(1));
  const auto opcode = Opcode(handle);
  if (opcode != OpCode::CreateHandle && opcode != OpCode::CreateHandleFromBinding)
    return false;
  if (!isa<ConstantInt>(handle->getArgOperand(opcode == OpCode::CreateHandle ? 3 : 2)))
    return false;
  return MaskedValueIsZero(call->getArgOperand(2), APInt(32, 15),
      dm.GetModule()->getDataLayout());
}

static void BoundRawLoadComponents(DxilModule &dm, CallInst *call) {
  const unsigned mask = RawLoadComponentMask(call);
  if (!mask) return;
  std::vector<User *> users(call->user_begin(), call->user_end());
  IRBuilder<> b(call->getNextNode());
  auto *dimensions = b.CreateCall(dm.GetOP()->GetOpFunc(OpCode::GetDimensions, b.getVoidTy()),
      {b.getInt32(unsigned(OpCode::GetDimensions)), call->getArgOperand(1), UndefValue::get(b.getInt32Ty())});
  auto *size = b.CreateExtractValue(dimensions, 0);
  auto *offset = call->getArgOperand(2);
  auto *inRange = b.CreateICmpULT(offset, size);
  auto *remaining = b.CreateSub(size, offset);
  const unsigned bytes = call->getType()->getStructElementType(0)->getPrimitiveSizeInBits() / 8;
  Value *result = call;
  for (unsigned c = 1; c < 4; ++c) if (mask & (1u << c)) {
    auto *value = b.CreateExtractValue(call, c);
    auto *valid = b.CreateAnd(inRange, b.CreateICmpUGE(remaining, b.getInt32((c + 1) * bytes)));
    result = b.CreateInsertValue(result,
        b.CreateSelect(valid, value, Constant::getNullValue(value->getType())), c);
  }
  for (auto *user : users) user->replaceUsesOfWith(call, result);
}

// Metal permits preserving FP32 subnormals; Direct3D's default math does not.
// The renderer opts in after measuring its device. Preserve raw data users,
// share canonical values, and leave explicit preserve/FP16/FP64 untouched.
static bool FlushFp32Math(DxilModule &dm, uint32_t options) {
  // Converted trig may return a tiny input unchanged, bypassing the GPU's
  // arithmetic FTZ behavior. Its inputs need canonicalization on every device.
  struct Math { Instruction *inst; unsigned first, count; bool output; };
  std::vector<Math> math;
  for (auto &f : *dm.GetModule()) {
    if (f.hasFnAttribute("fp32-denorm-mode") &&
        f.getFnAttribute("fp32-denorm-mode").getValueAsString() == "preserve") continue;
    for (auto &block : f) for (auto &inst : block) {
      if ((options & SCORPI_SHADER_FLUSH_FP32_COMPARISON_INPUTS) &&
          isa<FCmpInst>(inst) &&
          inst.getOperand(0)->getType()->getScalarType()->isFloatTy())
        math.push_back({&inst, 0, 2, false});
      const bool trig = Opcode(&inst) == OpCode::Sin || Opcode(&inst) == OpCode::Cos;
      if ((!(options & SCORPI_SHADER_FLUSH_FP32_ARITHMETIC) && !trig) ||
          !inst.getType()->getScalarType()->isFloatTy()) continue;
      switch (inst.getOpcode()) {
      case Instruction::FSub:
        // LLVM represents sign-only negation as -0 - x. DXBC MOV source
        // modifiers preserve subnormals, so leave that bit operation intact.
        if (auto *zero = dyn_cast<ConstantFP>(inst.getOperand(0)))
          if (zero->isZero() && zero->isNegative()) continue;
        LLVM_FALLTHROUGH;
      case Instruction::FAdd: case Instruction::FMul:
      case Instruction::FDiv: case Instruction::FRem:
        math.push_back({&inst, 0, 2, true});
        break;
      case Instruction::Call: {
        const auto op = Opcode(&inst);
        if (op == OpCode::NumOpCodes || op == OpCode::FAbs) break;
        const auto cls = OP::GetOpCodeClass(op);
        if (cls != OpCodeClass::Unary && cls != OpCodeClass::Binary &&
            cls != OpCodeClass::Tertiary && cls != OpCodeClass::Dot2 &&
            cls != OpCodeClass::Dot3 && cls != OpCodeClass::Dot4) break;
        // With flushed inputs these operations cannot produce subnormals.
        const bool bounded = op == OpCode::Round_ne || op == OpCode::Round_ni ||
            op == OpCode::Round_pi || op == OpCode::Round_z || op == OpCode::Frc ||
            op == OpCode::Log || op == OpCode::Sqrt || op == OpCode::Rsqrt ||
            op == OpCode::Saturate || op == OpCode::FMin || op == OpCode::FMax ||
            op == OpCode::Sin || op == OpCode::Cos;
        math.push_back({&inst, 1, cast<CallInst>(&inst)->getNumArgOperands() - 1, !bounded});
        break;
      }
      default: break;
      }
    }
  }
  bool changed = false;
  std::map<Value *, Value *> canonical;
  auto flush = [&](Value *value) -> Value * {
    auto found = canonical.find(value);
    if (found != canonical.end()) return found->second;
    Instruction *position = nullptr;
    if (auto *definition = dyn_cast<Instruction>(value))
      position = isa<PHINode>(definition) ? &*definition->getParent()->getFirstInsertionPt() :
          definition->getNextNode();
    else if (auto *argument = dyn_cast<Argument>(value))
      position = &*argument->getParent()->getEntryBlock().getFirstInsertionPt();
    IRBuilder<> b(dm.GetModule()->getContext());
    if (position) b.SetInsertPoint(position);
    auto *type = value->getType()->isVectorTy() ?
        static_cast<Type *>(VectorType::get(b.getInt32Ty(), value->getType()->getVectorNumElements())) :
        b.getInt32Ty();
    auto *bits = b.CreateBitCast(value, type);
    auto *magnitude = b.CreateAnd(bits, ConstantInt::get(type, 0x7fffffff));
    auto *subnormal = b.CreateICmpULT(magnitude, ConstantInt::get(type, 0x00800000));
    auto *sign = b.CreateAnd(bits, ConstantInt::get(type, 0x80000000));
    auto *result = b.CreateBitCast(b.CreateSelect(subnormal, sign, bits), value->getType());
    canonical.emplace(value, result);
    canonical.emplace(result, result);
    changed |= result != value;
    return result;
  };
  // Canonicalize results first so consumers reuse them, including across PHIs
  // and backedges. Snapshot users before creating the canonicalization itself.
  for (auto &item : math) {
    if (!item.inst->getType()->getScalarType()->isFloatTy()) continue;
    if (!item.output) { canonical.emplace(item.inst, item.inst); continue; }
    std::vector<User *> users(item.inst->user_begin(), item.inst->user_end());
    auto *result = flush(item.inst);
    for (auto *user : users) user->replaceUsesOfWith(item.inst, result);
  }
  for (auto &item : math) for (unsigned i = item.first; i < item.first + item.count; ++i) {
    auto *value = item.inst->getOperand(i);
    if (value->getType()->getScalarType()->isFloatTy())
      item.inst->setOperand(i, flush(value));
  }
  return changed;
}

// D3D unsigned division produces all ones for both outputs on a zero divisor.
// Native division/remainder do not consistently preserve that result. Leave
// proven nonzero divisors and shaders without these operations untouched.
static bool LowerUnsignedDivisionZero(DxilModule &dm) {
  std::vector<BinaryOperator *> divisions;
  for (auto &function : *dm.GetModule()) for (auto &block : function)
    for (auto &instruction : block)
      if ((instruction.getOpcode() == Instruction::URem || instruction.getOpcode() == Instruction::UDiv) &&
          instruction.getType()->isIntegerTy(32) &&
          !isKnownNonZero(instruction.getOperand(1), dm.GetModule()->getDataLayout()))
        divisions.push_back(cast<BinaryOperator>(&instruction));
  for (auto *division : divisions) {
    IRBuilder<> b(division);
    auto *divisor = division->getOperand(1);
    auto *zero = b.CreateICmpEQ(divisor, b.getInt32(0));
    // Do not feed zero to LLVM's undefined operation, including after native
    // optimization/speculation. Ordinary nonzero arithmetic remains native.
    auto *safeDivisor = b.CreateSelect(zero, b.getInt32(1), divisor);
    auto *value = b.CreateBinOp(Instruction::BinaryOps(division->getOpcode()), division->getOperand(0), safeDivisor);
    division->replaceAllUsesWith(b.CreateSelect(zero, b.getInt32(UINT32_MAX), value));
    division->eraseFromParent();
  }
  return !divisions.empty();
}

// The native converter rejects IsNormal. Classify the IEEE exponent with
// integer operations so fast-math and denormal modes cannot change the result.
static bool LowerIsNormal(DxilModule &dm) {
  std::vector<CallInst *> calls;
  for (auto &function : *dm.GetModule()) for (auto &block : function)
    for (auto &instruction : block)
      if (Opcode(&instruction) == OpCode::IsNormal)
        calls.push_back(cast<CallInst>(&instruction));
  for (auto *call : calls) {
    auto *value = call->getArgOperand(1);
    auto *type = value->getType();
    const unsigned width = type->isHalfTy() ? 16 : type->isFloatTy() ? 32 : type->isDoubleTy() ? 64 : 0;
    if (!width) throw std::runtime_error("unsupported IsNormal operand type");
    const unsigned fraction = width == 16 ? 10 : width == 32 ? 23 : 52;
    const uint64_t unit = uint64_t(1) << fraction;
    const uint64_t mask = ((uint64_t(1) << (width - fraction - 1)) - 1) << fraction;
    IRBuilder<> b(call);
    auto *integer = IntegerType::get(call->getContext(), width);
    auto *exponent = b.CreateAnd(b.CreateBitCast(value, integer), ConstantInt::get(integer, mask));
    // Unsigned subtraction wraps exponent zero above the accepted interval.
    auto *normal = b.CreateICmpULT(b.CreateSub(exponent, ConstantInt::get(integer, unit)),
        ConstantInt::get(integer, mask - unit));
    call->replaceAllUsesWith(normal);
    call->eraseFromParent();
  }
  return !calls.empty();
}

// Native converted Sin/Cos return zero for nonfinite inputs, including with
// DisableNanInfOptimization. Preserve native finite arithmetic; share one
// integer classification across Sin/Cos using the same SSA input. Integer
// classification remains valid even when the original shader permits fast math.
// Native Htan overflows for large positive inputs. Bound those inputs where
// tanh already rounds to one, retaining native arithmetic for ordinary values.
static bool FixNonfiniteTrig(DxilModule &dm) {
  std::vector<CallInst *> calls;
  for (auto &f : *dm.GetModule()) for (auto &block : f) for (auto &inst : block)
    if (auto *call = dyn_cast<CallInst>(&inst))
      if ((call->getType()->isFloatTy() &&
              (Opcode(call) == OpCode::Sin || Opcode(call) == OpCode::Cos ||
                  Opcode(call) == OpCode::Htan)) ||
          (call->getType()->isHalfTy() && Opcode(call) == OpCode::Htan))
        calls.push_back(call);
  std::map<Value *, Value *> nonfinite;
  for (auto *call : calls) {
    auto *value = call->getArgOperand(1);
    if (Opcode(call) == OpCode::Htan) {
      IRBuilder<> b(call);
      const bool half = value->getType()->isHalfTy();
      auto *integer = half ? b.getInt16Ty() : b.getInt32Ty();
      auto *bits = b.CreateBitCast(value, integer);
      auto *above = b.CreateICmpUGT(bits,
          ConstantInt::get(integer, half ? 0x4c00u : 0x41800000u));
      auto *notNan = b.CreateICmpULE(bits,
          ConstantInt::get(integer, half ? 0x7c00u : 0x7f800000u));
      call->setArgOperand(1, b.CreateSelect(b.CreateAnd(above, notNan),
          ConstantFP::get(value->getType(), 16.0), value));
      continue;
    }
    auto found = nonfinite.find(value);
    if (found == nonfinite.end()) {
      Instruction *position = call;
      if (auto *definition = dyn_cast<Instruction>(value))
        position = isa<PHINode>(definition) ? &*definition->getParent()->getFirstInsertionPt() :
            definition->getNextNode();
      else if (auto *argument = dyn_cast<Argument>(value))
        position = &*argument->getParent()->getEntryBlock().getFirstInsertionPt();
      IRBuilder<> b(position);
      auto *bits = b.CreateBitCast(value, b.getInt32Ty());
      auto *magnitude = b.CreateAnd(bits, b.getInt32(0x7fffffff));
      found = nonfinite.emplace(value, b.CreateICmpUGE(magnitude, b.getInt32(0x7f800000))).first;
    }
    std::vector<User *> users(call->user_begin(), call->user_end());
    IRBuilder<> b(call->getNextNode());
    auto *nan = ConstantFP::get(dm.GetModule()->getContext(), APFloat::getQNaN(APFloat::IEEEsingle));
    auto *result = b.CreateSelect(found->second, nan, call);
    for (auto *user : users) user->replaceUsesOfWith(call, result);
  }
  return !calls.empty();
}

// The native converter treats IMul's high half as unsigned and aborts on UMul.
// Carry/borrow instructions are also unsupported; use add/sub and comparisons.
// Express the exact signed/unsigned product using native integer arithmetic.
// DXIL's two-result order is high, low (unlike SPIR-V's low, high).
static bool LowerExtendedIntegerArithmetic(DxilModule &dm) {
  std::vector<CallInst *> calls;
  for (auto &f : *dm.GetModule()) for (auto &block : f) for (auto &inst : block)
    if (auto *call = dyn_cast<CallInst>(&inst))
      if (Opcode(call) == OpCode::IMul || Opcode(call) == OpCode::UMul ||
          Opcode(call) == OpCode::UAddc || Opcode(call) == OpCode::USubb ||
          ((Opcode(call) == OpCode::FirstbitHi || Opcode(call) == OpCode::FirstbitSHi) &&
           call->getArgOperand(1)->getType()->isIntegerTy(16)))
        calls.push_back(call);
  for (auto *call : calls) {
    IRBuilder<> b(call);
    const auto op = Opcode(call);
    if (op == OpCode::FirstbitHi || op == OpCode::FirstbitSHi) {
      // Native conversion of the i16 overload emits an ill-typed AIR binary
      // operation. Widen only these overloads, preserving DXIL's leading-bit
      // count and all-zero/all-sign-bit sentinel before the HLSL index fixup.
      auto *input = call->getArgOperand(1);
      input = op == OpCode::FirstbitSHi ? b.CreateSExt(input, b.getInt32Ty()) :
          b.CreateZExt(input, b.getInt32Ty());
      auto *wide = b.CreateCall(dm.GetOP()->GetOpFunc(op, b.getInt32Ty()),
          {b.getInt32(static_cast<unsigned>(op)), input});
      auto *count = b.CreateSub(wide, b.getInt32(16));
      call->replaceAllUsesWith(b.CreateSelect(b.CreateICmpEQ(wide, b.getInt32(-1)), wide, count));
      call->eraseFromParent();
      continue;
    }
    auto *a = call->getArgOperand(1), *c = call->getArgOperand(2);
    if (Opcode(call) == OpCode::UAddc || Opcode(call) == OpCode::USubb) {
      const bool add = Opcode(call) == OpCode::UAddc;
      auto *value = add ? b.CreateAdd(a, c) : b.CreateSub(a, c);
      auto *flag = b.CreateICmpULT(add ? value : a, add ? a : c);
      auto *pair = b.CreateInsertValue(UndefValue::get(call->getType()), value, 0);
      call->replaceAllUsesWith(b.CreateInsertValue(pair, flag, 1));
      call->eraseFromParent();
      continue;
    }
    const bool isSigned = Opcode(call) == OpCode::IMul;
    auto extend = [&](Value *value) {
      return isSigned ? b.CreateSExt(value, b.getInt64Ty()) :
          b.CreateZExt(value, b.getInt64Ty());
    };
    auto *product = b.CreateMul(extend(a), extend(c));
    auto *high = b.CreateTrunc(b.CreateLShr(product, b.getInt64(32)), b.getInt32Ty());
    auto *low = b.CreateTrunc(product, b.getInt32Ty());
    auto *pair = b.CreateInsertValue(UndefValue::get(call->getType()), high, 0);
    call->replaceAllUsesWith(b.CreateInsertValue(pair, low, 1));
    call->eraseFromParent();
  }
  if (!calls.empty()) {
    // Eliminate unused halves and fold low-only products back to i32.
    legacy::PassManager cleanup;
    cleanup.add(createInstructionCombiningPass());
    cleanup.run(*dm.GetModule());
    dm.CollectShaderFlagsForModule();
  }
  return !calls.empty();
}

static bool LowerLargeDxbcTailCalls(DxilModule &dm) {
  struct Helper {
    size_t instructions = 0;
    std::vector<CallInst *> calls;
    std::array<size_t, 32> expanded{};
  };
  std::map<Function *, Helper> helpers;
  for (auto &function : *dm.GetModule())
    if (function.hasLocalLinkage() && !function.isDeclaration() &&
        function.arg_empty() && function.getReturnType()->isVoidTy() &&
        (function.getName().startswith("dx.fb.") ||
         function.getName().startswith("dx.label.")))
      helpers.emplace(&function, Helper{});
  if (helpers.empty()) return false;
  for (auto &item : helpers) {
    for (auto &block : *item.first) for (auto &instruction : block) {
      auto *call = dyn_cast<CallInst>(&instruction);
      if (call && helpers.count(call->getCalledFunction())) item.second.calls.push_back(call);
      else ++item.second.instructions;
    }
  }
  // Bound prospective native inlining, not source size or recording capacity.
  // Shared bodies keep large call trees linear instead of rejecting the shader.
  constexpr size_t limit = 65536;
  for (unsigned depth = 0; depth < 32; ++depth)
    for (auto &item : helpers) {
      size_t size = std::min(limit, item.second.instructions);
      if (depth) for (auto *call : item.second.calls)
        size = std::min(limit, size + helpers.at(call->getCalledFunction()).expanded[depth - 1]);
      item.second.expanded[depth] = size;
    }
  auto isTail = [](CallInst *call) {
    Instruction *next = call->getNextNode();
    std::set<BasicBlock *> visited;
    while (next) {
      if (auto *ret = dyn_cast<ReturnInst>(next)) return !ret->getReturnValue();
      auto *branch = dyn_cast<BranchInst>(next);
      if (!branch || !branch->isUnconditional() || !visited.insert(branch->getSuccessor(0)).second)
        return false;
      next = &branch->getSuccessor(0)->front();
    }
    return false;
  };
  std::vector<CallInst *> roots;
  for (auto &function : *dm.GetModule()) {
    if (helpers.count(&function)) continue;
    for (auto &block : function) for (auto &instruction : block) {
      auto *call = dyn_cast<CallInst>(&instruction);
      auto helper = helpers.find(call ? call->getCalledFunction() : nullptr);
      if (helper != helpers.end() && helper->second.expanded[31] >= limit) roots.push_back(call);
    }
  }
  bool changed = false;
  for (auto *root : roots) {
    std::set<Function *> reached;
    std::vector<Function *> pending{root->getCalledFunction()};
    bool eligible = true;
    while (!pending.empty() && eligible) {
      auto *function = pending.back(); pending.pop_back();
      if (!reached.insert(function).second) continue;
      for (auto &block : *function) for (auto &instruction : block)
        if (auto *alloca = dyn_cast<AllocaInst>(&instruction))
          if (!isa<ConstantInt>(alloca->getArraySize())) eligible = false;
      for (auto *call : helpers.at(function).calls) {
        if (!isTail(call)) { eligible = false; break; }
        pending.push_back(call->getCalledFunction());
      }
    }
    if (!eligible) continue;
    auto *owner = root->getParent()->getParent();
    auto *before = root->getParent();
    auto *after = before->splitBasicBlock(root->getNextNode(), "dx.tail.continue");
    std::map<std::pair<Function *, unsigned>, BasicBlock *> entries;
    std::function<BasicBlock *(Function *, unsigned)> clone = [&](Function *function, unsigned depth) {
      auto key = std::make_pair(function, depth);
      auto found = entries.find(key);
      if (found != entries.end()) return found->second;
      ValueToValueMapTy values;
      std::vector<BasicBlock *> blocks;
      for (auto &block : *function) {
        auto *copy = CloneBasicBlock(&block, values, ".tail", owner);
        values[&block] = copy;
        blocks.push_back(copy);
      }
      auto *entry = cast<BasicBlock>(values[&function->getEntryBlock()]);
      entries.emplace(key, entry);
      std::vector<CallInst *> calls;
      for (auto *block : blocks) {
        for (auto &instruction : *block)
          RemapInstruction(&instruction, values, RF_NoModuleLevelChanges | RF_IgnoreMissingEntries);
        for (auto &instruction : *block) {
          if (auto *call = dyn_cast<CallInst>(&instruction))
            if (helpers.count(call->getCalledFunction())) calls.push_back(call);
        }
      }
      for (auto *block : blocks) {
        for (auto it = block->begin(); it != block->end();) {
          auto &instruction = *it++;
          if (isa<AllocaInst>(instruction))
            instruction.moveBefore(&*owner->getEntryBlock().getFirstInsertionPt());
        }
        if (auto *ret = dyn_cast<ReturnInst>(block->getTerminator())) {
          IRBuilder<> builder(ret); builder.CreateBr(after); ret->eraseFromParent();
        }
      }
      for (auto *call : calls) {
        // DXBC ignores calls when its 32-entry return stack is full. Tail
        // callers have no remaining work, so no runtime stack is necessary.
        auto *target = depth ? clone(call->getCalledFunction(), depth - 1) : after;
        auto *block = call->getParent();
        while (&block->back() != call) block->back().eraseFromParent();
        call->eraseFromParent();
        IRBuilder<>(block).CreateBr(target);
      }
      return entry;
    };
    auto *entry = clone(root->getCalledFunction(), 31);
    root->eraseFromParent();
    before->getTerminator()->eraseFromParent();
    IRBuilder<>(before).CreateBr(entry);
    changed = true;
  }
  if (!changed) return false;
  // Retain helpers still used by other entry points or smaller call graphs.
  std::set<Function *> live;
  std::vector<Function *> pending;
  for (auto &function : *dm.GetModule()) {
    if (helpers.count(&function)) continue;
    for (auto &block : function) for (auto &instruction : block)
      if (auto *call = dyn_cast<CallInst>(&instruction))
        if (helpers.count(call->getCalledFunction())) pending.push_back(call->getCalledFunction());
  }
  while (!pending.empty()) {
    auto *function = pending.back(); pending.pop_back();
    if (!live.insert(function).second) continue;
    for (auto *call : helpers.at(function).calls) pending.push_back(call->getCalledFunction());
  }
  for (auto &item : helpers) if (!live.count(item.first)) item.first->dropAllReferences();
  for (auto &item : helpers) if (!live.count(item.first)) {
    dm.RemoveFunction(item.first);
    item.first->eraseFromParent();
  }
  legacy::PassManager cleanup;
  cleanup.add(createGlobalOptimizerPass());
  cleanup.add(createPromoteMemoryToRegisterPass());
  cleanup.add(createInstructionCombiningPass());
  cleanup.add(createCFGSimplificationPass());
  cleanup.run(*dm.GetModule());
  return true;
}

template <bool interface_helpers>
static bool InlineDxbcSubroutines(DxilModule &dm) {
  std::vector<Function *> subroutines;
  for (auto &function : *dm.GetModule())
    if (function.hasLocalLinkage() && !function.isDeclaration() &&
        (function.getName().startswith("dx.label.") ||
         (interface_helpers && function.getName().startswith("dx.fb."))))
      subroutines.push_back(&function);
  const bool inlinedSubroutines = !subroutines.empty();
  if (inlinedSubroutines) {
    auto legacyCall = [](Value *value) {
      auto *call = dyn_cast_or_null<CallInst>(value);
      auto *function = call ? call->getCalledFunction() : nullptr;
      return function && function->hasLocalLinkage() && !function->isDeclaration() &&
          (function->getName().startswith("dx.label.") ||
           (interface_helpers && function->getName().startswith("dx.fb."))) ? call : nullptr;
    };
    {
      std::vector<std::pair<WeakTrackingVH, unsigned>> pending;
      for (auto &function : *dm.GetModule())
        if (std::find(subroutines.begin(), subroutines.end(), &function) == subroutines.end())
          for (auto &block : function) for (auto &inst : block)
            if (auto *call = legacyCall(&inst)) pending.emplace_back(call, 0);
      while (!pending.empty()) {
        auto item = pending.back(); pending.pop_back();
        auto *call = legacyCall(item.first);
        if (!call) continue;
        // SM4/5 calls are a no-op when their 32-entry return stack is full.
        // Expand per call site: a shared helper can be reached at both the
        // boundary and a shallower depth. No runtime depth tracking is needed.
        if (item.second == 32) {
          call->eraseFromParent();
          continue;
        }
        auto *block = call->getParent();
        auto *previous = call->getPrevNode();
        WeakTrackingVH following(call->getNextNode());
        auto *afterBlock = block->getNextNode();
        InlineFunctionInfo info;
        if (!InlineFunction(call, info, false))
          throw std::runtime_error("cannot inline DXBC subroutine");
        // InlineFunction inserts the cloned body between the original call's
        // neighbours. Track only that interval: maintaining a call graph makes
        // each expansion scan all of the caller's accumulated call edges.
        // A musttail expansion can delete the following return; in that case
        // the original next block still bounds the inserted body.
        auto *inst = previous ? previous->getNextNode() : &block->front();
        while (block != afterBlock) {
          while (inst) {
            if (inst == following) break;
            if (auto *next = legacyCall(inst))
              pending.emplace_back(next, item.second + 1);
            inst = inst->getNextNode();
          }
          if (inst) break;
          block = block->getNextNode();
          if (block == afterBlock) break;
          if (!block) throw std::runtime_error("invalid inlined DXBC subroutine interval");
          inst = &block->front();
        }
      }
    }
    // All reachable call sites are expanded. Drop the original helper bodies
    // together, including references from one now-unused helper to another.
    for (auto *function : subroutines) function->dropAllReferences();
    for (auto *function : subroutines) {
      dm.RemoveFunction(function);
      function->eraseFromParent();
    }
    // DXBC label and interface helpers share the thread's temporary globals.
    // Inline them before native conversion, then promote that storage to SSA.
    // Ordinary shaders never run these passes.
    legacy::PassManager cleanup;
    cleanup.add(createGlobalOptimizerPass());
    cleanup.add(createPromoteMemoryToRegisterPass());
    cleanup.add(createInstructionCombiningPass());
    cleanup.add(createCFGSimplificationPass());
    cleanup.run(*dm.GetModule());
  }
  return inlinedSubroutines;
}

static bool OrderDxbcInterfaceHelpers(DxilModule &dm) {
  std::vector<Function *> helpers, ordered;
  std::map<Function *, unsigned> state;
  for (auto &function : *dm.GetModule()) {
    if (!function.hasLocalLinkage() || function.isDeclaration() ||
        !function.getName().startswith("dx.fb.")) continue;
    helpers.push_back(&function);
    state.emplace(&function, 0);
  }
  if (helpers.size() < 2) return false;

  // MSC's SCC ordering dereferences an unresolved callee when nested DXBC
  // interface bodies precede their callees. Keep native calls and instructions;
  // only serialize their definitions in dependency order.
  std::vector<std::pair<Function *, bool>> pending;
  for (auto *helper : helpers) {
    pending.emplace_back(helper, false);
    while (!pending.empty()) {
      auto item = pending.back(); pending.pop_back();
      auto &visit = state.at(item.first);
      if (visit == 2) continue;
      if (item.second) {
        visit = 2;
        ordered.push_back(item.first);
        continue;
      }
      // Reordering cannot resolve a recursive component. Preserve that graph.
      if (visit == 1) return false;
      visit = 1;
      pending.emplace_back(item.first, true);
      for (auto &block : *item.first) for (auto &instruction : block) {
        auto *call = dyn_cast<CallInst>(&instruction);
        auto callee = state.find(call ? call->getCalledFunction() : nullptr);
        if (callee != state.end() && callee->second != 2)
          pending.emplace_back(callee->first, false);
      }
    }
  }
  if (ordered == helpers) return false;
  auto &functions = dm.GetModule()->getFunctionList();
  Module::iterator after(helpers.back()); ++after;
  for (auto *function : ordered) functions.splice(after, functions, function);
  return true;
}

bool ScorpiInlineDxbcSubroutines(DxilModule &dm) {
  // Native conversion handles interface functions without flattening them.
  const bool sharedTailCalls = LowerLargeDxbcTailCalls(dm);
  return InlineDxbcSubroutines<false>(dm) || sharedTailCalls;
}

bool ScorpiInlineDxbcCaptureSubroutines(DxilModule &dm) {
  const bool sharedTailCalls = LowerLargeDxbcTailCalls(dm);
  return InlineDxbcSubroutines<true>(dm) || sharedTailCalls;
}

namespace {
bool InlineHullAtomicPatchConstants(DxilModule &dm) {
  if (!dm.GetShaderModel()->IsHS()) return false;
  auto *control = dm.GetEntryFunction();
  auto *patch = dm.GetPatchConstantFunction();
  if (!control || !patch || patch->hasFnAttribute(Attribute::AlwaysInline)) return false;
  auto compareExchange = [](Function *function) {
    for (auto &block : *function) for (auto &inst : block)
      if (Opcode(dyn_cast<CallInst>(&inst)) == OpCode::AtomicCompareExchange) return true;
    return false;
  };
  if (!compareExchange(control) || !compareExchange(patch)) return false;
  // MSC caches cmpxchg's private temporary by hull entry, sharing it across
  // control-point and patch-constant functions. Inline the latter in native
  // lowering so that storage remains in one function before AIR is written.
  patch->removeFnAttr(Attribute::NoInline);
  patch->addFnAttr(Attribute::AlwaysInline);
  return true;
}

bool PromoteStaticIndexableTemps(DxilModule &dm) {
  std::vector<Function *> functions;
  for (auto &function : *dm.GetModule()) {
    if (function.isDeclaration()) continue;
    for (auto &inst : function.getEntryBlock()) {
      auto *array = dyn_cast<AllocaInst>(&inst);
      if (!array || !array->getName().startswith("dx.v32.x")) continue;
      auto *type = dyn_cast<ArrayType>(array->getAllocatedType());
      if (!type || !type->getElementType()->isIntegerTy(32)) continue;
      bool promotable = !array->use_empty();
      for (auto *user : array->users()) {
        auto *index = dyn_cast<GetElementPtrInst>(user);
        if (!index || index->getNumIndices() != 2) { promotable = false; break; }
        auto *first = dyn_cast<ConstantInt>(index->getOperand(1));
        auto *element = dyn_cast<ConstantInt>(index->getOperand(2));
        if (!first || !first->isZero() || !element || element->getValue().uge(type->getNumElements())) {
          promotable = false; break;
        }
        for (auto *access : index->users()) {
          if (auto *load = dyn_cast<LoadInst>(access)) {
            if (load->isSimple()) continue;
          } else if (auto *store = dyn_cast<StoreInst>(access)) {
            if (store->isSimple() && store->getPointerOperand() == index) continue;
          }
          promotable = false; break;
        }
        if (!promotable) break;
      }
      if (promotable) { functions.push_back(&function); break; }
    }
  }
  if (functions.empty()) return false;
  // Use DXC's DXIL-linker SROA/mem2reg sequence before MSC sees a large
  // constant-indexed DXBC temporary array. Its alloca instcombine path can
  // otherwise take minutes walking tens of thousands of uses.
  legacy::FunctionPassManager passes(dm.GetModule());
  passes.add(createSROAPass(false, false));
  passes.add(createPromoteMemoryToRegisterPass());
  passes.doInitialization();
  bool changed = false;
  for (auto *function : functions) changed |= passes.run(*function);
  passes.doFinalization();
  return changed;
}

bool LowerDynamicDomainInputs(DxilModule &dm) {
  if (!dm.GetShaderModel()->IsDS()) return false;
  std::vector<CallInst *> loads;
  for (auto &function : *dm.GetModule()) for (auto &block : function) for (auto &inst : block)
    if (auto *call = dyn_cast<CallInst>(&inst))
      if (Opcode(call) == OpCode::LoadInput && !isa<ConstantInt>(call->getArgOperand(2)))
        loads.push_back(call);
  // MSC emits an ill-typed GEP from the control-point struct for a dynamic
  // signature row. Constant-row loads keep its native struct addressing valid.
  // Use balanced selects: native mesh compilation also crashes on the switch
  // form with a dynamic control-point index. Static-row inputs stay untouched.
  for (auto *call : loads) {
    auto *id = dyn_cast<ConstantInt>(call->getArgOperand(1));
    if (!id) throw std::runtime_error("dynamic domain input signature ID");
    const auto &element = dm.GetInputSignature().GetElement(unsigned(id->getZExtValue()));
    IRBuilder<> at(call);
    std::vector<Value *> rows;
    for (unsigned row = 0; row < element.GetRows(); ++row) {
      auto *load = cast<CallInst>(call->clone());
      load->setArgOperand(2, at.getInt32(row));
      load->insertBefore(call);
      rows.push_back(load);
    }
    if (rows.empty()) throw std::runtime_error("empty domain input signature");
    std::function<Value *(unsigned, unsigned)> select = [&](unsigned first, unsigned end) -> Value * {
      if (end - first == 1) return rows[first];
      const unsigned middle = first + (end - first) / 2;
      auto *left = select(first, middle), *right = select(middle, end);
      return at.CreateSelect(at.CreateICmpULT(call->getArgOperand(2), at.getInt32(middle)), left, right);
    };
    auto *value = at.CreateSelect(at.CreateICmpULT(call->getArgOperand(2), at.getInt32(rows.size())),
        select(0, rows.size()), Constant::getNullValue(call->getType()));
    call->replaceAllUsesWith(value);
    call->eraseFromParent();
  }
  return !loads.empty();
}

bool WidenMinimumPrecisionIO(DxilModule &dm) {
  // Minimum precision permits a wider interface. MSC's stage-in/position
  // lowering emits invalid AIR for f16 interfaces and invalid pipelines for
  // signed i16 interfaces. Keep the shader's arithmetic precision and convert only at
  // the interface; explicit native 16-bit shaders retain their exact ABI.
  if (!dm.m_ShaderFlags.GetLowPrecisionPresent() ||
      dm.m_ShaderFlags.GetUseNativeLowPrecision()) return false;
  using Types = std::map<unsigned, CompType>;
  Types inputs, outputs, patches;
  auto widen = [](DxilSignature &signature, Types &types) {
    for (auto &element : signature.GetElements()) {
      auto type = element->GetCompType();
      if (!(type == CompType::getF16()) && !(type == CompType::getI16())) continue;
      types.emplace(element->GetID(), type);
      element->SetCompType(type.GetBaseCompType());
    }
  };
  widen(dm.GetInputSignature(), inputs);
  widen(dm.GetOutputSignature(), outputs);
  widen(dm.GetPatchConstOrPrimSignature(), patches);
  if (inputs.empty() && outputs.empty() && patches.empty()) return false;
  std::vector<CallInst *> calls;
  for (auto &f : *dm.GetModule()) for (auto &block : f) for (auto &inst : block)
    if (auto *call = dyn_cast<CallInst>(&inst)) {
      auto op = Opcode(call);
      if (op == OpCode::LoadInput || op == OpCode::LoadOutputControlPoint ||
          op == OpCode::LoadPatchConstant || op == OpCode::StoreOutput ||
          op == OpCode::StorePatchConstant) calls.push_back(call);
    }
  for (auto *call : calls) {
    auto op = Opcode(call);
    const auto &types = op == OpCode::LoadInput ? inputs :
        (op == OpCode::LoadPatchConstant || op == OpCode::StorePatchConstant) ? patches : outputs;
    auto *id = dyn_cast<ConstantInt>(call->getArgOperand(1));
    if (!id) throw std::runtime_error("dynamic minimum-precision signature ID");
    auto selected = types.find(unsigned(id->getZExtValue()));
    if (selected == types.end()) continue;
    IRBuilder<> at(call);
    bool floating = selected->second == CompType::getF16();
    Type *wide = floating ? at.getFloatTy() : at.getInt32Ty();
    SmallVector<Value *, 8> args;
    for (auto &arg : call->arg_operands()) args.push_back(arg);
    const bool store = op == OpCode::StoreOutput || op == OpCode::StorePatchConstant;
    if (store) {
      auto *value = args[4];
      args[4] = floating ? at.CreateFPExt(value, wide) : at.CreateSExt(value, wide);
    }
    auto *replacement = at.CreateCall(dm.GetOP()->GetOpFunc(op, wide), args);
    replacement->setDebugLoc(call->getDebugLoc());
    if (!store) {
      auto *value = floating ? at.CreateFPTrunc(replacement, call->getType()) :
          at.CreateTrunc(replacement, call->getType());
      call->replaceAllUsesWith(value);
    }
    call->eraseFromParent();
  }
  return true;
}

bool RoundMinimumPrecisionConversions(DxilModule &dm) {
  if (!dm.m_ShaderFlags.GetLowPrecisionPresent() ||
      dm.m_ShaderFlags.GetUseNativeLowPrecision()) return false;
  std::vector<FPTruncInst *> casts;
  for (auto &f : *dm.GetModule()) for (auto &block : f) for (auto &inst : block)
    if (auto *cast = dyn_cast<FPTruncInst>(&inst))
      if (cast->getSrcTy()->isFloatTy() && cast->getDestTy()->isHalfTy()) casts.push_back(cast);
  // D3D11.3 3.2.2 and 7.20.3.4 require round-to-zero when narrowing.
  // LLVM fptrunc uses nearest-even; the legacy DXIL conversion carries the
  // required native rounding mode without changing half arithmetic or native16.
  for (auto *cast : casts) {
    IRBuilder<> at(cast);
    auto *bits = at.CreateCall(dm.GetOP()->GetOpFunc(OpCode::LegacyF32ToF16, at.getFloatTy()),
        {at.getInt32(unsigned(OpCode::LegacyF32ToF16)), cast->getOperand(0)});
    auto *value = at.CreateBitCast(at.CreateTrunc(bits, at.getInt16Ty()), at.getHalfTy());
    cast->replaceAllUsesWith(value);
    cast->eraseFromParent();
  }
  return !casts.empty();
}

bool PreserveHalfRoundingInputs(DxilModule &dm) {
  bool changed = false;
  for (auto &function : *dm.GetModule()) for (auto &block : function) for (auto &inst : block) {
    auto *call = dyn_cast<CallInst>(&inst);
    if (Opcode(call) != OpCode::Round_ni || !call->getType()->isHalfTy()) continue;
    auto *input = dyn_cast<Instruction>(call->getArgOperand(1));
    auto *math = dyn_cast_or_null<FPMathOperator>(input);
    if (!math || !math->getFastMathFlags().any()) continue;
    // MSC can reassociate half arithmetic across floor: an input that rounds
    // to 1.0 then produces 0. Preserve this rounding boundary without changing
    // unrelated arithmetic or promoting the shader to full precision.
    input->copyFastMathFlags(FastMathFlags());
    changed = true;
  }
  return changed;
}

bool PreserveMinimumPrecisionNonfiniteConstants(DxilModule &dm) {
  if (!dm.m_ShaderFlags.GetLowPrecisionPresent() ||
      dm.m_ShaderFlags.GetUseNativeLowPrecision()) return false;
  bool changed = false;
  for (auto &function : *dm.GetModule()) for (auto &block : function) for (auto &inst : block) {
    auto *math = dyn_cast<FPMathOperator>(&inst);
    if (!math || !inst.getType()->isHalfTy() ||
        !(math->hasUnsafeAlgebra() || math->hasNoInfs() || math->hasNoNaNs())) continue;
    bool nonfinite = false;
    for (auto &operand : inst.operands())
      if (auto *constant = dyn_cast<ConstantFP>(operand))
        nonfinite |= !constant->getValueAPF().isFinite();
    if (!nonfinite) continue;
    // Minimum-precision constant folding can introduce infinity. Keeping
    // nnan/ninf/fast on that operation lets native compilation discard it.
    // Preserve the other permissions and leave finite operations unchanged.
    FastMathFlags flags;
    if (math->hasNoSignedZeros()) flags.setNoSignedZeros();
    if (math->hasAllowReciprocal()) flags.setAllowReciprocal();
    inst.copyFastMathFlags(flags);
    changed = true;
  }
  return changed;
}

bool RetypeFlatFloatInputs(DxilModule &dm) {
  // Native flat float varyings may clamp infinities during rasterization.
  // Integer varyings carry the same register bits without interpolation.
  if (!dm.GetShaderModel()->IsPS()) return false;
  std::set<unsigned> ids;
  for (auto &element : dm.GetInputSignature().GetElements()) {
    if (element->GetKind() == SemanticKind::Arbitrary &&
        element->GetCompType() == CompType::getF32() &&
        element->GetInterpolationMode()->IsConstant()) {
      ids.insert(element->GetID());
      element->SetCompType(CompType::getU32());
    }
  }
  if (ids.empty()) return false;
  std::vector<CallInst *> loads;
  for (auto &f : *dm.GetModule()) for (auto &block : f) for (auto &inst : block)
    if (auto *call = dyn_cast<CallInst>(&inst))
      if (Opcode(call) == OpCode::LoadInput) loads.push_back(call);
  for (auto *call : loads) {
    auto *id = dyn_cast<ConstantInt>(call->getArgOperand(1));
    if (!id) throw std::runtime_error("dynamic flat input signature ID");
    if (!ids.count(unsigned(id->getZExtValue()))) continue;
    IRBuilder<> at(call);
    SmallVector<Value *, 8> args;
    for (auto &arg : call->arg_operands()) args.push_back(arg);
    auto *load = at.CreateCall(dm.GetOP()->GetOpFunc(OpCode::LoadInput, at.getInt32Ty()), args);
    load->setDebugLoc(call->getDebugLoc());
    call->replaceAllUsesWith(at.CreateBitCast(load, call->getType()));
    call->eraseFromParent();
  }
  return true;
}

bool QuantizeUnorm24Depth(DxilModule &dm, bool defer) {
  if (!dm.GetShaderModel()->IsPS()) return false;
  unsigned depthID = UINT32_MAX;
  for (auto &element : dm.GetOutputSignature().GetElements()) {
    const auto kind = element->GetKind();
    if (kind == SemanticKind::Depth || kind == SemanticKind::DepthLessEqual ||
        kind == SemanticKind::DepthGreaterEqual) {
      depthID = element->GetID();
      // Rounding can cross the conservative-depth bound by half a D24 step.
      element->Initialize("SV_Depth", CompType::getF32(), DXIL::InterpolationMode::Undefined,
                          1, 1, Semantic::kUndefinedRow, Semantic::kUndefinedCol, depthID, {0});
      element->SetKind(SemanticKind::Depth);
    }
  }
  const auto quantize = [&](IRBuilder<> &b, Value *value) -> Value * {
    auto f = [&](double x) { return ConstantFP::get(b.getFloatTy(), x); };
    value = b.CreateSelect(b.CreateFCmpOGT(value, f(0)), value, f(0));
    value = b.CreateSelect(b.CreateFCmpOLT(value, f(1)), value, f(1));
    // Split x*(2^24-1) so the product cannot round away the half-step.
    auto *scaled = b.CreateFMul(value, f(16777216));
    auto *code = b.CreateFPToUI(scaled, b.getInt32Ty());
    auto *fraction = b.CreateFSub(scaled, b.CreateUIToFP(code, b.getFloatTy()));
    auto *delta = b.CreateFSub(fraction, value);
    code = b.CreateAdd(code, b.CreateZExt(b.CreateFCmpOGE(delta, f(.5)), b.getInt32Ty()));
    code = b.CreateSub(code, b.CreateZExt(b.CreateFCmpOLT(delta, f(-.5)), b.getInt32Ty()));
    // For every nonzero 24-bit code, correctly rounded code/(2^24-1)
    // is the next binary32 value above code/2^24. Keep transfers bit-exact.
    auto *normalized = b.CreateFMul(b.CreateUIToFP(code, b.getFloatTy()), f(0x1p-24));
    auto *bits = b.CreateAdd(b.CreateBitCast(normalized, b.getInt32Ty()),
        b.CreateZExt(b.CreateICmpNE(code, b.getInt32(0)), b.getInt32Ty()));
    return b.CreateBitCast(bits, b.getFloatTy());
  };
  if (depthID != UINT32_MAX) {
    if(defer)return true;
    for (auto &function : *dm.GetModule()) for (auto &block : function)
      for (auto &instruction : block)
        if (auto *call = dyn_cast<CallInst>(&instruction))
          if (Opcode(call) == OpCode::StoreOutput &&
              call->getArgOperand(1) == ConstantInt::get(Type::getInt32Ty(function.getContext()), depthID)) {
            IRBuilder<> b(call);
            call->setArgOperand(4, quantize(b, call->getArgOperand(4)));
          }
    return true;
  }
  unsigned positionID = UINT32_MAX, row = 0;
  for (const auto &element : dm.GetInputSignature().GetElements()) {
    if (element->GetKind() == SemanticKind::Position) positionID = element->GetID();
    if (element->IsAllocated()) row = std::max(row, element->GetStartRow() + element->GetRows());
  }
  if (positionID == UINT32_MAX) {
    auto position = std::make_unique<DxilSignatureElement>(SigPointKind::PSIn);
    position->Initialize("SV_Position", CompType::getF32(), DXIL::InterpolationMode::Linear, 1, 4, row, 0);
    position->AppendSemanticIndex(0); position->SetKind(SemanticKind::Position);
    positionID = dm.GetInputSignature().AppendElement(std::move(position));
  }
  auto depth = std::make_unique<DxilSignatureElement>(SigPointKind::PSOut);
  depth->Initialize("SV_Depth", CompType::getF32(), DXIL::InterpolationMode::Undefined, 1, 1);
  depth->AppendSemanticIndex(0); depth->SetKind(SemanticKind::Depth);
  depthID = dm.GetOutputSignature().AppendElement(std::move(depth));
  for (auto &block : *dm.GetEntryFunction())
    if (auto *ret = dyn_cast<ReturnInst>(block.getTerminator())) {
      IRBuilder<> b(ret);
      auto *value = b.CreateCall(dm.GetOP()->GetOpFunc(OpCode::LoadInput, b.getFloatTy()),
          {b.getInt32(unsigned(OpCode::LoadInput)), b.getInt32(positionID), b.getInt32(0), b.getInt8(2), UndefValue::get(b.getInt32Ty())});
      b.CreateCall(dm.GetOP()->GetOpFunc(OpCode::StoreOutput, b.getFloatTy()),
          {b.getInt32(unsigned(OpCode::StoreOutput)), b.getInt32(depthID), b.getInt32(0), b.getInt8(0), defer?value:quantize(b, value)});
    }
  return true;
}

}

bool ScorpiWidenMinimumPrecisionIO(DxilModule &dm) { return WidenMinimumPrecisionIO(dm); }

bool ScorpiRawHandleUsesAlignedLoad(DxilModule &dm, CallInst *handle) {
  const auto usesAlignedRawLoad = [&](User *user, Value *boundHandle) {
    auto *load = dyn_cast<CallInst>(user);
    const auto op = Opcode(load);
    if ((op != OpCode::BufferLoad && op != OpCode::RawBufferLoad) ||
        load->getArgOperand(1) != boundHandle ||
        !RawLoadFitsAlignedBlock(dm, load, RawLoadComponentMask(load)))
      return false;
    std::set<Value *> seen;
    return Kind(boundHandle, dm, seen) == ResourceKind::RawBuffer;
  };
  for (auto *user : handle->users()) {
    if (usesAlignedRawLoad(user, handle)) return true;
    if (Opcode(user) != OpCode::AnnotateHandle) continue;
    for (auto *load : user->users())
      if (usesAlignedRawLoad(load, user)) return true;
  }
  return false;
}

uint32_t ScorpiFixedTextureRequirements(DxilModule &dm, CallInst *handle) {
  uint32_t requirements = 0;
  const auto inspect = [&](User *user, Value *texture) {
    auto *sample = dyn_cast<CallInst>(user);
    const auto op = Opcode(sample);
    if (!IsSamplingOpcode(op) || sample->getArgOperand(1) != texture) return;
    std::set<Value *> seen;
    const auto kind = Kind(texture, dm, seen);
    if (SampleOffsetAxes(sample, kind) && HasFixedOffsetTexture(dm, sample, kind))
      requirements |= SCORPI_SAMPLING_NATIVE_POW2_OFFSETS;
    if (op == OpCode::SampleCmp && (kind == ResourceKind::TextureCube || kind == ResourceKind::TextureCubeArray) &&
        HasFixedBinding(dm, texture, ResourceClass::SRV))
      requirements |= SCORPI_SAMPLING_CUBE_COMPARE_SINGLE_MIP;
  };
  for (auto *user : handle->users()) {
    inspect(user, handle);
    if (Opcode(user) != OpCode::AnnotateHandle) continue;
    for (auto *sample : user->users())
      inspect(sample, user);
  }
  return requirements;
}

uint32_t ScorpiSamplerRequirements(DxilModule &dm, bool reflectOffsetTextures) {
  uint32_t requirements = 0;
  for (auto &function : *dm.GetModule()) for (auto &block : function) for (auto &instruction : block) {
    auto *call = dyn_cast<CallInst>(&instruction);
    const auto op = Opcode(call);
    if (IsSamplingOpcode(op)) requirements |= SampledBorderComponents(call, op);
    if (op == OpCode::SampleCmpLevelZero)
      requirements |= SCORPI_SAMPLING_COMPARISON_ZERO_LOD | SCORPI_SAMPLING_COMPARISON_LEVEL_SOFTWARE;
    if ((op == OpCode::SampleCmp || op == OpCode::SampleCmpLevelZero) &&
        !(requirements & SCORPI_SAMPLING_CUBE_COMPARE_MIP0_FILTER)) {
      std::set<Value *> seen;
      const auto kind = Kind(call->getArgOperand(1), dm, seen);
      if (kind == ResourceKind::TextureCube || kind == ResourceKind::TextureCubeArray)
        requirements |= SCORPI_SAMPLING_CUBE_COMPARE_MIP0_FILTER;
    }
    if (IsSamplingOpcode(op) &&
        (reflectOffsetTextures || (requirements & SCORPI_SAMPLING_OFFSET_ADDRESSING) != SCORPI_SAMPLING_OFFSET_ADDRESSING)) {
      std::set<Value *> seen;
      const auto kind = Kind(call->getArgOperand(1), dm, seen);
      const auto axes = SampleOffsetAxes(call, kind);
      requirements |= axes;
      if (reflectOffsetTextures && axes && !HasFixedOffsetTexture(dm, call, kind))
        requirements |= SCORPI_REFLECTION_UNKNOWN_OFFSET_TEXTURE;
    }
    if ((op == OpCode::SampleLevel || op == OpCode::Sample || op == OpCode::SampleBias) &&
        !(requirements & SCORPI_SAMPLING_CUBE_POINT_LEVEL)) {
      std::set<Value *> seen;
      const auto kind = Kind(call->getArgOperand(1), dm, seen);
      if (kind == ResourceKind::TextureCube || kind == ResourceKind::TextureCubeArray)
        requirements |= SCORPI_SAMPLING_CUBE_POINT_LEVEL | SCORPI_SAMPLING_CUBE_MIP_LINEAR;
    }
    if (!reflectOffsetTextures && requirements == SCORPI_SAMPLER_SPECIALIZATION_REQUIREMENTS) return requirements;
  }
  return requirements;
}

bool ScorpiHasTypedUavStores(DxilModule &dm) {
  for (auto &function : *dm.GetModule()) for (auto &block : function) for (auto &instruction : block) {
    auto *call = dyn_cast<CallInst>(&instruction);
    const auto op = Opcode(call);
    if (op == OpCode::TextureStore || op == OpCode::TextureStoreSample) return true;
    if (op == OpCode::BufferStore) {
      std::set<Value *> seen;
      if (Kind(call->getArgOperand(1), dm, seen) == ResourceKind::TypedBuffer) return true;
    }
  }
  return false;
}

// A zero-based unsigned unit counter exits at its bound, including UINT_MAX.
// Fold only two-block loops containing those counters and an invariant bound.
// Loops with observable work or any other recurrence keep their original IR.
static bool FoldUnsignedCountingLoop(BasicBlock &header) {
  auto *branch = dyn_cast<BranchInst>(header.getTerminator());
  if (!branch || !branch->isConditional()) return false;
  auto *compare = dyn_cast<ICmpInst>(branch->getCondition());
  if (!compare || !compare->hasOneUse() ||
      (compare->getPredicate() != ICmpInst::ICMP_UGE &&
       compare->getPredicate() != ICmpInst::ICMP_ULT)) return false;
  auto *induction = dyn_cast<PHINode>(compare->getOperand(0));
  if (!induction || induction->getParent() != &header ||
      !induction->getType()->isIntegerTy(32) || induction->getNumIncomingValues() != 2)
    return false;
  const bool exitsOnTrue = compare->getPredicate() == ICmpInst::ICMP_UGE;
  auto *body = branch->getSuccessor(exitsOnTrue ? 1 : 0);
  auto *exit = branch->getSuccessor(exitsOnTrue ? 0 : 1);
  if (body == &header || exit == &header || body == exit ||
      body->getSinglePredecessor() != &header) return false;
  auto *backedge = dyn_cast<BranchInst>(body->getTerminator());
  if (!backedge || !backedge->isUnconditional() || backedge->getSuccessor(0) != &header)
    return false;
  const int backIndex = induction->getBasicBlockIndex(body);
  if (backIndex < 0) return false;
  auto *preheader = induction->getIncomingBlock(1 - backIndex);
  auto *entry = dyn_cast<BranchInst>(preheader->getTerminator());
  if (preheader == &header || preheader == body || preheader == exit ||
      !entry || !entry->isUnconditional() || entry->getSuccessor(0) != &header)
    return false;
  std::vector<PHINode *> counters;
  std::set<Instruction *> steps;
  for (auto &instruction : header) {
    auto *phi = dyn_cast<PHINode>(&instruction);
    if (!phi) continue;
    if (!phi->getType()->isIntegerTy(32) || phi->getNumIncomingValues() != 2)
      return false;
    const int incoming = phi->getBasicBlockIndex(preheader);
    if (incoming < 0 || phi->getIncomingBlock(1 - incoming) != body) return false;
    auto *zero = dyn_cast<ConstantInt>(phi->getIncomingValue(incoming));
    auto *step = dyn_cast<BinaryOperator>(phi->getIncomingValue(1 - incoming));
    if (!zero || !zero->isZero() || !step || step->getParent() != body ||
        step->getOpcode() != Instruction::Add) return false;
    Value *amount = step->getOperand(0) == phi ? step->getOperand(1) :
        step->getOperand(1) == phi ? step->getOperand(0) : nullptr;
    auto *one = dyn_cast_or_null<ConstantInt>(amount);
    if (!one || !one->isOne() || !step->hasOneUse()) return false;
    counters.push_back(phi);
    steps.insert(step);
  }
  if (counters.empty()) return false;
  for (auto &instruction : *body)
    if (&instruction != backedge && !steps.count(&instruction)) return false;
  auto outside = [&](Value *value) {
    auto *instruction = dyn_cast<Instruction>(value);
    return !instruction || (instruction->getParent() != &header && instruction->getParent() != body);
  };
  Value *bound = compare->getOperand(1);
  CallInst *load = nullptr;
  ExtractValueInst *component = nullptr;
  if (!outside(bound)) {
    component = dyn_cast<ExtractValueInst>(bound);
    if (!component || component->getParent() != &header) return false;
    load = dyn_cast<CallInst>(component->getAggregateOperand());
    if (!load || load->getParent() != &header || !load->hasOneUse() ||
        Opcode(load) != OpCode::CBufferLoadLegacy) return false;
    for (const auto &operand : load->arg_operands())
      if (!outside(operand.get())) return false;
  }
  for (auto &instruction : header)
    if (!isa<PHINode>(instruction) && &instruction != branch && &instruction != compare &&
        &instruction != load && &instruction != component) return false;
  if (load) {
    auto *copy = load->clone();
    copy->insertBefore(entry);
    IRBuilder<> builder(entry);
    bound = builder.CreateExtractValue(copy, component->getIndices());
    component->replaceAllUsesWith(bound);
  }
  for (auto *counter : counters) counter->replaceAllUsesWith(bound);
  for (auto &instruction : *exit) {
    auto *phi = dyn_cast<PHINode>(&instruction);
    if (!phi) break;
    const int incoming = phi->getBasicBlockIndex(&header);
    if (incoming >= 0) phi->setIncomingBlock(incoming, preheader);
  }
  entry->setSuccessor(0, exit);
  body->dropAllReferences();
  header.dropAllReferences();
  body->eraseFromParent();
  header.eraseFromParent();
  return true;
}

static bool FoldUnsignedCountingLoops(DxilModule &dm) {
  bool changed = false;
  for (auto &function : *dm.GetModule()) {
    bool again;
    do {
      again = false;
      for (auto &block : function) {
        if (!FoldUnsignedCountingLoop(block)) continue;
        changed = again = true;
        break;
      }
    } while (again);
  }
  return changed;
}

bool ScorpiLowerTypedBuffers(DxilModule &dm, const ScorpiTypedBufferBinding *bindings,
    size_t count, uint32_t space, uint32_t selfOffset, uint32_t options,
    const ScorpiSamplingRequirement *policy, size_t policyCount) {
  const bool inlinedSubroutines = ScorpiInlineDxbcSubroutines(dm);
  const bool orderedInterfaceHelpers = OrderDxbcInterfaceHelpers(dm);
  const bool inlinedHullAtomics = InlineHullAtomicPatchConstants(dm);
  const bool promotedStaticTemps = PromoteStaticIndexableTemps(dm);
  const bool foldedCountingLoops = FoldUnsignedCountingLoops(dm);
  const bool widenedMinimumPrecisionIO = WidenMinimumPrecisionIO(dm);
  const bool roundedMinimumPrecision = RoundMinimumPrecisionConversions(dm);
  const bool preservedHalfRounding = PreserveHalfRoundingInputs(dm);
  const bool preservedMinimumNonfinite = PreserveMinimumPrecisionNonfiniteConstants(dm);
  const bool flatFloatInputs = (options & SCORPI_SHADER_FLAT_FLOAT_INPUT_BITS) && RetypeFlatFloatInputs(dm);
  const bool unormDepth = (options & SCORPI_SHADER_UNORM24_DEPTH) && QuantizeUnorm24Depth(dm,options & SCORPI_SHADER_DEFER_UNORM24_DEPTH);
  const bool loweredDomainInputs = LowerDynamicDomainInputs(dm);
  std::vector<CallInst *> calls;
  std::vector<std::pair<CallInst *, ResourceKind>> samples;
  std::vector<CallInst *> gradientBiasSamples;
  std::vector<std::pair<CallInst *, ResourceKind>> computeLODs;
  std::vector<CallInst *> biasedLODs;
  std::vector<CallInst *> textureLoads;
  std::vector<CallInst *> bufferLoads;
  std::vector<CallInst *> rawLoads;
  std::vector<CallInst *> rootDimensions;
  std::vector<CallInst *> feedbackChecks;
  std::vector<CallInst *> nullBufferAccesses;
  std::vector<CallInst *> appendStores;
  std::vector<ExtractValueInst *> textureSampleCounts;
  const bool loweredIntegerArithmetic = LowerExtendedIntegerArithmetic(dm);
  const bool loweredUnsignedDivision = LowerUnsignedDivisionZero(dm);
  const bool loweredIsNormal = LowerIsNormal(dm);
  const bool fixedTrig = FixNonfiniteTrig(dm);
  const bool flushedMath = FlushFp32Math(dm, options);
  for (auto &f : *dm.GetModule()) for (auto &block : f) for (auto &inst : block) {
    auto *call = dyn_cast<CallInst>(&inst);
    const auto op = Opcode(call);
    if (op == OpCode::BufferStore || op == OpCode::RawBufferStore) {
      auto *index = dyn_cast<CallInst>(call->getArgOperand(2));
      if (Opcode(index) == OpCode::BufferUpdateCounter &&
          cast<ConstantInt>(index->getArgOperand(2))->getSExtValue() == 1) {
        std::set<Value *> seen;
        if (Kind(call->getArgOperand(1), dm, seen) == ResourceKind::StructuredBuffer)
          appendStores.push_back(call);
      }
    }
    if ((options & SCORPI_SHADER_BINDING_POLICY) &&
        (op == OpCode::BufferLoad || op == OpCode::RawBufferLoad ||
         op == OpCode::BufferStore || op == OpCode::RawBufferStore ||
         op == OpCode::AtomicBinOp || op == OpCode::AtomicCompareExchange)) {
      std::set<Value *> seen;
      const auto kind = Kind(call->getArgOperand(1), dm, seen);
      seen.clear();
      if ((kind == ResourceKind::RawBuffer || kind == ResourceKind::StructuredBuffer) &&
          (SamplingRequirements(dm, call->getArgOperand(1), policy, policyCount, seen) &
           SCORPI_SAMPLING_NULL_BUFFER)) nullBufferAccesses.push_back(call);
    }
    if ((op == OpCode::BufferLoad || op == OpCode::RawBufferLoad) && RawLoadComponentMask(call)) {
      std::set<Value *> seen;
      if (Kind(call->getArgOperand(1), dm, seen) == ResourceKind::RawBuffer) {
        seen.clear();
        if (RawHandleHasBounds(dm, call->getArgOperand(1), bindings, count, seen)) {
          seen.clear();
          const bool alignedView = (options & SCORPI_SHADER_BINDING_POLICY) &&
              RawLoadFitsAlignedBlock(dm, call, RawLoadComponentMask(call)) &&
              (SamplingRequirements(dm, call->getArgOperand(1), policy, policyCount, seen) &
               SCORPI_SAMPLING_RAW_ALIGNED_16);
          if (!alignedView) rawLoads.push_back(call);
        }
      }
    }
    if (op == OpCode::CalculateLOD && dm.GetShaderModel()->IsCS()) {
      std::set<Value *> seen;
      computeLODs.emplace_back(call, Kind(call->getArgOperand(1),dm,seen));
    } else if (op == OpCode::CalculateLOD) biasedLODs.push_back(call);
    if(op==OpCode::CheckAccessFullyMapped)feedbackChecks.push_back(call);
    if (op == OpCode::BufferLoad || op == OpCode::RawBufferLoad) bufferLoads.push_back(call);
    if (op == OpCode::TextureLoad) {
      std::set<Value *> seen;
      auto kind = Kind(call->getArgOperand(1),dm,seen);
      if (kind == ResourceKind::Texture2D || kind == ResourceKind::Texture2DArray || kind == ResourceKind::Texture3D)
        textureLoads.push_back(call);
    }
    if (op == OpCode::SampleLevel || op == OpCode::SampleGrad || Implicit(op) || Gather(op) || Comparison(op)) {
      if (op == OpCode::SampleGrad) gradientBiasSamples.push_back(call);
      std::set<Value *> seen;
      auto kind = Kind(call->getArgOperand(1), dm, seen);
      if (kind == ResourceKind::Texture2D || kind == ResourceKind::Texture2DArray || kind == ResourceKind::Texture3D || kind == ResourceKind::TextureCube || kind == ResourceKind::TextureCubeArray)
        samples.emplace_back(call,kind);
    }
    if (op != OpCode::BufferLoad && op != OpCode::BufferStore && op != OpCode::GetDimensions &&
        op != OpCode::AtomicBinOp && op != OpCode::AtomicCompareExchange) continue;
    std::set<Value *> seen;
    const auto kind = Kind(call->getArgOperand(1), dm, seen);
    if (op == OpCode::GetDimensions && (options & SCORPI_SHADER_LOGICAL_TEXTURE_SAMPLES) &&
        (kind == ResourceKind::Texture2DMS || kind == ResourceKind::Texture2DMSArray)) {
      for (auto *user : call->users()) {
        auto *extract = dyn_cast<ExtractValueInst>(user);
        if (extract && extract->getNumIndices() == 1 && *extract->idx_begin() == 3 && !extract->use_empty())
          textureSampleCounts.push_back(extract);
      }
    }
    if (op == OpCode::GetDimensions &&
        (kind == ResourceKind::RawBuffer || kind == ResourceKind::StructuredBuffer)) {
      bool rootDescriptor = false;
      seen.clear();
      RawHandleHasBounds(dm, call->getArgOperand(1), bindings, count, seen, &rootDescriptor);
      if (rootDescriptor) rootDimensions.push_back(call);
    }
    if (kind == ResourceKind::TypedBuffer) calls.push_back(call);
  }
  // Do not even generate fallback IR for proven ordinary bindings. A branch
  // around software sampling still bloats Metal compilation and register use.
  // Keep typed-buffer addressing adaptation independent of texture emulation.
  auto instructionClamp = [](const std::pair<CallInst *, ResourceKind> &sample) {
    auto *call = sample.first;
    const auto op = Opcode(call);
    if (op != OpCode::Sample && op != OpCode::SampleBias &&
        op != OpCode::SampleGrad && op != OpCode::SampleCmp) return false;
    const unsigned index = op == OpCode::SampleGrad ? 16 :
        (op == OpCode::SampleBias || op == OpCode::SampleCmp) ? 11 : 10;
    auto *clamp = call->getArgOperand(index);
    auto *constant = dyn_cast<ConstantFP>(clamp);
    return !isa<UndefValue>(clamp) && (!constant || !constant->isZero());
  };
  auto feedbackUsed = [&](CallInst *call) {
    if (feedbackChecks.empty()) return false;
    for (auto *user : call->users()) {
      auto *extract = dyn_cast<ExtractValueInst>(user);
      // Aggregate users may propagate the status through PHIs or calls. Keep
      // those conservative, but scalar color components need no feedback IR.
      if (!extract) return true;
      if (extract->getNumIndices() == 1 && *extract->idx_begin() == 4 &&
          !extract->use_empty()) return true;
    }
    return false;
  };
  auto requirements = [&](Value *handle) {
    std::set<Value *> seen;
    return SamplingRequirements(dm, handle, policy, policyCount, seen);
  };
  gradientBiasSamples.erase(std::remove_if(gradientBiasSamples.begin(), gradientBiasSamples.end(),
      [&](CallInst *call) {
        return !(options & SCORPI_SHADER_BINDING_POLICY) ||
            !(requirements(call->getArgOperand(2)) & SCORPI_SAMPLING_GRADIENT_LOD_BIAS);
      }), gradientBiasSamples.end());
  biasedLODs.erase(std::remove_if(biasedLODs.begin(), biasedLODs.end(),
      [&](CallInst *call) {
        return !(options & SCORPI_SHADER_BINDING_POLICY) ||
            !(requirements(call->getArgOperand(2)) & SCORPI_SAMPLING_GRADIENT_LOD_BIAS);
      }), biasedLODs.end());
  bufferLoads.erase(std::remove_if(bufferLoads.begin(), bufferLoads.end(),
      [&](CallInst *call) { return !feedbackUsed(call); }), bufferLoads.end());
  if (options & (SCORPI_SHADER_NATIVE_TYPED_BUFFERS | SCORPI_SHADER_BINDING_POLICY))
    calls.erase(std::remove_if(calls.begin(), calls.end(), [&](CallInst *call) {
      return !(options & SCORPI_SHADER_BINDING_POLICY) ||
          !(requirements(call->getArgOperand(1)) & (SCORPI_SAMPLING_TYPED_PREFIX | SCORPI_SAMPLING_TYPED_RGB32));
    }), calls.end());
  if (options & SCORPI_SHADER_TYPED_DIMENSIONS_ONLY)
    calls.erase(std::remove_if(calls.begin(), calls.end(), [&](CallInst *call) {
      return Opcode(call) != OpCode::GetDimensions &&
          // Native prefix/RGB32 addressing can wrap a large unsigned index
          // back into the texture. Bound it in logical element space first.
          !(requirements(call->getArgOperand(1)) & (SCORPI_SAMPLING_TYPED_PREFIX |
              SCORPI_SAMPLING_TYPED_RGB32 | SCORPI_SAMPLING_TYPED_EXTENDED_PREFIX));
    }), calls.end());
  std::vector<std::pair<CallInst *, bool>> pointCubeSamples;
  if (options & (SCORPI_SHADER_NATIVE_TEXTURES | SCORPI_SHADER_BINDING_POLICY)) {
    // A clamp belongs to one instruction, not the entire shader. Ordinary
    // accesses remain untouched even when another sample needs emulation.
    samples.erase(std::remove_if(samples.begin(), samples.end(),
        [&](const std::pair<CallInst *, ResourceKind> &sample) {
          auto *call = sample.first;
          const bool specializeSamplers = options & SCORPI_SHADER_SPECIALIZE_SAMPLERS;
          const uint32_t sampler = !specializeSamplers ? UINT32_MAX :
              (options & SCORPI_SHADER_BINDING_POLICY) ? requirements(call->getArgOperand(2)) : 0;
          if (Opcode(call) == OpCode::SampleCmpLevelZero && specializeSamplers &&
              (sampler & SCORPI_SAMPLING_COMPARISON_ZERO_LOD))
            return false;
          if (SampleOffsetAxes(call, sample.second) & sampler) {
            const auto texture = requirements(call->getArgOperand(1));
            if (!(options & SCORPI_SHADER_BINDING_POLICY) || !HasFixedOffsetTexture(dm, call, sample.second) ||
                !(texture & SCORPI_SAMPLING_NATIVE_POW2_OFFSETS) || texture == UINT32_MAX)
              return false;
          }
          const auto opcode = Opcode(call);
          const bool cube = sample.second == ResourceKind::TextureCube || sample.second == ResourceKind::TextureCubeArray;
          const bool cubeComparison = cube && Comparison(opcode);
          // Color reads without a special binding can stay in the texture
          // unit. Keep the required gradient and comparison corrections.
          if (cube && !Gather(opcode) && (opcode == OpCode::SampleGrad || cubeComparison) &&
              call->getType()->getStructElementType(0)->isFloatTy()) return false;
          if ((options & SCORPI_SHADER_BINDING_POLICY) &&
              ((requirements(call->getArgOperand(1)) & (SCORPI_SAMPLING_RESOURCE_MIN_LOD | (feedbackUsed(call) || cubeComparison ? SCORPI_SAMPLING_SPARSE : 0))) ||
               (requirements(call->getArgOperand(2)) & (SCORPI_SAMPLING_REDUCTION |
                   ((sample.second == ResourceKind::TextureCube || sample.second == ResourceKind::TextureCubeArray) ? 0u : SCORPI_SAMPLING_CUSTOM_BORDER))))) return false;
          const bool ordinary = !instructionClamp(sample) && !feedbackUsed(call);
          if (ordinary && cube && (opcode == OpCode::SampleLevel || opcode == OpCode::Sample || opcode == OpCode::SampleBias) &&
              (sampler & SCORPI_SAMPLING_CUBE_POINT_LEVEL) &&
              (options & SCORPI_SHADER_BINDING_POLICY) &&
              !(sampler & (SCORPI_SAMPLING_CUSTOM_BORDER | SCORPI_SAMPLING_PIXEL_COORDINATES)) &&
              !(requirements(call->getArgOperand(1)) & SCORPI_SAMPLING_SPARSE) &&
              call->getType()->getStructElementType(0)->isFloatTy()) {
            // A range union can include both point and linear samplers.
            auto *handle = dyn_cast<CallInst>(call->getArgOperand(2));
            if (Opcode(handle) == OpCode::AnnotateHandle)
              handle = dyn_cast<CallInst>(handle->getArgOperand(1));
            const auto producer = Opcode(handle);
            const unsigned index = producer == OpCode::CreateHandle ? 3 :
                producer == OpCode::CreateHandleFromBinding ? 2 :
                producer == OpCode::CreateHandleFromHeap ? 1 : 0;
            if (index && isa<ConstantInt>(handle->getArgOperand(index)))
              pointCubeSamples.emplace_back(call, (sampler & SCORPI_SAMPLING_CUBE_MIP_LINEAR) != 0);
          }
          return ordinary;
        }), samples.end());
    textureLoads.erase(std::remove_if(textureLoads.begin(), textureLoads.end(),
        [&](CallInst *call) {
          if ((options & SCORPI_SHADER_BINDING_POLICY) &&
              (requirements(call->getArgOperand(1)) & SCORPI_SAMPLING_RESOURCE_MIN_LOD)) return false;
          return !feedbackUsed(call);
        }), textureLoads.end());
  }
  // Cube lowering consumes the sampler bias and replaces SampleGrad. Only
  // surviving native gradient calls need the separate bias adaptation.
  std::set<CallInst *> cubeGradients;
  for (const auto &sample : samples)
    if (Opcode(sample.first) == OpCode::SampleGrad &&
        (sample.second == ResourceKind::TextureCube || sample.second == ResourceKind::TextureCubeArray) &&
        sample.first->getType()->getStructElementType(0)->isFloatTy()) cubeGradients.insert(sample.first);
  gradientBiasSamples.erase(std::remove_if(gradientBiasSamples.begin(),gradientBiasSamples.end(),
      [&](CallInst *call){return cubeGradients.count(call)!=0;}),gradientBiasSamples.end());
  if (rawLoads.empty() && calls.empty() && samples.empty() && textureLoads.empty() && bufferLoads.empty() &&
      nullBufferAccesses.empty() && appendStores.empty() && textureSampleCounts.empty() &&
      rootDimensions.empty() && pointCubeSamples.empty() && gradientBiasSamples.empty() && computeLODs.empty() && biasedLODs.empty()) return orderedInterfaceHelpers || foldedCountingLoops || inlinedSubroutines || inlinedHullAtomics || promotedStaticTemps || widenedMinimumPrecisionIO || roundedMinimumPrecision || preservedHalfRounding || preservedMinimumNonfinite || flatFloatInputs || unormDepth || loweredDomainInputs || flushedMath || loweredUnsignedDivision || loweredIsNormal || fixedTrig || loweredIntegerArithmetic;
  // Only statuses whose producers are replaced use our canonical 0/1 ABI.
  // Leave unrelated instructions' opaque statuses to the native converter.
  for(auto *check:feedbackChecks){
    std::set<Value*> seen;
    std::function<bool(Value*)> supported=[&](Value *v)->bool{
      if(!seen.insert(v).second)return true;
      if(auto *extract=dyn_cast<ExtractValueInst>(v)){
        if(extract->getNumIndices()!=1 || *extract->idx_begin()!=4)return false;
        auto *source=dyn_cast<CallInst>(extract->getAggregateOperand());
        if(std::find(textureLoads.begin(),textureLoads.end(),source)!=textureLoads.end())return true;
        if(std::find(bufferLoads.begin(),bufferLoads.end(),source)!=bufferLoads.end())return true;
        for(auto &sample:samples)if(sample.first==source)return true;
      }
      if(auto *phi=dyn_cast<PHINode>(v)){for(auto &value:phi->incoming_values())if(!supported(value))return false;return true;}
      if(auto *select=dyn_cast<SelectInst>(v))return supported(select->getTrueValue())&&supported(select->getFalseValue());
      if(auto *binary=dyn_cast<BinaryOperator>(v))if(binary->getOpcode()==Instruction::Or)return supported(binary->getOperand(0))&&supported(binary->getOperand(1));
      if(auto *constant=dyn_cast<ConstantInt>(v))return constant->isZero();
      return false;
    };
    if(supported(check->getArgOperand(1))){
      // DXC ORs the opaque statuses of the loads forming a structured result.
      // For our mapped=true ABI this is an AND, including across PHIs/selects.
      std::map<Value*,Value*> converted;
      std::function<Value*(Value*)> mapped=[&](Value *v)->Value*{
        if(converted.count(v))return converted[v];
        if(isa<ConstantInt>(v))return ConstantInt::getTrue(v->getContext());
        if(auto *phi=dyn_cast<PHINode>(v)){
          auto *p=PHINode::Create(Type::getInt1Ty(v->getContext()),phi->getNumIncomingValues(),"scorpi.mapped",phi);converted[v]=p;
          for(unsigned i=0;i<phi->getNumIncomingValues();++i)p->addIncoming(mapped(phi->getIncomingValue(i)),phi->getIncomingBlock(i));return p;
        }
        IRBuilder<> b(cast<Instruction>(v)->getNextNode());Value *result;
        if(auto *select=dyn_cast<SelectInst>(v))result=b.CreateSelect(select->getCondition(),mapped(select->getTrueValue()),mapped(select->getFalseValue()));
        else if(auto *binary=dyn_cast<BinaryOperator>(v))result=b.CreateAnd(mapped(binary->getOperand(0)),mapped(binary->getOperand(1)));
        else result=b.CreateICmpNE(v,b.getInt32(0));
        return converted[v]=result;
      };
      check->replaceAllUsesWith(mapped(check->getArgOperand(1)));check->eraseFromParent();
    }
  }
  // Fully backed buffers (including NULL views and OOB accesses) have no
  // missing tiles. Fold only their status; preserve native data/OOB handling.
  // Keep unknown handles and dynamically indexed sparse ranges conservative.
  if (options & SCORPI_SHADER_BINDING_POLICY)
    bufferLoads.erase(std::remove_if(bufferLoads.begin(), bufferLoads.end(), [&](CallInst *call) {
      if (requirements(call->getArgOperand(1)) & SCORPI_SAMPLING_SPARSE) return false;
      Lowering::ReplaceStatus(call, ConstantInt::getTrue(call->getContext()));
      return true;
    }), bufferLoads.end());
  if (!rootDimensions.empty() || !calls.empty() || !samples.empty() || !textureLoads.empty() || !bufferLoads.empty() ||
      !textureSampleCounts.empty() || !pointCubeSamples.empty() || !gradientBiasSamples.empty() || !computeLODs.empty() || !biasedLODs.empty()) {
    if (space == UINT32_MAX)
      throw std::runtime_error("typed-buffer metadata root binding missing");
    Lowering lowering(dm, bindings, count, space, selfOffset, options, policy, policyCount);
    for (auto *call : rootDimensions) lowering.RewriteRootBufferDimensions(call);
    for (auto *count : textureSampleCounts) lowering.RewriteLogicalSampleCount(count);
    for (auto *call : bufferLoads) lowering.RewriteBufferStatus(call);
    for (auto *call : calls) lowering.Rewrite(call,
        (options & SCORPI_SHADER_TYPED_DIMENSIONS_ONLY) &&
        (!(options & SCORPI_SHADER_BINDING_POLICY) ||
         (requirements(call->getArgOperand(1)) & SCORPI_SAMPLING_TYPED_RGB32)),
        (options & SCORPI_SHADER_BINDING_POLICY) &&
            (requirements(call->getArgOperand(1)) & SCORPI_SAMPLING_TYPED_EXTENDED_PREFIX),
        options & SCORPI_SHADER_TYPED_DIMENSIONS_ONLY,
        (options & SCORPI_SHADER_TYPED_DIMENSIONS_ONLY) &&
            (options & SCORPI_SHADER_NATIVE_VIEW_RELATIVE_TYPED_BUFFERS));
    for (auto *call : textureLoads) lowering.RewriteTextureLoad(call);
    for (auto &sample : samples) lowering.RewriteSample(sample.first,sample.second);
    for (auto &sample : pointCubeSamples) lowering.RewriteCubePointSample(sample.first, sample.second);
    // Form fallback footprints from the original gradients first: their LOD
    // already includes sampler bias. Repair only the retained native sample.
    for (auto *call : gradientBiasSamples) lowering.RewriteGradientBias(call);
    for (auto &query : computeLODs) lowering.RewriteComputeLOD(query.first,query.second);
    for (auto *call : biasedLODs) lowering.RewriteBiasedLOD(call);
  }
  for (auto *call : rawLoads) BoundRawLoadComponents(dm, call);
  // The native converter elides constant-offset raw/structured buffer bounds
  // checks even with BoundsCheck enabled. A null UAV can consequently write
  // the zero-address page, corrupting later null reads. Guard only handles
  // whose current binding policy includes null buffer views. GetDimensions
  // reads native descriptor size; no private metadata or extra resource is
  // needed. Non-null variants and unrelated handles remain untouched.
  for (auto *call : nullBufferAccesses) {
    IRBuilder<> b(call);
    auto *dimensionOp = dm.GetOP()->GetOpFunc(OpCode::GetDimensions, b.getVoidTy());
    auto *dimensions = b.CreateCall(dimensionOp, {b.getInt32(unsigned(OpCode::GetDimensions)),
        call->getArgOperand(1), UndefValue::get(b.getInt32Ty())});
    auto *present = b.CreateICmpNE(b.CreateExtractValue(dimensions, 0), b.getInt32(0));
    GuardBufferAccess(call, present);
  }
  // Native BoundsCheck redirects an overflowing append store to the same
  // zero-address slot used by later OOB loads. A UAV barrier does not restore
  // zero there. Guard only stores indexed by an increment-counter operation;
  // ordinary structured-buffer accesses retain their native fast path.
  for (auto *call : appendStores) {
    IRBuilder<> b(call);
    auto *dimensions = b.CreateCall(dm.GetOP()->GetOpFunc(OpCode::GetDimensions, b.getVoidTy()),
        {b.getInt32(unsigned(OpCode::GetDimensions)), call->getArgOperand(1), UndefValue::get(b.getInt32Ty())});
    GuardBufferAccess(call, b.CreateICmpULT(call->getArgOperand(2), b.CreateExtractValue(dimensions, 0)));
  }
  if (!samples.empty() || !pointCubeSamples.empty() || !feedbackChecks.empty() || !nullBufferAccesses.empty() || !appendStores.empty()) {
    // Canonicalize aggregate sample-result PHIs and dead descriptor arithmetic
    // before IR conversion. Conditional multi-sample shaders otherwise produce
    // AIR rejected by the Metal compiler's bitcode reader.
    legacy::PassManager cleanup;
    cleanup.add(createInstructionCombiningPass());
    cleanup.add(createCFGSimplificationPass());
    cleanup.run(*dm.GetModule());
  }
  // Removed operations must not leave invalid unused intrinsic declarations
  // or stale feature flags in the executable DXIL handed to native compilers.
  for (auto it = dm.GetModule()->begin(); it != dm.GetModule()->end();) {
    auto &function = *it++;
    if (!function.isDeclaration() || !function.use_empty()) continue;
    dm.RemoveFunction(&function);
    function.eraseFromParent();
  }
  for (auto it = dm.GetModule()->global_begin(); it != dm.GetModule()->global_end();) {
    auto &global = *it++;
    if (global.hasLocalLinkage() && global.use_empty() && !global.isUsedByMetadata())
      global.eraseFromParent();
  }
  // Collection combines feature bits. Clear only inferred flags so removed
  // instructions cannot retain requirements; preserve author-specified modes.
  auto flags = dm.m_ShaderFlags;
  flags.SetShaderFlagsRaw(flags.GetShaderFlagsRaw() & ~ShaderFlags::GetShaderFlagsRawForCollection());
  unsigned validatorMajor, validatorMinor;
  dm.GetValidatorVersion(validatorMajor, validatorMinor);
  // DXC's validator preserves this legacy bit after DXR subobjects are gone.
  if (DXIL::CompareVersions(validatorMajor, validatorMinor, 1, 5) >= 0 &&
      DXIL::CompareVersions(validatorMajor, validatorMinor, 1, 8) < 0)
    flags.SetRaytracingTier1_1(dm.m_ShaderFlags.GetRaytracingTier1_1());
  dm.m_ShaderFlags = flags;
  dm.CollectShaderFlagsForModule();
  return true;
}

llvm::Value *ScorpiAtomic64Origin(hlsl::DxilModule &dm, llvm::Value *handle,
    const ScorpiTypedBufferBinding *bindings, size_t count, uint32_t space) {
  Lowering lowering(dm, bindings, count, space, 0, 0, nullptr, 0);
  return lowering.Word(handle, SCORPI_ATOMIC64_ORIGIN_WORD, true);
}

uint64_t ScorpiRootBufferDimensionMask(hlsl::DxilModule &dm,
    const ScorpiTypedBufferBinding *bindings, size_t count) {
  uint64_t mask = 0;
  for (auto &function : *dm.GetModule()) for (auto &block : function)
    for (auto &instruction : block) {
      auto *call = dyn_cast<CallInst>(&instruction);
      if (Opcode(call) != OpCode::GetDimensions) continue;
      std::set<Value *> seen;
      const auto kind = Kind(call->getArgOperand(1), dm, seen);
      if (kind != ResourceKind::RawBuffer && kind != ResourceKind::StructuredBuffer) continue;
      for (size_t i = 0; i < count; ++i) {
        if (bindings[i].table_offset != UINT32_MAX || !bindings[i].count) continue;
        bool root = false; seen.clear();
        RawHandleHasBounds(dm, call->getArgOperand(1), bindings + i, 1, seen, &root);
        if (root) mask |= uint64_t(1) << i;
      }
    }
  return mask;
}
