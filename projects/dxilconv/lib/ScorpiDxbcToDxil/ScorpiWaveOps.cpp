#include "ScorpiWaveOps.h"
#include "dxc/DXIL/DxilModule.h"
#include "dxc/DXIL/DxilOperations.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace llvm;
using namespace hlsl;
using namespace hlsl::DXIL;

namespace {
class WaveLowering {
  DxilModule &module;
  IRBuilder<> builder;

  Value *call(OpCode opcode, Type *type, ArrayRef<Value *> operands) {
    std::vector<Value *> args{builder.getInt32(unsigned(opcode))};
    args.insert(args.end(), operands.begin(), operands.end());
    return builder.CreateCall(module.GetOP()->GetOpFunc(opcode, type), args);
  }

  std::array<Value *, 2> split(Value *value) {
    return {{builder.CreateTrunc(value, builder.getInt32Ty()),
             builder.CreateTrunc(builder.CreateLShr(value, 32),
                                 builder.getInt32Ty())}};
  }

  Value *join(Value *low, Value *high) {
    return builder.CreateOr(
        builder.CreateZExt(low, builder.getInt64Ty()),
        builder.CreateShl(builder.CreateZExt(high, builder.getInt64Ty()), 32));
  }

  Value *read(Value *value, Value *lane) {
    auto words = split(value);
    return join(call(OpCode::WaveReadLaneAt, builder.getInt32Ty(), {words[0], lane}),
                call(OpCode::WaveReadLaneAt, builder.getInt32Ty(), {words[1], lane}));
  }

  Value *sum(Value *value, OpCode opcode) {
    // Each 16-bit digit sums to at most 128 * 65535 in a DXIL wave.
    // Recombining widened digits propagates carries without losing high bits.
    Value *result = builder.getInt64(0);
    for (unsigned shift = 0; shift < 64; shift += 16) {
      auto *digit = builder.CreateAnd(
          builder.CreateTrunc(builder.CreateLShr(value, shift),
                              builder.getInt32Ty()), builder.getInt32(65535));
      auto *total = call(opcode, builder.getInt32Ty(),
                        {digit, builder.getInt8(unsigned(WaveOpKind::Sum)),
                         builder.getInt8(unsigned(SignedOpKind::Unsigned))});
      result = builder.CreateAdd(result, builder.CreateShl(
          builder.CreateZExt(total, builder.getInt64Ty()), shift));
    }
    return result;
  }

  Value *minmax(Value *value, Value *kind, Value *sign) {
    auto words = split(value);
    auto *high = call(OpCode::WaveActiveOp, builder.getInt32Ty(),
                      {words[1], kind, sign});
    const bool minimum = cast<ConstantInt>(kind)->getZExtValue() ==
                         unsigned(WaveOpKind::Min);
    auto *candidate = builder.CreateSelect(
        builder.CreateICmpEQ(words[1], high), words[0],
        builder.getInt32(minimum ? UINT32_MAX : 0));
    auto *low = call(OpCode::WaveActiveOp, builder.getInt32Ty(),
                    {candidate, kind,
                     builder.getInt8(unsigned(SignedOpKind::Unsigned))});
    return join(low, high);
  }

  Value *fold(CallInst *instruction, OpCode opcode) {
    // Iterate the active ballot uniformly. Reads stay converged even when
    // the original operation is reached through divergent control flow.
    // Multi-prefix masks affect accumulation, never participation in reads.
    const bool multi = opcode == OpCode::WaveMultiPrefixOp;
    const bool prefix = multi || opcode == OpCode::WavePrefixOp;
    const unsigned kind = cast<ConstantInt>(
        instruction->getArgOperand(multi ? 6 : 2))->getZExtValue();
    const bool product = multi ? kind == unsigned(WaveMultiPrefixOpKind::Product)
                               : kind == unsigned(WaveOpKind::Product);
    const bool bitAnd = multi && kind == unsigned(WaveMultiPrefixOpKind::And);
    const bool bitOr = multi && kind == unsigned(WaveMultiPrefixOpKind::Or);
    const bool bitXor = multi && kind == unsigned(WaveMultiPrefixOpKind::Xor);
    if (!product && !bitAnd && !bitOr && !bitXor &&
        !(multi && kind == unsigned(WaveMultiPrefixOpKind::Sum)))
      throw std::runtime_error("unsupported 64-bit wave fold kind");

    auto *ballot = call(OpCode::WaveActiveBallot, builder.getInt1Ty(),
                        {builder.getTrue()});
    std::array<Value *, 4> masks;
    for (unsigned i = 0; i < masks.size(); ++i)
      masks[i] = builder.CreateExtractValue(ballot, i);
    auto *ownLane = prefix ? call(OpCode::WaveGetLaneIndex,
                                 builder.getInt32Ty(), {}) : nullptr;
    Value *accumulator = builder.getInt64(bitAnd ? UINT64_MAX : product ? 1 : 0);
    for (unsigned word = 0; word < masks.size(); ++word) {
      auto *before = builder.GetInsertBlock();
      auto *continuation = before->splitBasicBlock(instruction, "wave.continue");
      before->getTerminator()->eraseFromParent();
      auto *loop = BasicBlock::Create(module.GetCtx(), "wave.active", before->getParent(),
                                      continuation);
      builder.SetInsertPoint(before);
      builder.CreateCondBr(builder.CreateICmpNE(masks[word], builder.getInt32(0)),
                           loop, continuation);
      builder.SetInsertPoint(loop);
      auto *remaining = builder.CreatePHI(builder.getInt32Ty(), 2);
      auto *accumulated = builder.CreatePHI(builder.getInt64Ty(), 2);
      remaining->addIncoming(masks[word], before);
      accumulated->addIncoming(accumulator, before);
      auto *bit = call(OpCode::FirstbitLo, builder.getInt32Ty(), {remaining});
      auto *lane = builder.CreateAdd(bit, builder.getInt32(word * 32));
      auto *source = read(instruction->getArgOperand(1), lane);
      Value *selected = builder.getTrue();
      if (prefix)
        selected = builder.CreateICmpULT(lane, ownLane);
      if (multi) {
        auto *member = builder.CreateAnd(
            builder.CreateLShr(instruction->getArgOperand(2 + word), bit),
            builder.getInt32(1));
        selected = builder.CreateAnd(selected, builder.CreateICmpNE(
            member, builder.getInt32(0)));
      }
      Value *combined;
      if (product)
        combined = builder.CreateMul(accumulated, source);
      else if (bitAnd)
        combined = builder.CreateAnd(accumulated, source);
      else if (bitOr)
        combined = builder.CreateOr(accumulated, source);
      else if (bitXor)
        combined = builder.CreateXor(accumulated, source);
      else
        combined = builder.CreateAdd(accumulated, source);
      auto *next = builder.CreateSelect(selected, combined, accumulated);
      auto *rest = builder.CreateAnd(remaining,
          builder.CreateSub(remaining, builder.getInt32(1)));
      builder.CreateCondBr(builder.CreateICmpNE(rest, builder.getInt32(0)),
                           loop, continuation);
      remaining->addIncoming(rest, loop);
      accumulated->addIncoming(next, loop);
      builder.SetInsertPoint(instruction);
      auto *result = builder.CreatePHI(builder.getInt64Ty(), 2);
      result->addIncoming(accumulator, before);
      result->addIncoming(next, loop);
      accumulator = result;
    }
    return accumulator;
  }

public:
  explicit WaveLowering(DxilModule &module)
      : module(module), builder(module.GetCtx()) {}

  void lower(CallInst *instruction, OpCode opcode) {
    builder.SetInsertPoint(instruction);
    auto *value = instruction->getArgOperand(1);
    auto words = split(value);
    Value *result = nullptr;
    switch (opcode) {
    case OpCode::WaveReadLaneAt:
    case OpCode::QuadReadLaneAt:
    case OpCode::QuadOp:
      result = join(
          call(opcode, builder.getInt32Ty(), {words[0], instruction->getArgOperand(2)}),
          call(opcode, builder.getInt32Ty(), {words[1], instruction->getArgOperand(2)}));
      break;
    case OpCode::WaveReadLaneFirst:
      result = join(call(opcode, builder.getInt32Ty(), {words[0]}),
                    call(opcode, builder.getInt32Ty(), {words[1]}));
      break;
    case OpCode::WaveActiveAllEqual:
      result = builder.CreateAnd(
          call(opcode, builder.getInt32Ty(), {words[0]}),
          call(opcode, builder.getInt32Ty(), {words[1]}));
      break;
    case OpCode::WaveMatch: {
      auto *low = call(opcode, builder.getInt32Ty(), {words[0]});
      auto *high = call(opcode, builder.getInt32Ty(), {words[1]});
      result = UndefValue::get(instruction->getType());
      for (unsigned i = 0; i < 4; ++i)
        result = builder.CreateInsertValue(result, builder.CreateAnd(
            builder.CreateExtractValue(low, i),
            builder.CreateExtractValue(high, i)), i);
      break;
    }
    case OpCode::WaveActiveBit:
      result = join(
          call(opcode, builder.getInt32Ty(), {words[0], instruction->getArgOperand(2)}),
          call(opcode, builder.getInt32Ty(), {words[1], instruction->getArgOperand(2)}));
      break;
    case OpCode::WaveActiveOp:
    case OpCode::WavePrefixOp: {
      auto *kind = instruction->getArgOperand(2);
      const auto operation = cast<ConstantInt>(kind)->getZExtValue();
      if (operation == unsigned(WaveOpKind::Sum))
        result = sum(value, opcode);
      else if (opcode == OpCode::WaveActiveOp &&
               (operation == unsigned(WaveOpKind::Min) ||
                operation == unsigned(WaveOpKind::Max)))
        result = minmax(value, kind, instruction->getArgOperand(3));
      else
        result = fold(instruction, opcode);
      break;
    }
    case OpCode::WaveMultiPrefixOp:
      result = fold(instruction, opcode);
      break;
    default:
      throw std::runtime_error("unsupported 64-bit wave operation");
    }
    instruction->replaceAllUsesWith(result);
    instruction->eraseFromParent();
  }
};
} // namespace

bool ScorpiLowerWaveOps(DxilModule &module) {
  std::vector<std::pair<CallInst *, OpCode>> calls;
  for (auto &function : *module.GetModule()) {
    if (!function.isDeclaration() || !function.getName().startswith("dx.op."))
      continue;
    for (auto *user : function.users()) {
      auto *call = dyn_cast<CallInst>(user);
      if (!call || call->getNumArgOperands() < 2 ||
          !call->getArgOperand(1)->getType()->isIntegerTy(64))
        continue;
      auto *number = dyn_cast<ConstantInt>(call->getArgOperand(0));
      if (!number)
        continue;
      auto opcode = static_cast<OpCode>(number->getZExtValue());
      switch (opcode) {
      case OpCode::WaveReadLaneAt:
      case OpCode::WaveReadLaneFirst:
      case OpCode::WaveActiveAllEqual:
      case OpCode::WaveActiveBit:
      case OpCode::WaveActiveOp:
      case OpCode::WavePrefixOp:
      case OpCode::QuadReadLaneAt:
      case OpCode::QuadOp:
      case OpCode::WaveMatch:
      case OpCode::WaveMultiPrefixOp:
        calls.emplace_back(call, opcode);
        break;
      default:
        break;
      }
    }
  }
  WaveLowering lowering(module);
  for (auto &call : calls)
    lowering.lower(call.first, call.second);
  return !calls.empty();
}
