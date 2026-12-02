#ifndef TRITON_THIRD_PARTY_AMD_INCLUDE_TRITONAMDGPUTRANSFORMS_WMMAGROUP_H_
#define TRITON_THIRD_PARTY_AMD_INCLUDE_TRITONAMDGPUTRANSFORMS_WMMAGROUP_H_

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/StringRef.h"

namespace mlir {
namespace triton::amdgpu {
enum class ISAFamily;
} // namespace triton::amdgpu

// The WMMA instruction-set generation of `isaFamily`, as the `version` that
// WmmaIntrinsic::selectFor and the wmma encoding take. 0 without WMMA.
int getWmmaVersion(triton::amdgpu::ISAFamily isaFamily);

struct WmmaIntrinsic {
  static FailureOr<WmmaIntrinsic>
  selectFor(int version, unsigned mDim, unsigned nDim, unsigned inputKDim,
            Type aElemType, Type bElemType, Type dElemType,
            ArrayRef<StringRef> unsupportedFeatures = {});
  // Gets the wmma intrinsic based on exact match of all parameters.
  static FailureOr<WmmaIntrinsic> get(int version, unsigned mDim, unsigned nDim,
                                      unsigned kDim, Type aElemType,
                                      Type bElemType, Type dElemType);

  WmmaIntrinsic(StringRef symbol, unsigned m, unsigned n, unsigned k,
                unsigned kB, Type aET, Type bET, Type dET,
                StringRef requiredFeature = "")
      : name(symbol), mDim(m), nDim(n), kDim(k), kBase(kB), aElementType(aET),
        bElementType(bET), dElementType(dET), requiredFeature(requiredFeature) {
  }

  llvm::StringRef name;

  // m, n, and k refer to the shapes of the two operands of an wmma intrinsic:
  // Operand A has shape [m]x[k]; operand B has shape [k]x[n].

  unsigned mDim;
  unsigned nDim;
  unsigned kDim;

  // kBase is the number of elements each thread holds.
  unsigned kBase;

  Type aElementType;
  Type bElementType;
  Type dElementType;

  StringRef requiredFeature;
};

struct WmmaScaleIntrinsic {
  enum class IntrinsicFamily { F8F6F4, F4 };
  // Whether the scaled WMMA lowering for WMMA `version` accepts `elemType` for
  // the A or B operand. False for a version without scaled WMMA.
  static bool supportsElemType(int version, Type elemType);
  // Whether the scaled WMMA instructions of WMMA `version` accept this pairing
  // of operand and block-scale element types. Operand types are also checked
  // with supportsElemType. False for a version without scaled WMMA.
  static bool supportsScaleTypes(int version, Type aElemType, Type aScaleType,
                                 Type bElemType, Type bScaleType);
  static FailureOr<WmmaScaleIntrinsic> get(int version, unsigned mDim,
                                           unsigned nDim, Type aElemType,
                                           Type bElemType, Type dElemType,
                                           bool isScale16, bool isTransposed);

  WmmaScaleIntrinsic(StringRef symbol, unsigned m, unsigned n, unsigned kDim,
                     unsigned kBaseAVal, unsigned kBaseBVal, Type dET,
                     StringRef requiredFeature = "")
      : name(symbol), mDim(m), nDim(n), kDim(kDim), kBaseA(kBaseAVal),
        kBaseB(kBaseBVal), dElemType(dET), requiredFeature(requiredFeature) {}

  llvm::StringRef name;
  // m, n, and k refer to the shapes of the two operands of an wmma intrinsic:
  // Operand A has shape [m]x[k]; operand B has shape [k]x[n].
  unsigned mDim;
  unsigned nDim;
  unsigned kDim;
  // kBase is the number of elements each thread holds along K for A/B.
  unsigned kBaseA;
  unsigned kBaseB;
  Type dElemType;

  StringRef requiredFeature;
};
} // namespace mlir

#endif // TRITON_THIRD_PARTY_AMD_INCLUDE_TRITONAMDGPUTRANSFORMS_WMMAGROUP_H_
