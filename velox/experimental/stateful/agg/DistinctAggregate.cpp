/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "velox/experimental/stateful/agg/DistinctAggregate.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <type_traits>
#include <unordered_set>
#include <utility>

#include <folly/container/F14Map.h>

#include "velox/common/base/BitUtil.h"
#include "velox/experimental/stateful/agg/RetractableAggregate.h"
#include "velox/functions/lib/CheckedArithmetic.h"
#include "velox/functions/lib/aggregates/ValueSet.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::velox::stateful {
namespace {

constexpr uint32_t kCanonicalFloatNaN = 0x7fc00000;
constexpr uint64_t kCanonicalDoubleNaN = 0x7ff8000000000000ULL;

template <typename T>
struct DistinctKeyTraits {
  using Hash = folly::hasher<T>;
  using EqualTo = std::equal_to<T>;

  static T normalize(T value) {
    return value;
  }
};

// Java-style canonical NaN plus bit-wise equality for signed zero. Hashing the
// canonical/raw bit representation keeps equal keys consistent without folding
// +0 and -0 into the same key.
template <typename T>
struct FloatingPointDistinctKeyTraits {
  using UInt = std::conditional_t<std::is_same_v<T, float>, uint32_t, uint64_t>;

  static T normalize(T value) {
    if (!std::isnan(value)) {
      return value;
    }
    if constexpr (std::is_same_v<T, float>) {
      return fromBits(kCanonicalFloatNaN);
    } else {
      return fromBits(kCanonicalDoubleNaN);
    }
  }

  static UInt toBits(T value) {
    UInt bits;
    static_assert(sizeof(bits) == sizeof(value));
    ::memcpy(&bits, &value, sizeof(value));
    return bits;
  }

  static T fromBits(UInt bits) {
    T value;
    ::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  struct Hash {
    size_t operator()(T value) const {
      return folly::hasher<UInt>{}(toBits(normalize(value)));
    }
  };

  struct EqualTo {
    bool operator()(T left, T right) const {
      return toBits(normalize(left)) == toBits(normalize(right));
    }
  };
};

template <>
struct DistinctKeyTraits<float> : FloatingPointDistinctKeyTraits<float> {};

template <>
struct DistinctKeyTraits<double> : FloatingPointDistinctKeyTraits<double> {};

template <typename T>
struct DistinctCountsAccumulator {
  using Traits = DistinctKeyTraits<T>;
  using Allocator = AlignedStlAllocator<std::pair<const T, int64_t>, 16>;
  using Counts = folly::F14FastMap<
      T,
      int64_t,
      typename Traits::Hash,
      typename Traits::EqualTo,
      Allocator>;

  explicit DistinctCountsAccumulator(HashStringAllocator* allocator)
      : counts{0, typename Traits::Hash{}, typename Traits::EqualTo{}, Allocator(allocator)},
        strings(allocator) {}

  ~DistinctCountsAccumulator() {
    if constexpr (std::is_same_v<T, StringView>) {
      for (const auto& [key, count] : counts) {
        strings.free(key);
      }
    }
  }

  Counts counts;
  aggregate::ValueSet strings;
  int64_t nullCount{0};
  // Freshness is an input contract, not a function of map/inner contents. An
  // empty intermediate still makes the destination non-fresh.
  bool hasInput{false};
};

template <typename T>
class StatefulDistinctAggregate final : public exec::Aggregate,
                                        public RetractableAggregate {
  using AccumulatorType = DistinctCountsAccumulator<T>;

  static constexpr uint8_t kInnerNullMask = 1;
  static constexpr uint8_t kInnerInitializedMask = 2;

 public:
  StatefulDistinctAggregate(
      std::unique_ptr<exec::Aggregate> inner,
      TypePtr inputType,
      TypePtr intermediateType)
      : exec::Aggregate(inner->resultType()),
        inner_(std::move(inner)),
        innerRetractable_(dynamic_cast<RetractableAggregate*>(inner_.get())),
        inputType_(std::move(inputType)),
        intermediateType_(std::move(intermediateType)),
        innerRelativeOffset_(bits::roundUp(
            static_cast<int32_t>(sizeof(AccumulatorType) + 1),
            inner_->accumulatorAlignmentSize())) {}

  int32_t accumulatorFixedWidthSize() const override {
    return innerRelativeOffset_ + inner_->accumulatorFixedWidthSize();
  }

  int32_t accumulatorAlignmentSize() const override {
    return std::max<int32_t>(
        static_cast<int32_t>(alignof(AccumulatorType)),
        inner_->accumulatorAlignmentSize());
  }

  bool accumulatorUsesExternalMemory() const override {
    // RowContainer::clear() must run the destructors of both the map and the
    // inner accumulator before releasing their allocator-backed storage.
    return true;
  }

  bool isFixedSize() const override {
    return false;
  }

  void addRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    VELOX_CHECK_EQ(args.size(), 1);
    if (!rows.hasSelections()) {
      return;
    }
    auto transitions = updateRawCounts(groups, rows, args[0], 1);
    if (transitions.hasSelections()) {
      inner_->addRawInput(groups, transitions, args, false);
    }
  }

  void addSingleGroupRawInput(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    VELOX_CHECK_EQ(args.size(), 1);
    if (!rows.hasSelections()) {
      return;
    }
    auto transitions = updateRawCounts(group, rows, args[0], 1);
    if (transitions.hasSelections()) {
      inner_->addSingleGroupRawInput(group, transitions, args, false);
    }
  }

  void retractRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    VELOX_CHECK_EQ(args.size(), 1);
    VELOX_CHECK_NOT_NULL(
        innerRetractable_, "The inner aggregate does not support retraction");
    if (!rows.hasSelections()) {
      return;
    }
    auto transitions = updateRawCounts(groups, rows, args[0], -1);
    if (transitions.hasSelections()) {
      innerRetractable_->retractRawInput(groups, transitions, args, false);
    }
  }

  void addIntermediateResults(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    VELOX_CHECK_EQ(args.size(), 1);
    if (!rows.hasSelections()) {
      return;
    }
    checkIntermediateType(*args[0]);
    DecodedVector decoded(*args[0], rows);

    // Validate every destination up front. In particular, repeated group
    // pointers would turn the second row into a forbidden non-fresh merge.
    std::unordered_set<char*> destinations;
    rows.applyToSelected([&](vector_size_t row) {
      VELOX_USER_CHECK(
          !decoded.isNullAt(row),
          "DISTINCT intermediate top-level ROW must not be null");
      auto* accumulator = value<AccumulatorType>(groups[row]);
      VELOX_USER_CHECK(
          !accumulator->hasInput,
          "DISTINCT intermediate input requires a fresh destination");
      VELOX_USER_CHECK(
          destinations.insert(groups[row]).second,
          "DISTINCT intermediate input cannot merge rows into one destination");
    });

    rows.applyToSelected([&](vector_size_t row) {
      auto single = copySingleIntermediate(decoded, row);
      restoreOne(groups[row], *single->template as<RowVector>());
    });
  }

  void addSingleGroupIntermediateResults(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    VELOX_CHECK_EQ(args.size(), 1);
    if (!rows.hasSelections()) {
      return;
    }
    VELOX_USER_CHECK_EQ(
        rows.countSelected(),
        1,
        "DISTINCT intermediate input accepts exactly one fresh row");
    checkIntermediateType(*args[0]);
    DecodedVector decoded(*args[0], rows);
    rows.applyToSelected([&](vector_size_t row) {
      VELOX_USER_CHECK(
          !decoded.isNullAt(row),
          "DISTINCT intermediate top-level ROW must not be null");
      VELOX_USER_CHECK(
          !value<AccumulatorType>(group)->hasInput,
          "DISTINCT intermediate input requires a fresh destination");
    });
    rows.applyToSelected([&](vector_size_t row) {
      auto single = copySingleIntermediate(decoded, row);
      restoreOne(group, *single->template as<RowVector>());
    });
  }

  void extractValues(char** groups, int32_t numGroups, VectorPtr* result)
      override {
    inner_->extractValues(groups, numGroups, result);
  }

  void extractAccumulators(char** groups, int32_t numGroups, VectorPtr* result)
      override {
    auto* rowResult = (*result)->as<RowVector>();
    VELOX_CHECK_NOT_NULL(rowResult);
    VELOX_CHECK(*rowResult->type() == *intermediateType_);
    rowResult->resize(numGroups);
    rowResult->clearAllNulls();

    auto countsVector = BaseVector::create(
        MAP(inputType_, BIGINT()), numGroups, rowResult->pool());
    auto* counts = countsVector->as<MapVector>();
    auto nullCountsVector =
        BaseVector::create(BIGINT(), numGroups, rowResult->pool());
    auto* nullCounts = nullCountsVector->as<FlatVector<int64_t>>();

    size_t totalCount = 0;
    const auto maxVectorSize =
        static_cast<size_t>(std::numeric_limits<vector_size_t>::max());
    for (int32_t i = 0; i < numGroups; ++i) {
      const auto* accumulator = value<AccumulatorType>(groups[i]);
      VELOX_CHECK_LE(accumulator->counts.size(), maxVectorSize - totalCount);
      totalCount += accumulator->counts.size();
    }
    counts->mapKeys()->resize(static_cast<vector_size_t>(totalCount));
    counts->mapValues()->resize(static_cast<vector_size_t>(totalCount));
    counts->resetNulls();
    counts->mapKeys()->resetNulls();
    counts->mapValues()->resetNulls();
    auto* keys = counts->mapKeys()->as<FlatVector<T>>();
    auto* values = counts->mapValues()->as<FlatVector<int64_t>>();
    VELOX_CHECK_NOT_NULL(keys);
    VELOX_CHECK_NOT_NULL(values);

    vector_size_t offset = 0;
    for (int32_t i = 0; i < numGroups; ++i) {
      const auto* accumulator = value<AccumulatorType>(groups[i]);
      counts->setOffsetAndSize(
          i, offset, static_cast<vector_size_t>(accumulator->counts.size()));
      for (const auto& [key, count] : accumulator->counts) {
        // FlatVector<StringView>::set deep-copies out-of-line strings. The
        // result therefore does not borrow this accumulator's string storage.
        keys->set(offset, key);
        values->set(offset, count);
        ++offset;
      }
      nullCounts->set(i, accumulator->nullCount);
    }

    rowResult->childAt(0) = std::move(countsVector);
    rowResult->childAt(1) = std::move(nullCountsVector);
    inner_->extractAccumulators(groups, numGroups, &rowResult->childAt(2));
  }

 protected:
  void setAllocatorInternal(HashStringAllocator* allocator) override {
    exec::Aggregate::setAllocatorInternal(allocator);
    inner_->setAllocator(allocator);
  }

  void setOffsetsInternal(
      int32_t offset,
      int32_t nullByte,
      uint8_t nullMask,
      int32_t initializedByte,
      uint8_t initializedMask,
      int32_t rowSizeOffset) override {
    exec::Aggregate::setOffsetsInternal(
        offset,
        nullByte,
        nullMask,
        initializedByte,
        initializedMask,
        rowSizeOffset);
    innerFlagsOffset_ = offset_ + static_cast<int32_t>(sizeof(AccumulatorType));
    inner_->setOffsets(
        offset_ + innerRelativeOffset_,
        innerFlagsOffset_,
        kInnerNullMask,
        innerFlagsOffset_,
        kInnerInitializedMask,
        rowSizeOffset);
  }

  void initializeNewGroupsInternal(
      char** groups,
      folly::Range<const vector_size_t*> indices) override {
    for (auto index : indices) {
      new (groups[index] + offset_) AccumulatorType(allocator_);
      groups[index][innerFlagsOffset_] = 0;
    }
    inner_->initializeNewGroups(groups, indices);
  }

  void destroyInternal(folly::Range<char**> groups) override {
    for (auto* group : groups) {
      if (group[innerFlagsOffset_] & kInnerInitializedMask) {
        inner_->destroy(folly::Range<char**>(&group, 1));
      }
      destroyAccumulator<AccumulatorType>(group);
      group[innerFlagsOffset_] = 0;
    }
  }

  void clearInternal() override {
    exec::Aggregate::clearInternal();
    // clear() has no row list; per-row maps and inner accumulators are released
    // by destroy(), not by substituting a global clear for row destruction.
    inner_->clear();
  }

 private:
  template <typename Group>
  SelectivityVector updateRawCounts(
      Group groupOrGroups,
      const SelectivityVector& rows,
      const VectorPtr& input,
      int64_t delta) {
    DecodedVector decoded(*input, rows);
    SelectivityVector transitions(rows.size(), false);
    rows.applyToSelected([&](vector_size_t row) {
      char* group = [&]() {
        if constexpr (std::is_same_v<Group, char**>) {
          return groupOrGroups[row];
        } else {
          return groupOrGroups;
        }
      }();
      auto* accumulator = value<AccumulatorType>(group);
      accumulator->hasInput = true;
      if (decoded.isNullAt(row)) {
        accumulator->nullCount =
            functions::checkedPlus<int64_t>(accumulator->nullCount, delta);
        return;
      }

      bool transition;
      {
        // End the outer tracker scope before any inner update. The inner
        // aggregate tracks its own allocations against the same row-size slot.
        auto tracker = trackRowSize(group);
        transition = updateCount(
            *accumulator,
            DistinctKeyTraits<T>::normalize(decoded.valueAt<T>(row)),
            delta);
      }
      if (transition) {
        transitions.setValid(row, true);
      }
    });
    transitions.updateBounds();
    return transitions;
  }

  bool updateCount(AccumulatorType& accumulator, T key, int64_t delta) {
    VELOX_DCHECK(delta == 1 || delta == -1);
    auto& counts = accumulator.counts;
    auto it = counts.find(key);
    const int64_t previous = it == counts.end() ? 0 : it->second;
    const int64_t current = functions::checkedPlus<int64_t>(previous, delta);
    const bool transition =
        delta > 0 ? previous <= 0 && current > 0 : previous > 0 && current <= 0;
    if (current == 0) {
      if (it != counts.end()) {
        if constexpr (std::is_same_v<T, StringView>) {
          const auto ownedKey = it->first;
          counts.erase(it);
          accumulator.strings.free(ownedKey);
        } else {
          counts.erase(it);
        }
      }
    } else if (it == counts.end()) {
      counts.emplace(ownKey(accumulator, key), current);
    } else {
      it->second = current;
    }
    return transition;
  }

  T ownKey(AccumulatorType& accumulator, T key) {
    if constexpr (std::is_same_v<T, StringView>) {
      if (!key.isInline()) {
        return accumulator.strings.write(key);
      }
    }
    return key;
  }

  void checkIntermediateType(const BaseVector& input) const {
    VELOX_USER_CHECK(
        *input.type() == *intermediateType_,
        "Unexpected DISTINCT intermediate type: {}, expected {}",
        input.type()->toString(),
        intermediateType_->toString());
  }

  VectorPtr copySingleIntermediate(
      const DecodedVector& decoded,
      vector_size_t row) const {
    auto single = BaseVector::create(intermediateType_, 1, allocator_->pool());
    single->copy(decoded.base(), 0, decoded.index(row), 1);
    return single;
  }

  void restoreOne(char* group, const RowVector& intermediate) {
    VELOX_CHECK_EQ(intermediate.size(), 1);
    auto* accumulator = value<AccumulatorType>(group);
    VELOX_USER_CHECK(
        !accumulator->hasInput,
        "DISTINCT intermediate input requires a fresh destination");

    const auto& countsVector = intermediate.childAt(0);
    const auto* counts = countsVector->as<MapVector>();
    VELOX_USER_CHECK_NOT_NULL(counts);
    DecodedVector decodedNullCounts(*intermediate.childAt(1));
    DecodedVector decodedKeys(*counts->mapKeys());
    DecodedVector decodedValues(*counts->mapValues());
    VELOX_USER_CHECK(
        !counts->isNullAt(0) && !decodedNullCounts.isNullAt(0),
        "DISTINCT counts and nullCount intermediate fields must not be null");

    // Mark the intermediate as consumed before making changes, so even a
    // failed restore cannot subsequently be mistaken for a fresh destination.
    accumulator->hasInput = true;
    {
      auto tracker = trackRowSize(group);
      accumulator->nullCount = decodedNullCounts.valueAt<int64_t>(0);
      const auto mapOffset = counts->offsetAt(0);
      const auto mapSize = counts->sizeAt(0);
      for (vector_size_t i = 0; i < mapSize; ++i) {
        const auto entry = mapOffset + i;
        VELOX_USER_CHECK(
            !decodedKeys.isNullAt(entry) && !decodedValues.isNullAt(entry),
            "DISTINCT intermediate map keys and counts must not be null");
        const auto count = decodedValues.valueAt<int64_t>(entry);
        VELOX_USER_CHECK_NE(
            count, 0, "DISTINCT intermediate map must not contain zero counts");
        auto key =
            DistinctKeyTraits<T>::normalize(decodedKeys.valueAt<T>(entry));
        VELOX_USER_CHECK(
            accumulator->counts.find(key) == accumulator->counts.end(),
            "DISTINCT intermediate map contains a duplicate key");
        accumulator->counts.emplace(ownKey(*accumulator, key), count);
      }
    }

    // Restoring counts never creates raw transitions. Feed the original inner
    // intermediate exactly once, including when it is null or the map is empty.
    SelectivityVector oneRow(1);
    std::vector<VectorPtr> innerInput{intermediate.childAt(2)};
    inner_->addSingleGroupIntermediateResults(group, oneRow, innerInput, false);
  }

  std::unique_ptr<exec::Aggregate> inner_;
  RetractableAggregate* innerRetractable_;
  const TypePtr inputType_;
  const TypePtr intermediateType_;
  const int32_t innerRelativeOffset_;
  int32_t innerFlagsOffset_{0};
};

template <typename T>
std::unique_ptr<exec::Aggregate> createTypedDistinctAggregate(
    std::unique_ptr<exec::Aggregate> inner,
    const TypePtr& inputType,
    const TypePtr& innerIntermediateType) {
  return std::make_unique<StatefulDistinctAggregate<T>>(
      std::move(inner),
      inputType,
      distinctIntermediateType(inputType, innerIntermediateType));
}

} // namespace

TypePtr distinctIntermediateType(
    const TypePtr& inputType,
    const TypePtr& innerIntermediateType) {
  return ROW(
      {"counts", "nullCount", "inner"},
      {MAP(inputType, BIGINT()), BIGINT(), innerIntermediateType});
}

std::unique_ptr<exec::Aggregate> createDistinctAggregate(
    std::unique_ptr<exec::Aggregate> inner,
    const TypePtr& inputType,
    const TypePtr& innerIntermediateType,
    bool needRetraction) {
  VELOX_USER_CHECK(inner != nullptr);
  VELOX_USER_CHECK(inputType != nullptr && innerIntermediateType != nullptr);
  if (needRetraction) {
    VELOX_USER_CHECK(
        dynamic_cast<RetractableAggregate*>(inner.get()) != nullptr,
        "DISTINCT retraction requires a retractable inner aggregate");
  }
  VELOX_USER_CHECK(
      !inputType->providesCustomComparison(),
      "DISTINCT input type with custom comparison is not supported: {}",
      inputType->toString());

  switch (inputType->kind()) {
    case TypeKind::BOOLEAN:
      return createTypedDistinctAggregate<bool>(
          std::move(inner), inputType, innerIntermediateType);
    case TypeKind::TINYINT:
      return createTypedDistinctAggregate<int8_t>(
          std::move(inner), inputType, innerIntermediateType);
    case TypeKind::SMALLINT:
      return createTypedDistinctAggregate<int16_t>(
          std::move(inner), inputType, innerIntermediateType);
    case TypeKind::INTEGER:
      return createTypedDistinctAggregate<int32_t>(
          std::move(inner), inputType, innerIntermediateType);
    case TypeKind::BIGINT:
      return createTypedDistinctAggregate<int64_t>(
          std::move(inner), inputType, innerIntermediateType);
    case TypeKind::HUGEINT:
      return createTypedDistinctAggregate<int128_t>(
          std::move(inner), inputType, innerIntermediateType);
    case TypeKind::REAL:
      return createTypedDistinctAggregate<float>(
          std::move(inner), inputType, innerIntermediateType);
    case TypeKind::DOUBLE:
      return createTypedDistinctAggregate<double>(
          std::move(inner), inputType, innerIntermediateType);
    case TypeKind::TIMESTAMP:
      return createTypedDistinctAggregate<Timestamp>(
          std::move(inner), inputType, innerIntermediateType);
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      return createTypedDistinctAggregate<StringView>(
          std::move(inner), inputType, innerIntermediateType);
    default:
      VELOX_USER_FAIL(
          "DISTINCT input type is not supported: {}", inputType->toString());
  }
}

} // namespace facebook::velox::stateful
