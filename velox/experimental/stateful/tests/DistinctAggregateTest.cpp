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
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "velox/common/base/Exceptions.h"
#include "velox/exec/RowContainer.h"
#include "velox/experimental/stateful/agg/DistinctAggregate.h"
#include "velox/experimental/stateful/agg/RetractableAggregate.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::stateful {
namespace {

struct InnerProbe {
  HashStringAllocator* allocator{nullptr};
  int32_t offset{-1};
  int32_t nullByte{-1};
  uint8_t nullMask{0};
  int32_t initializedByte{-1};
  uint8_t initializedMask{0};
  int32_t rowSizeOffset{-1};
  int allocatorCalls{0};
  int setOffsetsCalls{0};
  int initializeCalls{0};
  int initializedRows{0};
  int destroyedRows{0};
  int destructorCalls{0};
  int addCalls{0};
  int addRows{0};
  int retractCalls{0};
  int retractRows{0};
  int restoreCalls{0};
  int restoreRows{0};
  int extractValueCalls{0};
  int extractAccumulatorCalls{0};
  int clearCalls{0};
  int nullRawRowsSeen{0};
};

// A fixed-width count with deliberately over-aligned storage. It counts every
// non-null row the decorator forwards and records every observable call.
class InstrumentedCount final : public exec::Aggregate,
                                public RetractableAggregate {
 public:
  explicit InstrumentedCount(std::shared_ptr<InnerProbe> probe)
      : exec::Aggregate(BIGINT()), probe_(std::move(probe)) {}

  ~InstrumentedCount() override {
    ++probe_->destructorCalls;
  }

  int32_t accumulatorFixedWidthSize() const override {
    return sizeof(int64_t);
  }

  int32_t accumulatorAlignmentSize() const override {
    return 16;
  }

  void addRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    ++probe_->addCalls;
    probe_->addRows += rows.countSelected();
    updateRaw(groups, rows, args, 1);
  }

  void addSingleGroupRawInput(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    ++probe_->addCalls;
    probe_->addRows += rows.countSelected();
    updateRaw(group, rows, args, 1);
  }

  void retractRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    ++probe_->retractCalls;
    probe_->retractRows += rows.countSelected();
    updateRaw(groups, rows, args, -1);
  }

  void addIntermediateResults(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    restore(groups, rows, args);
  }

  void addSingleGroupIntermediateResults(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    restore(group, rows, args);
  }

  void extractValues(char** groups, int32_t numGroups, VectorPtr* result)
      override {
    ++probe_->extractValueCalls;
    extract(groups, numGroups, result);
  }

  void extractAccumulators(char** groups, int32_t numGroups, VectorPtr* result)
      override {
    ++probe_->extractAccumulatorCalls;
    extract(groups, numGroups, result);
  }

 protected:
  void setAllocatorInternal(HashStringAllocator* allocator) override {
    exec::Aggregate::setAllocatorInternal(allocator);
    ++probe_->allocatorCalls;
    probe_->allocator = allocator;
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
    ++probe_->setOffsetsCalls;
    probe_->offset = offset;
    probe_->nullByte = nullByte;
    probe_->nullMask = nullMask;
    probe_->initializedByte = initializedByte;
    probe_->initializedMask = initializedMask;
    probe_->rowSizeOffset = rowSizeOffset;
  }

  void initializeNewGroupsInternal(
      char** groups,
      folly::Range<const vector_size_t*> indices) override {
    ++probe_->initializeCalls;
    probe_->initializedRows += indices.size();
    for (auto index : indices) {
      *value<int64_t>(groups[index]) = 0;
    }
  }

  void destroyInternal(folly::Range<char**> groups) override {
    for (auto* group : groups) {
      if (isInitialized(group)) {
        ++probe_->destroyedRows;
        *value<int64_t>(group) = 0;
      }
    }
  }

  void clearInternal() override {
    exec::Aggregate::clearInternal();
    ++probe_->clearCalls;
  }

 private:
  template <typename Group>
  void updateRaw(
      Group groupOrGroups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      int64_t delta) {
    DecodedVector decoded(*args[0], rows);
    rows.applyToSelected([&](vector_size_t row) {
      if (decoded.isNullAt(row)) {
        ++probe_->nullRawRowsSeen;
        return;
      }
      char* group = [&]() {
        if constexpr (std::is_same_v<Group, char**>) {
          return groupOrGroups[row];
        } else {
          return groupOrGroups;
        }
      }();
      *value<int64_t>(group) += delta;
    });
  }

  template <typename Group>
  void restore(
      Group groupOrGroups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args) {
    ++probe_->restoreCalls;
    probe_->restoreRows += rows.countSelected();
    DecodedVector decoded(*args[0], rows);
    rows.applyToSelected([&](vector_size_t row) {
      if (decoded.isNullAt(row)) {
        return;
      }
      char* group = [&]() {
        if constexpr (std::is_same_v<Group, char**>) {
          return groupOrGroups[row];
        } else {
          return groupOrGroups;
        }
      }();
      *value<int64_t>(group) += decoded.valueAt<int64_t>(row);
    });
  }

  void extract(char** groups, int32_t numGroups, VectorPtr* result) {
    auto* values = (*result)->as<FlatVector<int64_t>>();
    VELOX_CHECK_NOT_NULL(values);
    values->resize(numGroups);
    for (int32_t i = 0; i < numGroups; ++i) {
      values->set(i, *value<int64_t>(groups[i]));
    }
  }

  std::shared_ptr<InnerProbe> probe_;
};

// One real accumulator RowContainer, without any GroupAggregator machinery.
// Member order makes rows destroy their accumulators before the function dies.
class AggregateLab {
 public:
  AggregateLab(
      memory::MemoryPool* pool,
      TypePtr inputType,
      std::shared_ptr<InnerProbe> probe = nullptr)
      : pool_(pool),
        inputType_(std::move(inputType)),
        probe_(
            probe != nullptr ? std::move(probe)
                             : std::make_shared<InnerProbe>()),
        intermediateType_(distinctIntermediateType(inputType_, BIGINT())) {
    aggregate_ = createDistinctAggregate(
        std::make_unique<InstrumentedCount>(probe_),
        inputType_,
        BIGINT(),
        true);
    std::vector<exec::Accumulator> accumulators;
    accumulators.emplace_back(aggregate_.get(), intermediateType_);
    rows_ = std::make_unique<exec::RowContainer>(
        std::vector<TypePtr>{},
        true,
        accumulators,
        std::vector<TypePtr>{},
        false,
        false,
        false,
        false,
        pool_);
    aggregate_->setAllocator(&rows_->stringAllocator());
    const auto column = rows_->columnAt(0);
    aggregate_->setOffsets(
        column.offset(),
        column.nullByte(),
        column.nullMask(),
        column.initializedByte(),
        column.initializedMask(),
        rows_->rowSizeOffset());
  }

  char* makeRow() {
    char* row = rows_->newRow();
    const vector_size_t index = 0;
    aggregate_->initializeNewGroups(
        &row, folly::Range<const vector_size_t*>(&index, 1));
    return row;
  }

  void add(char* row, const VectorPtr& input, bool singleGroup = false) {
    SelectivityVector rows(input->size());
    if (singleGroup) {
      aggregate_->addSingleGroupRawInput(row, rows, {input}, false);
      return;
    }
    std::vector<char*> groups(input->size(), row);
    aggregate_->addRawInput(groups.data(), rows, {input}, false);
  }

  void retract(char* row, const VectorPtr& input) {
    std::vector<char*> groups(input->size(), row);
    SelectivityVector rows(input->size());
    auto* retractable = dynamic_cast<RetractableAggregate*>(aggregate_.get());
    VELOX_CHECK_NOT_NULL(retractable);
    retractable->retractRawInput(groups.data(), rows, {input}, false);
  }

  void restore(char* row, const VectorPtr& input) {
    aggregate_->addSingleGroupIntermediateResults(
        row, SelectivityVector(1), {input}, false);
  }

  void restoreBatch(std::vector<char*> groups, const VectorPtr& input) {
    SelectivityVector rows(input->size());
    aggregate_->addIntermediateResults(groups.data(), rows, {input}, false);
  }

  VectorPtr intermediates(std::vector<char*> groups) {
    VectorPtr result =
        BaseVector::create(intermediateType_, groups.size(), pool_);
    aggregate_->extractAccumulators(groups.data(), groups.size(), &result);
    return result;
  }

  VectorPtr intermediate(char* row) {
    return intermediates({row});
  }

  std::vector<int64_t> values(std::vector<char*> groups) {
    VectorPtr result = BaseVector::create(BIGINT(), groups.size(), pool_);
    aggregate_->extractValues(groups.data(), groups.size(), &result);
    std::vector<int64_t> values;
    values.reserve(groups.size());
    for (vector_size_t i = 0; i < result->size(); ++i) {
      values.push_back(result->asFlatVector<int64_t>()->valueAt(i));
    }
    return values;
  }

  int64_t value(char* row) {
    return values({row})[0];
  }

  void erase(char* row) {
    rows_->eraseRows(folly::Range<char**>(&row, 1));
  }

  void clear() {
    aggregate_->clear();
  }

  const std::shared_ptr<InnerProbe>& probe() const {
    return probe_;
  }

  exec::RowColumn outerColumn() const {
    return rows_->columnAt(0);
  }

  HashStringAllocator& allocator() {
    return rows_->stringAllocator();
  }

  int32_t rowSizeOffset() const {
    return rows_->rowSizeOffset();
  }

  const exec::Aggregate& aggregate() const {
    return *aggregate_;
  }

 private:
  memory::MemoryPool* pool_;
  TypePtr inputType_;
  std::shared_ptr<InnerProbe> probe_;
  TypePtr intermediateType_;
  std::unique_ptr<exec::Aggregate> aggregate_;
  std::unique_ptr<exec::RowContainer> rows_;
};

struct BigintState {
  std::map<int64_t, int64_t> counts;
  int64_t nullCount{0};
  std::optional<int64_t> inner;

  bool operator==(const BigintState& other) const {
    return counts == other.counts && nullCount == other.nullCount &&
        inner == other.inner;
  }
};

BigintState bigintState(const VectorPtr& intermediate, vector_size_t row = 0) {
  const auto* rows = intermediate->as<RowVector>();
  const auto* map = rows->childAt(0)->as<MapVector>();
  const auto* keys = map->mapKeys()->asFlatVector<int64_t>();
  const auto* counts = map->mapValues()->asFlatVector<int64_t>();
  BigintState state;
  for (vector_size_t i = 0; i < map->sizeAt(row); ++i) {
    const auto entry = map->offsetAt(row) + i;
    state.counts[keys->valueAt(entry)] = counts->valueAt(entry);
  }
  state.nullCount = rows->childAt(1)->asFlatVector<int64_t>()->valueAt(row);
  const auto* inner = rows->childAt(2)->asFlatVector<int64_t>();
  if (!inner->isNullAt(row)) {
    state.inner = inner->valueAt(row);
  }
  return state;
}

vector_size_t mapSize(const VectorPtr& intermediate) {
  return intermediate->as<RowVector>()->childAt(0)->as<MapVector>()->sizeAt(0);
}

class DistinctAggregateTest : public testing::Test,
                              public test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance({});
  }
};

TEST_F(DistinctAggregateTest, transitionsOffsetsAndSideEffectFreeExtract) {
  AggregateLab lab(pool(), BIGINT());
  const auto& probe = *lab.probe();
  char* row = lab.makeRow();
  const auto outer = lab.outerColumn();

  EXPECT_EQ(1, probe.allocatorCalls);
  EXPECT_EQ(&lab.allocator(), probe.allocator);
  EXPECT_EQ(1, probe.setOffsetsCalls);
  EXPECT_GT(probe.offset, outer.offset());
  EXPECT_EQ(0, probe.offset % 16);
  EXPECT_NE(outer.nullByte(), probe.nullByte);
  EXPECT_EQ(probe.nullByte, probe.initializedByte);
  EXPECT_EQ(1, probe.nullMask);
  EXPECT_EQ(2, probe.initializedMask);
  EXPECT_EQ(lab.rowSizeOffset(), probe.rowSizeOffset);
  EXPECT_TRUE(row[outer.initializedByte()] & outer.initializedMask());
  EXPECT_TRUE(row[probe.initializedByte] & probe.initializedMask);
  EXPECT_EQ(1, probe.initializeCalls);
  EXPECT_EQ(1, probe.initializedRows);
  EXPECT_EQ(0, probe.destroyedRows);

  lab.add(row, makeFlatVector<int64_t>(std::vector<int64_t>{7, 7, 8}));
  EXPECT_EQ(1, probe.addCalls);
  EXPECT_EQ(2, probe.addRows);
  EXPECT_EQ(
      (std::map<int64_t, int64_t>{{7, 2}, {8, 1}}),
      bigintState(lab.intermediate(row)).counts);
  lab.add(row, makeFlatVector<int64_t>(std::vector<int64_t>{7}), true);
  EXPECT_EQ(1, probe.addCalls);

  const auto before = bigintState(lab.intermediate(row));
  EXPECT_EQ((std::map<int64_t, int64_t>{{7, 3}, {8, 1}}), before.counts);
  EXPECT_EQ(0, before.nullCount);
  EXPECT_EQ(2, before.inner);
  EXPECT_EQ(2, lab.value(row));
  EXPECT_EQ(before, bigintState(lab.intermediate(row)));
  EXPECT_EQ(2, lab.value(row));
  EXPECT_EQ(2, probe.extractValueCalls);
  EXPECT_EQ(3, probe.extractAccumulatorCalls);
  EXPECT_EQ(1, probe.addCalls);
  EXPECT_EQ(0, probe.retractCalls);
  EXPECT_EQ(0, probe.restoreCalls);

  lab.retract(row, makeFlatVector<int64_t>(std::vector<int64_t>{7, 7}));
  EXPECT_EQ(0, probe.retractCalls);
  lab.retract(row, makeFlatVector<int64_t>(std::vector<int64_t>{7, 8}));
  EXPECT_EQ(1, probe.retractCalls);
  EXPECT_EQ(2, probe.retractRows);
  EXPECT_EQ(0, lab.value(row));
  lab.add(row, makeFlatVector<int64_t>(std::vector<int64_t>{8}));
  EXPECT_EQ(2, probe.addCalls);
  EXPECT_EQ(1, lab.value(row));
  EXPECT_EQ(0, probe.nullRawRowsSeen);
}

TEST_F(DistinctAggregateTest, restoredMultiplicityUsesCheckedBigint) {
  AggregateLab source(pool(), BIGINT());
  auto* original = source.makeRow();
  auto input = makeFlatVector<int64_t>(std::vector<int64_t>{7});
  source.add(original, input);
  auto snapshot = source.intermediate(original);
  auto* map = snapshot->as<RowVector>()->childAt(0)->as<MapVector>();
  auto* counts = map->mapValues()->asFlatVector<int64_t>();
  for (int64_t count :
       {int64_t{1} << 32, std::numeric_limits<int64_t>::max()}) {
    counts->set(map->offsetAt(0), count);
    AggregateLab lab(pool(), BIGINT());
    auto* row = lab.makeRow();
    lab.restore(row, snapshot);
    if (count == std::numeric_limits<int64_t>::max()) {
      EXPECT_THROW(lab.add(row, input), VeloxException);
    }
    lab.retract(row, input);
    EXPECT_EQ(count - 1, bigintState(lab.intermediate(row)).counts.at(7));
    EXPECT_EQ(1, lab.value(row));
  }
}

TEST_F(DistinctAggregateTest, freshRestoreRestoresCountsNullAndInnerOnce) {
  AggregateLab source(pool(), BIGINT());
  char* sourceRow = source.makeRow();
  source.add(
      sourceRow,
      makeNullableFlatVector<int64_t>(
          std::vector<std::optional<int64_t>>{1, 1, 2, std::nullopt}));
  auto snapshot = source.intermediate(sourceRow);
  const auto expected = bigintState(snapshot);

  AggregateLab restored(pool(), BIGINT());
  const auto& probe = *restored.probe();
  char* row = restored.makeRow();
  restored.restore(row, snapshot);
  EXPECT_EQ(1, probe.restoreCalls);
  EXPECT_EQ(1, probe.restoreRows);
  EXPECT_EQ(0, probe.addCalls);
  EXPECT_EQ(0, probe.retractCalls);
  EXPECT_EQ(expected, bigintState(restored.intermediate(row)));
  EXPECT_EQ(2, restored.value(row));

  restored.add(row, makeFlatVector<int64_t>(std::vector<int64_t>{1}), true);
  EXPECT_EQ(0, probe.addCalls);
  restored.retract(row, makeFlatVector<int64_t>(std::vector<int64_t>{1}));
  EXPECT_EQ(0, probe.retractCalls);
  restored.retract(row, makeFlatVector<int64_t>(std::vector<int64_t>{1, 1}));
  EXPECT_EQ(1, probe.retractCalls);
  EXPECT_EQ(1, probe.retractRows);
  EXPECT_EQ(1, restored.value(row));

  restored.retract(
      row,
      makeNullableFlatVector<int64_t>(
          std::vector<std::optional<int64_t>>{std::nullopt}));
  auto state = bigintState(restored.intermediate(row));
  EXPECT_EQ((std::map<int64_t, int64_t>{{2, 1}}), state.counts);
  EXPECT_EQ(0, state.nullCount);
  restored.retract(row, makeFlatVector<int64_t>(std::vector<int64_t>{2}));
  EXPECT_EQ(2, probe.retractCalls);
  EXPECT_EQ(0, restored.value(row));
  EXPECT_TRUE(bigintState(restored.intermediate(row)).counts.empty());
}

TEST_F(DistinctAggregateTest, nonFreshBatchRestoreFailsBeforeAnyStateChange) {
  AggregateLab source(pool(), BIGINT());
  char* source0 = source.makeRow();
  char* source1 = source.makeRow();
  source.add(source0, makeFlatVector<int64_t>(std::vector<int64_t>{10}));
  source.add(
      source1,
      makeNullableFlatVector<int64_t>(
          std::vector<std::optional<int64_t>>{20, 20, std::nullopt}));
  auto snapshot = source.intermediates({source0, source1});

  AggregateLab target(pool(), BIGINT());
  const auto& probe = *target.probe();
  char* fresh = target.makeRow();
  char* nonFresh = target.makeRow();
  target.add(nonFresh, makeFlatVector<int64_t>(std::vector<int64_t>{99}));
  auto before = target.intermediates({fresh, nonFresh});
  const auto before0 = bigintState(before, 0);
  const auto before1 = bigintState(before, 1);

  EXPECT_THROW(
      target.restoreBatch({fresh, nonFresh}, snapshot), VeloxException);
  EXPECT_EQ(1, probe.addCalls);
  EXPECT_EQ(0, probe.retractCalls);
  EXPECT_EQ(0, probe.restoreCalls);
  EXPECT_EQ(0, probe.destroyedRows);
  EXPECT_EQ(0, probe.clearCalls);
  EXPECT_EQ(1, probe.extractAccumulatorCalls);
  EXPECT_EQ(0, probe.extractValueCalls);

  auto after = target.intermediates({fresh, nonFresh});
  EXPECT_EQ(before0, bigintState(after, 0));
  EXPECT_EQ(before1, bigintState(after, 1));
  EXPECT_EQ((std::vector<int64_t>{0, 1}), target.values({fresh, nonFresh}));
}

TEST_F(DistinctAggregateTest, nullsNegativeCountsAndCompensation) {
  AggregateLab lab(pool(), BIGINT());
  const auto& probe = *lab.probe();
  char* row = lab.makeRow();

  lab.retract(row, makeFlatVector<int64_t>(std::vector<int64_t>{5}));
  lab.add(
      row,
      makeNullableFlatVector<int64_t>(
          std::vector<std::optional<int64_t>>{std::nullopt, std::nullopt}));
  lab.retract(
      row,
      makeNullableFlatVector<int64_t>(
          std::vector<std::optional<int64_t>>{std::nullopt}));
  auto state = bigintState(lab.intermediate(row));
  EXPECT_EQ((std::map<int64_t, int64_t>{{5, -1}}), state.counts);
  EXPECT_EQ(1, state.nullCount);
  EXPECT_EQ(0, state.inner);
  EXPECT_EQ(0, probe.addCalls);
  EXPECT_EQ(0, probe.retractCalls);

  lab.add(row, makeFlatVector<int64_t>(std::vector<int64_t>{5}));
  EXPECT_TRUE(bigintState(lab.intermediate(row)).counts.empty());
  lab.retract(row, makeFlatVector<int64_t>(std::vector<int64_t>{5, 5}));
  EXPECT_EQ(-2, bigintState(lab.intermediate(row)).counts[5]);
  lab.add(row, makeFlatVector<int64_t>(std::vector<int64_t>{5, 5}));
  EXPECT_TRUE(bigintState(lab.intermediate(row)).counts.empty());
  EXPECT_EQ(0, probe.addCalls);
  EXPECT_EQ(0, probe.retractCalls);

  lab.add(row, makeFlatVector<int64_t>(std::vector<int64_t>{5}));
  EXPECT_EQ(1, probe.addCalls);
  EXPECT_EQ(1, lab.value(row));
  lab.add(
      row,
      makeNullableFlatVector<int64_t>(
          std::vector<std::optional<int64_t>>{std::nullopt}));
  EXPECT_EQ(1, probe.addCalls);
  lab.retract(row, makeFlatVector<int64_t>(std::vector<int64_t>{5}));
  EXPECT_EQ(1, probe.retractCalls);
  EXPECT_EQ(0, lab.value(row));
  EXPECT_EQ(2, bigintState(lab.intermediate(row)).nullCount);
  EXPECT_EQ(0, probe.nullRawRowsSeen);
}

TEST_F(DistinctAggregateTest, hugeintAndDecimalUseAlignedLayout) {
  const int128_t a = (int128_t(1) << 100) + 23;
  const int128_t b = a + 47;
  for (const auto& type : std::vector<TypePtr>{HUGEINT(), DECIMAL(38, 10)}) {
    SCOPED_TRACE(type->toString());
    AggregateLab lab(pool(), type);
    const auto& probe = *lab.probe();
    char* row = lab.makeRow();
    EXPECT_GE(lab.aggregate().accumulatorAlignmentSize(), 16);
    EXPECT_EQ(0, reinterpret_cast<uintptr_t>(row + probe.offset) % 16);

    lab.add(
        row, makeFlatVector<int128_t>(std::vector<int128_t>{a, a, b}, type));
    EXPECT_EQ(2, lab.value(row));
    auto snapshot = lab.intermediate(row);
    EXPECT_EQ(2, mapSize(snapshot));

    AggregateLab restored(pool(), type);
    char* restoredRow = restored.makeRow();
    restored.restore(restoredRow, snapshot);
    EXPECT_EQ(1, restored.probe()->restoreCalls);
    EXPECT_EQ(2, restored.value(restoredRow));

    lab.retract(
        row, makeFlatVector<int128_t>(std::vector<int128_t>{a, a}, type));
    EXPECT_EQ(1, probe.retractCalls);
    EXPECT_EQ(1, lab.value(row));
    lab.add(row, makeFlatVector<int128_t>(std::vector<int128_t>{a}, type));
    EXPECT_EQ(2, lab.value(row));
  }
}

TEST_F(DistinctAggregateTest, clearEraseAndDestructionReleaseRowsOnce) {
  auto probe = std::make_shared<InnerProbe>();
  {
    AggregateLab lab(pool(), BIGINT(), probe);
    char* erased = lab.makeRow();
    char* live = lab.makeRow();
    EXPECT_EQ(2, probe->initializeCalls);
    EXPECT_EQ(2, probe->initializedRows);

    lab.clear();
    EXPECT_EQ(1, probe->clearCalls);
    EXPECT_EQ(0, probe->destroyedRows);
    lab.erase(erased);
    EXPECT_EQ(1, probe->destroyedRows);
    const auto outer = lab.outerColumn();
    EXPECT_FALSE(erased[outer.initializedByte()] & outer.initializedMask());
    EXPECT_FALSE(erased[probe->initializedByte] & probe->initializedMask);
    EXPECT_NE(nullptr, live);
  }
  EXPECT_EQ(2, probe->destroyedRows);
  EXPECT_EQ(1, probe->destructorCalls);
}

} // namespace
} // namespace facebook::velox::stateful
