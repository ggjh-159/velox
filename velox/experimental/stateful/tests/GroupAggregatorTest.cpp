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

#include "velox/experimental/stateful/agg/GroupAggregator.h"

#include <folly/init/Init.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <initializer_list>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/Expressions.h"
#include "velox/core/PlanFragment.h"
#include "velox/core/PlanNode.h"
#include "velox/exec/Driver.h"
#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/experimental/stateful/EmptyOperator.h"
#include "velox/experimental/stateful/RowKind.h"
#include "velox/experimental/stateful/StateKeySpec.h"
#include "velox/experimental/stateful/StatefulOperator.h"
#include "velox/experimental/stateful/StatefulPlanNode.h"
#include "velox/experimental/stateful/StatefulTask.h"
#include "velox/experimental/stateful/StreamElement.h"
#include "velox/experimental/stateful/agg/RetractableAggregate.h"
#include "velox/experimental/stateful/state/StateBackend.h"
#include "velox/experimental/stateful/state/heap/HashMapStateBackend.h"
#include "velox/experimental/stateful/tests/ByteKeyedStateBackend.h"
#include "velox/expression/FunctionSignature.h"
#include "velox/functions/lib/aggregates/SimpleNumericAggregate.h"
#ifdef VELOX_TEST_FLINK_DISTINCT
#include "velox/functions/flinksql/aggregates/RegisterAggregateFunctions.h"
#endif
#include "velox/functions/prestosql/aggregates/RegisterAggregateFunctions.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/SimpleVector.h"

#include <limits>

namespace facebook::velox::stateful::test {
namespace {

// A count with retraction support, registered under the SQL name "count"
// (both the no-argument count(*) and the one-argument count(x) forms) with
// overwrite, so this test binary resolves every count - a plan's own
// count(*), which a retracting plan may reuse as its record count - to one
// function that implements RetractableAggregate. The production count
// families land with the flinksql aggregates module; the operator path only
// needs a retract-capable count, which this fixture stands in for. Semantics
// follow Flink's CountAggFunction/Count1AggFunction: count(*) counts every
// row, count(x) counts non-null arguments, both filters apply to
// accumulation and retraction alike, and retraction does not stop at zero.
class RetractableCountForTest
    : public functions::aggregate::
          SimpleNumericAggregate<bool, int64_t, int64_t>,
      public stateful::RetractableAggregate {
  using BaseAggregate =
      functions::aggregate::SimpleNumericAggregate<bool, int64_t, int64_t>;

 public:
  explicit RetractableCountForTest(int64_t insertWeight)
      : BaseAggregate(BIGINT()), insertWeight_(insertWeight) {}

  int32_t accumulatorFixedWidthSize() const override {
    return sizeof(int64_t);
  }

  void extractValues(char** groups, int32_t numGroups, VectorPtr* result)
      override {
    BaseAggregate::doExtractValues(groups, numGroups, result, [&](char* group) {
      return *value<int64_t>(group);
    });
  }

  void addRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    countSelected(groups, rows, args, insertWeight_);
  }

  void retractRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    countSelected(groups, rows, args, -1);
  }

  void addSingleGroupRawInput(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    if (args.empty()) {
      addToGroup(group, rows.countSelected());
      return;
    }
    DecodedVector decoded(*args[0], rows);
    if (decoded.isConstantMapping()) {
      if (!decoded.isNullAt(0)) {
        addToGroup(group, rows.countSelected());
      }
    } else if (decoded.mayHaveNulls()) {
      int64_t nonNullCount = 0;
      rows.applyToSelected([&](vector_size_t i) {
        if (!decoded.isNullAt(i)) {
          ++nonNullCount;
        }
      });
      addToGroup(group, nonNullCount);
    } else {
      addToGroup(group, rows.countSelected());
    }
  }

  void addIntermediateResults(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    decodedIntermediate_.decode(*args[0], rows);
    rows.applyToSelected([&](vector_size_t i) {
      addToGroup(groups[i], decodedIntermediate_.valueAt<int64_t>(i));
    });
  }

  void addSingleGroupIntermediateResults(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    decodedIntermediate_.decode(*args[0], rows);
    int64_t count = 0;
    rows.applyToSelected([&](vector_size_t i) {
      if (!decodedIntermediate_.isNullAt(i)) {
        count += decodedIntermediate_.valueAt<int64_t>(i);
      }
    });
    addToGroup(group, count);
  }

 protected:
  void initializeNewGroupsInternal(
      char** groups,
      folly::Range<const vector_size_t*> indices) override {
    for (auto i : indices) {
      // The result of count is never null.
      *value<int64_t>(groups[i]) = static_cast<int64_t>(0);
    }
  }

 private:
  // Adds 'delta' (+1 accumulation, -1 retraction) per selected row, with
  // the argument's null filter applying to both directions.
  void countSelected(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      int64_t delta) {
    if (args.empty()) {
      rows.applyToSelected(
          [&](vector_size_t i) { addToGroup(groups[i], delta); });
      return;
    }
    DecodedVector decoded(*args[0], rows);
    if (decoded.isConstantMapping()) {
      if (!decoded.isNullAt(0)) {
        rows.applyToSelected(
            [&](vector_size_t i) { addToGroup(groups[i], delta); });
      }
    } else if (decoded.mayHaveNulls()) {
      rows.applyToSelected([&](vector_size_t i) {
        if (!decoded.isNullAt(i)) {
          addToGroup(groups[i], delta);
        }
      });
    } else {
      rows.applyToSelected(
          [&](vector_size_t i) { addToGroup(groups[i], delta); });
    }
  }

  inline void addToGroup(char* group, int64_t count) {
    *value<int64_t>(group) += count;
  }

  // A large weight seeds a live count(*) without materializing billions of
  // rows.
  const int64_t insertWeight_;
  DecodedVector decodedIntermediate_;
};

// A BIGINT sum with retraction support, registered under the name
// "retractable_sum" for this binary only: the production sum does not
// retract yet, and a retracting plan without a count(*) needs one
// retractable aggregate to drive the operator-owned record count. Insert
// semantics follow the baseline sum (null until a non-null row
// accumulates, null arguments skipped); retraction subtracts the row's
// contribution, as Flink's SumAggregate retract does.
// Test instrumentation: how often the retractable sum fixture is driven with
// input (add or retract). The FILTER test uses it to prove that a batch whose
// mask selects nothing never reaches the aggregate at all.
int g_retractableSumRawInputCalls = 0;

template <typename T>
class RetractableSumForTestT
    : public functions::aggregate::SimpleNumericAggregate<T, T, T>,
      public stateful::RetractableAggregate {
  using BaseAggregate = functions::aggregate::SimpleNumericAggregate<T, T, T>;

 public:
  RetractableSumForTestT() : BaseAggregate(CppToType<T>::create()) {}

  int32_t accumulatorFixedWidthSize() const override {
    return sizeof(T);
  }

  void extractValues(char** groups, int32_t numGroups, VectorPtr* result)
      override {
    BaseAggregate::doExtractValues(groups, numGroups, result, [&](char* group) {
      return *this->template value<T>(group);
    });
  }

  void addRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    update(groups, rows, args, 1);
  }

  void retractRawInput(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    update(groups, rows, args, -1);
  }

  void addSingleGroupRawInput(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    char* groups[1] = {group};
    std::vector<VectorPtr> shifted;
    // One group for every selected row: the row-wise path over a single
    // row's arguments.
    DecodedVector decoded(*args[0], rows);
    rows.applyToSelected([&](vector_size_t i) {
      if (!decoded.isNullAt(i)) {
        this->clearNull(group);
        *this->template value<T>(group) += decoded.valueAt<T>(i);
      }
    });
  }

  void addIntermediateResults(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    DecodedVector decoded(*args[0], rows);
    rows.applyToSelected([&](vector_size_t i) {
      if (!decoded.isNullAt(i)) {
        this->clearNull(groups[i]);
        *this->template value<T>(groups[i]) += decoded.valueAt<T>(i);
      }
    });
  }

  void addSingleGroupIntermediateResults(
      char* group,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      bool /*mayPushdown*/) override {
    DecodedVector decoded(*args[0], rows);
    rows.applyToSelected([&](vector_size_t i) {
      if (!decoded.isNullAt(i)) {
        this->clearNull(group);
        *this->template value<T>(group) += decoded.valueAt<T>(i);
      }
    });
  }

 protected:
  void initializeNewGroupsInternal(
      char** groups,
      folly::Range<const vector_size_t*> indices) override {
    for (auto i : indices) {
      *this->template value<T>(groups[i]) = static_cast<T>(0);
    }
  }

 private:
  // Adds 'delta' times the row's value (+1 accumulation, -1 retraction);
  // a null argument contributes nothing and leaves a never-fed accumulator
  // null.
  void update(
      char** groups,
      const SelectivityVector& rows,
      const std::vector<VectorPtr>& args,
      T delta) {
    ++g_retractableSumRawInputCalls;
    DecodedVector decoded(*args[0], rows);
    rows.applyToSelected([&](vector_size_t i) {
      if (!decoded.isNullAt(i)) {
        this->clearNull(groups[i]);
        *this->template value<T>(groups[i]) += delta * decoded.valueAt<T>(i);
      }
    });
  }
};

using RetractableSumForTest = RetractableSumForTestT<int64_t>;
using RetractableSumDoubleForTest = RetractableSumForTestT<double>;

void registerRetractableSumForTest() {
  std::vector<std::shared_ptr<exec::AggregateFunctionSignature>> signatures{
      exec::AggregateFunctionSignatureBuilder()
          .returnType("bigint")
          .intermediateType("bigint")
          .argumentType("bigint")
          .build(),
  };
  exec::registerAggregateFunction(
      "retractable_sum",
      std::move(signatures),
      [](core::AggregationNode::Step /*step*/,
         const std::vector<TypePtr>& argTypes,
         const TypePtr& /*resultType*/,
         const core::QueryConfig& /*config*/)
          -> std::unique_ptr<exec::Aggregate> {
        VELOX_CHECK_EQ(
            1, argTypes.size(), "retractable_sum takes one argument");
        return std::make_unique<RetractableSumForTest>();
      },
      false /*registerCompanionFunctions*/,
      false /*overwrite*/);
}

void registerRetractableSumDoubleForTest() {
  std::vector<std::shared_ptr<exec::AggregateFunctionSignature>> signatures{
      exec::AggregateFunctionSignatureBuilder()
          .returnType("double")
          .intermediateType("double")
          .argumentType("double")
          .build(),
  };
  exec::registerAggregateFunction(
      "retractable_sum_double",
      std::move(signatures),
      [](core::AggregationNode::Step /*step*/,
         const std::vector<TypePtr>& argTypes,
         const TypePtr& /*resultType*/,
         const core::QueryConfig& /*config*/)
          -> std::unique_ptr<exec::Aggregate> {
        VELOX_CHECK_EQ(
            1, argTypes.size(), "retractable_sum_double takes one argument");
        return std::make_unique<RetractableSumDoubleForTest>();
      },
      false /*registerCompanionFunctions*/,
      false /*overwrite*/);
}

void registerRetractableCountForTest(int64_t insertWeight = 1) {
  std::vector<std::shared_ptr<exec::AggregateFunctionSignature>> signatures{
      exec::AggregateFunctionSignatureBuilder()
          .returnType("bigint")
          .intermediateType("bigint")
          .build(),
      exec::AggregateFunctionSignatureBuilder()
          .typeVariable("T")
          .returnType("bigint")
          .intermediateType("bigint")
          .argumentType("T")
          .build(),
  };
  exec::registerAggregateFunction(
      "count",
      std::move(signatures),
      [insertWeight](
          core::AggregationNode::Step /*step*/,
          const std::vector<TypePtr>& argTypes,
          const TypePtr& /*resultType*/,
          const core::QueryConfig& /*config*/)
          -> std::unique_ptr<exec::Aggregate> {
        VELOX_CHECK_LE(argTypes.size(), 1, "count takes at most one argument");
        return std::make_unique<RetractableCountForTest>(insertWeight);
      },
      false /*registerCompanionFunctions*/,
      true /*overwrite*/);
}

class SpyOperator : public exec::Operator {
 public:
  SpyOperator(
      exec::DriverCtx* driverCtx,
      const RowTypePtr& inputType,
      std::string planNodeId)
      : Operator(driverCtx, inputType, 0, std::move(planNodeId), "Spy") {}

  bool needsInput() const override {
    return false;
  }

  void addInput(RowVectorPtr input) override {}

  RowVectorPtr getOutput() override {
    return nullptr;
  }

  exec::BlockingReason isBlocked(ContinueFuture*) override {
    return exec::BlockingReason::kNotBlocked;
  }

  bool isFinished() override {
    return true;
  }
};

// Downstream collector: keeps every record the aggregator pushes. The spy
// plan node id must be unique per driver: two collectors with the same id
// would register duplicate operator memory pools.
class CaptureTarget : public StatefulOperator {
 public:
  CaptureTarget(exec::DriverCtx* driverCtx, std::string spyNodeId)
      : StatefulOperator(
            std::make_unique<SpyOperator>(
                driverCtx,
                ROW({"k", "c"}, {BIGINT(), BIGINT()}),
                std::move(spyNodeId)),
            {}) {}

  void addInput(StreamElementPtr input) override {
    records_.push_back(std::move(input));
  }

  void advance() override {}

  const std::vector<StreamElementPtr>& records() const {
    return records_;
  }

  void clear() {
    records_.clear();
  }

 private:
  std::vector<StreamElementPtr> records_;
};

class ByteStateBackendForTest : public StateBackend {
 public:
  explicit ByteStateBackendForTest(
      std::shared_ptr<const KeyedStateBackendParameters> parameters)
      : StateBackend(std::move(parameters)) {}

  std::string getName() const override {
    return "ByteStateBackendForTest";
  }

  folly::dynamic serialize() const override {
    return nullptr;
  }

 protected:
  std::unique_ptr<KeyedStateBackend> doCreateKeyedStateBackend(
      const StateKeySpec& spec,
      memory::MemoryPool* pool) const override {
    return std::make_unique<ByteKeyedStateBackend>(
        spec.keyTypes(),
        parameters_->getMaxParallelism(),
        parameters_->getStartKeyGroup(),
        parameters_->getNumKeyGroups(),
        pool);
  }
};

class GroupAggregatorTest : public exec::test::OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    aggregate::prestosql::registerAllAggregateFunctions();
    // The retract-capable count fixture replaces the baseline count for this
    // binary: the operator's retraction path needs it, and count(x) keeps
    // the baseline's null-skipping semantics.
    registerRetractableCountForTest();
    registerRetractableSumForTest();
    registerRetractableSumDoubleForTest();

    core::PlanFragment planFragment;
    planFragment.planNode = std::make_shared<core::ValuesNode>(
        core::PlanNodeId{"values"},
        std::vector<RowVectorPtr>{
            makeRowVector({"k", "c"}, {bigints({1}), bigints({1})})});
    executor_ = std::make_shared<folly::CPUThreadPoolExecutor>(1);
    task_ = exec::Task::create(
        "GroupAggregatorTest_task",
        std::move(planFragment),
        0,
        core::QueryCtx::create(executor_.get()),
        exec::Task::ExecutionMode::kParallel);
    driver_ = exec::Driver::testingCreate();
    driverCtx_ = std::make_unique<exec::DriverCtx>(task_, 0, 0, 0, 0);
    driverCtx_->driver = driver_.get();

    taskBackend_ = std::make_unique<HashMapStateBackend>(
        std::make_shared<const KeyedStateBackendParameters>(
            StateBackendType::HEAP, "job", "group-agg"));
  }

  void TearDown() override {
    driverCtx_.reset();
    driver_.reset();
    task_.reset();
    executor_.reset();
    OperatorTestBase::TearDown();
  }

  // One sum(BIGINT) over channel 1, grouped by key channel 0.
  core::AggregationNode::Aggregate sumOfC() {
    core::AggregationNode::Aggregate aggregate;
    aggregate.call = std::make_shared<core::CallTypedExpr>(
        BIGINT(), std::vector<core::TypedExprPtr>{fieldC()}, "sum");
    aggregate.rawInputTypes = {BIGINT()};
    return aggregate;
  }

  // The test-local retractable sum(c): what a retracting plan without a
  // count(*) aggregates over.
  core::AggregationNode::Aggregate retractableSumOfC() {
    core::AggregationNode::Aggregate aggregate;
    aggregate.call = std::make_shared<core::CallTypedExpr>(
        BIGINT(), std::vector<core::TypedExprPtr>{fieldC()}, "retractable_sum");
    aggregate.rawInputTypes = {BIGINT()};
    return aggregate;
  }

  core::AggregationNode::Aggregate countOfC(
      const TypePtr& inputType = BIGINT()) {
    core::AggregationNode::Aggregate aggregate;
    aggregate.call = std::make_shared<core::CallTypedExpr>(
        BIGINT(), std::vector<core::TypedExprPtr>{fieldC(inputType)}, "count");
    aggregate.rawInputTypes = {inputType};
    return aggregate;
  }

  core::AggregationNode::Aggregate asDistinct(
      core::AggregationNode::Aggregate aggregate) {
    aggregate.distinct = true;
    return aggregate;
  }

  // count(*): the qualifying record-count column a retracting plan can
  // carry itself.
  core::AggregationNode::Aggregate countStar() {
    core::AggregationNode::Aggregate aggregate;
    aggregate.call = std::make_shared<core::CallTypedExpr>(
        BIGINT(), std::vector<core::TypedExprPtr>{}, "count");
    aggregate.rawInputTypes = {};
    return aggregate;
  }

  // The baseline avg(BIGINT): DOUBLE result through a row(double, bigint)
  // accumulator, the multi-column intermediate the operator must carry.
  core::AggregationNode::Aggregate avgOfC() {
    core::AggregationNode::Aggregate aggregate;
    aggregate.call = std::make_shared<core::CallTypedExpr>(
        DOUBLE(), std::vector<core::TypedExprPtr>{fieldC()}, "avg");
    aggregate.rawInputTypes = {BIGINT()};
    return aggregate;
  }

  // sum(c) with a FILTER(mask) over the boolean input column 'f'.
  core::AggregationNode::Aggregate sumOfCMasked() {
    auto aggregate = sumOfC();
    aggregate.mask =
        std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(), "f");
    return aggregate;
  }

  // The same mask over the test-local retractable sum, whose call counter
  // proves whether the aggregate was driven at all.
  core::AggregationNode::Aggregate retractableSumOfCMasked() {
    auto aggregate = retractableSumOfC();
    aggregate.mask =
        std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(), "f");
    return aggregate;
  }

  // The test-local retractable sum(c) over DOUBLE: floating-point addition is
  // not associative, which is what makes the per-key event order observable.
  core::AggregationNode::Aggregate retractableSumDoubleOfC() {
    core::AggregationNode::Aggregate aggregate;
    aggregate.call = std::make_shared<core::CallTypedExpr>(
        DOUBLE(),
        std::vector<core::TypedExprPtr>{fieldDoubleC()},
        "retractable_sum_double");
    aggregate.rawInputTypes = {DOUBLE()};
    return aggregate;
  }

  // ROW<k BIGINT, c DOUBLE> variants of the record helpers.
  StreamElementPtr appendOnlyDoubleRecord(
      const std::vector<int64_t>& k,
      const std::vector<double>& c) {
    return std::make_shared<StreamRecord>(
        "group-agg", makeRowVector({"k", "c"}, {bigints(k), doubles(c)}));
  }

  StreamElementPtr doubleRecordWithKinds(
      const std::vector<int64_t>& k,
      const std::vector<double>& c,
      const std::vector<RowKind>& kinds) {
    std::vector<int8_t> rawKinds;
    rawKinds.reserve(kinds.size());
    for (auto kind : kinds) {
      rawKinds.push_back(static_cast<int8_t>(kind));
    }
    return std::make_shared<StreamRecord>(
        "group-agg",
        makeRowVector({"k", "c"}, {bigints(k), doubles(c)}),
        makeFlatVector<int8_t>(rawKinds));
  }

  core::TypedExprPtr fieldDoubleC() {
    return std::make_shared<core::FieldAccessTypedExpr>(DOUBLE(), "c");
  }

  // sum(<constant 10>): the argument resolves to kConstantChannel with a
  // shared constant vector instead of an input column.
  core::AggregationNode::Aggregate sumOfConstant() {
    core::AggregationNode::Aggregate aggregate;
    aggregate.call = std::make_shared<core::CallTypedExpr>(
        BIGINT(),
        std::vector<core::TypedExprPtr>{
            std::make_shared<core::ConstantTypedExpr>(
                BIGINT(), variant(int64_t(10)))},
        "sum");
    aggregate.rawInputTypes = {BIGINT()};
    return aggregate;
  }

  // The default input schema is ROW<k BIGINT, c BIGINT> with key channel 0;
  // tests with masks or composite keys pass their own schema and key channels.
  // The node id (and the handler's) is drawn from the per-test counter, so the
  // two aggregators of a snapshot round-trip never collide on pool names.
  std::shared_ptr<const GroupAggregationNode> makeNode(
      const std::vector<core::AggregationNode::Aggregate>& aggregates,
      const RowTypePtr& outputType,
      bool generateUpdateBefore,
      bool needRetraction = false,
      const RowTypePtr& inputType = ROW({"k", "c"}, {BIGINT(), BIGINT()}),
      const std::vector<column_index_t>& keyChannels = {0},
      const std::vector<TypePtr>& keyTypes = {BIGINT()}) {
    const auto id = nextNodeId();
    auto handler = std::make_shared<const GroupAggsHandlerNode>(
        core::PlanNodeId{id + "-handler"},
        inputType,
        outputType,
        aggregates,
        generateUpdateBefore,
        needRetraction);
    auto stateKeySpec =
        std::make_shared<const StateKeySpec>(keyChannels, keyTypes);
    return std::make_shared<const GroupAggregationNode>(
        core::PlanNodeId{id}, handler, stateKeySpec, outputType);
  }

  std::shared_ptr<const GroupAggregationNode> makeDistinctCountNode(
      const TypePtr& inputType) {
    return makeNode(
        {asDistinct(countOfC(inputType))},
        ROW({"k", "cnt"}, {BIGINT(), BIGINT()}),
        /*generateUpdateBefore=*/true,
        /*needRetraction=*/true,
        ROW({"k", "c"}, {BIGINT(), inputType}));
  }

  // Drives one batch the way StatefulOperator::pushOutput drives a target:
  // addInput stashes it, advance processes and emits it.
  void processBatch(GroupAggregator& aggregator, StreamElementPtr record) {
    aggregator.addInput(std::move(record));
    aggregator.advance();
  }

  std::unique_ptr<GroupAggregator> makeAggregator(
      const std::shared_ptr<const GroupAggregationNode>& node,
      std::unique_ptr<StatefulOperator> capture) {
    std::vector<StatefulOperatorPtr> targets;
    targets.push_back(std::move(capture));
    auto op = std::make_unique<EmptyOperator>(0, driverCtx_.get(), node);
    auto aggregator = std::make_unique<GroupAggregator>(
        std::move(op), std::move(targets), node);
    // The production lifecycle order: the task initializes the operator
    // chain before handing the state backend over.
    aggregator->initialize();
    aggregator->initializeStateBackend(taskBackend_.get());
    return aggregator;
  }

  // An append-only record (no rowKind column).
  StreamElementPtr appendOnlyRecord(
      const std::vector<int64_t>& k,
      const VectorPtr& c) {
    return std::make_shared<StreamRecord>(
        "group-agg", makeRowVector({"k", "c"}, {bigints(k), c}));
  }

  StreamElementPtr appendOnlyRecord(
      const std::vector<int64_t>& k,
      const std::vector<int64_t>& c) {
    return appendOnlyRecord(k, bigints(c));
  }

  StreamElementPtr appendOnlyRecord(
      const std::vector<int64_t>& k,
      std::initializer_list<int64_t> c) {
    return appendOnlyRecord(k, std::vector<int64_t>(c));
  }

  // An INSERT-only record carrying an explicit rowKind column.
  StreamElementPtr insertRecord(
      const std::vector<int64_t>& k,
      const std::vector<int64_t>& c) {
    return std::make_shared<StreamRecord>(
        "group-agg",
        makeRowVector({"k", "c"}, {bigints(k), bigints(c)}),
        makeFlatVector<int8_t>(std::vector<int8_t>(k.size(), 0)));
  }

  StreamElementPtr recordWithKinds(
      const std::vector<int64_t>& k,
      const VectorPtr& c,
      const std::vector<RowKind>& kinds) {
    std::vector<int8_t> rawKinds;
    rawKinds.reserve(kinds.size());
    for (auto kind : kinds) {
      rawKinds.push_back(static_cast<int8_t>(kind));
    }
    return std::make_shared<StreamRecord>(
        "group-agg",
        makeRowVector({"k", "c"}, {bigints(k), c}),
        makeFlatVector<int8_t>(rawKinds));
  }

  StreamElementPtr recordWithKinds(
      const std::vector<int64_t>& k,
      const std::vector<int64_t>& c,
      const std::vector<RowKind>& kinds) {
    return recordWithKinds(k, bigints(c), kinds);
  }

  StreamElementPtr recordWithKinds(
      const std::vector<int64_t>& k,
      std::initializer_list<int64_t> c,
      const std::vector<RowKind>& kinds) {
    return recordWithKinds(k, std::vector<int64_t>(c), kinds);
  }

  // ROW<k BIGINT, c BIGINT, f BOOLEAN> input for masked aggregation.
  StreamElementPtr maskedRecord(
      const std::vector<int64_t>& k,
      const std::vector<int64_t>& c,
      const std::vector<std::optional<bool>>& f) {
    return std::make_shared<StreamRecord>(
        "group-agg",
        makeRowVector(
            {"k", "c", "f"},
            {bigints(k), bigints(c), makeNullableFlatVector<bool>(f)}));
  }

  // ROW<k1 BIGINT, k2 VARCHAR, c BIGINT> input for composite-key grouping.
  StreamElementPtr compositeKeyRecord(
      const std::vector<int64_t>& k1,
      const std::vector<std::string>& k2,
      const std::vector<int64_t>& c) {
    return std::make_shared<StreamRecord>(
        "group-agg",
        makeRowVector(
            {"k1", "k2", "c"},
            {bigints(k1), makeFlatVector<std::string>(k2), bigints(c)}));
  }

  StreamRecordPtr recordAt(const CaptureTarget& capture, size_t index) {
    VELOX_CHECK_LT(index, capture.records().size());
    auto record =
        std::static_pointer_cast<StreamRecord>(capture.records()[index]);
    EXPECT_TRUE(record->isRecord());
    return record;
  }

  auto makeCheckpointTask(
      const std::shared_ptr<const GroupAggregationNode>& aggregationNode,
      const std::string& taskId,
      const std::vector<RowVectorPtr>& input) {
    core::PlanFragment planFragment;
    planFragment.planNode = std::make_shared<StatefulPlanNode>(
        std::make_shared<core::ValuesNode>(
            core::PlanNodeId{taskId + "-values"}, input),
        std::vector<core::PlanNodePtr>{std::make_shared<StatefulPlanNode>(
            aggregationNode, std::vector<core::PlanNodePtr>{})});
    auto task = StatefulTask::create(
        taskId,
        std::move(planFragment),
        core::QueryCtx::create(executor_.get()));
    task->init();
    return task;
  }

  void assertRowKinds(
      const StreamRecordPtr& record,
      const std::vector<RowKind>& kinds) {
    ASSERT_NE(record->rowKind(), nullptr);
    ASSERT_EQ(record->record()->size(), kinds.size());
    for (size_t i = 0; i < kinds.size(); ++i) {
      EXPECT_EQ(record->rowKind()->valueAt(i), static_cast<int8_t>(kinds[i]))
          << "at row " << i;
    }
  }

  void assertChangelog(
      const CaptureTarget& capture,
      const std::vector<RowKind>& kinds,
      const RowVectorPtr& expected) {
    ASSERT_EQ(capture.records().size(), 1);
    auto actual = recordAt(capture, 0);
    assertRowKinds(actual, kinds);
    facebook::velox::test::assertEqualVectors(expected, actual->record());
  }

  core::TypedExprPtr fieldC(const TypePtr& inputType = BIGINT()) {
    return std::make_shared<core::FieldAccessTypedExpr>(inputType, "c");
  }

  // Operator pool names are keyed by plan node id, so every operator a test
  // puts on one driver needs a distinct node id.
  std::string nextNodeId() {
    return "node_" + std::to_string(nextNodeId_++);
  }

  int32_t nextNodeId_{0};

  // A single-element braced argument to makeFlatVector resolves to the
  // (vector_size_t size) overload and builds a garbage vector; routing
  // through these helpers always picks the value-list overload.
  VectorPtr bigints(const std::vector<int64_t>& values) {
    return makeFlatVector<int64_t>(values);
  }

  VectorPtr nullableBigints(const std::vector<std::optional<int64_t>>& values) {
    return makeNullableFlatVector<int64_t>(values);
  }

  VectorPtr doubles(const std::vector<double>& values) {
    return makeFlatVector<double>(values);
  }

  float realFromBits(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  double doubleFromBits(uint64_t bits) {
    double value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  std::shared_ptr<folly::CPUThreadPoolExecutor> executor_;
  std::shared_ptr<exec::Task> task_;
  std::shared_ptr<exec::Driver> driver_;
  std::unique_ptr<exec::DriverCtx> driverCtx_;
  std::unique_ptr<StateBackend> taskBackend_;
};

TEST_F(GroupAggregatorTest, testStateKeySpecSerialization) {
  const auto node = makeNode(
      {sumOfC()},
      ROW({"k", "s"}, {BIGINT(), BIGINT()}),
      /*generateUpdateBefore=*/true);
  const auto plan = node->serialize();
  ASSERT_EQ(plan.at("stateKeySpec"), node->stateKeySpec()->serialize());
  EXPECT_EQ(plan.count("keySelectorSpec"), 0);
  EXPECT_EQ(plan.count("keyedStateSpec"), 0);
}

// The full changelog protocol over three batches: +I for first appearances,
// -U followed by +U for changed keys, nothing for keys whose final values
// did not change (sum + 0).
TEST_F(GroupAggregatorTest, distinctMixedGroups) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* target = capture.get();
  auto distinct = sumOfC();
  distinct.distinct = true;
  auto aggregator = makeAggregator(
      makeNode(
          {distinct, sumOfC()},
          ROW({"k", "d", "s"}, {BIGINT(), BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true),
      std::move(capture));
  processBatch(*aggregator, appendOnlyRecord({1, 1, 2}, {10, 10, 10}));
  ASSERT_EQ(target->records().size(), 1);
  auto result = recordAt(*target, 0)->record();
  facebook::velox::test::assertEqualVectors(
      bigints({10, 10}), result->childAt(1));
  facebook::velox::test::assertEqualVectors(
      bigints({20, 10}), result->childAt(2));
}

TEST_F(GroupAggregatorTest, testSumChangelogWithUpdateBefore) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {sumOfC()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true),
      std::move(capture));

  // Batch 1: two new keys emit +I with their initial sums.
  processBatch(*aggregator, appendOnlyRecord({1, 2}, {10, 5}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT, RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 2}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({10, 5}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 2: an existing key's sum changes: one record pairing the -U row
  // with the previous value and the +U row with the new one, adjacent.
  processBatch(*aggregator, appendOnlyRecord({1}, {7}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 1}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({10, 17}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 3: adding 0 leaves the sum unchanged: no output at all.
  processBatch(*aggregator, appendOnlyRecord({2}, {0}));
  EXPECT_TRUE(capturePtr->records().empty());

  // Batch 4: a new key alongside an unchanged key: only the new key emits.
  processBatch(*aggregator, appendOnlyRecord({3, 1}, {100, 0}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({3}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({100}), record->record()->childAt(1));
}

// Without generateUpdateBefore a changed key emits only the +U record.
TEST_F(GroupAggregatorTest, testNoUpdateBeforeEmitsUpdateAfterOnly) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {sumOfC()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/false),
      std::move(capture));

  processBatch(*aggregator, appendOnlyRecord({1}, {10}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  capturePtr->clear();

  processBatch(*aggregator, appendOnlyRecord({1}, {7}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({17}), record->record()->childAt(1));
}

// Explicitly row-kind-carrying INSERT input behaves like append-only input.
TEST_F(GroupAggregatorTest, testInsertRowKindInput) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {sumOfC()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true),
      std::move(capture));

  processBatch(*aggregator, insertRecord({1, 1}, {10, 20}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({30}), record->record()->childAt(1));
}

// Three aggregates in one operator, including avg's multi-column accumulator
// and final conversion; avg(BIGINT) yields DOUBLE (40/3 -> 13.333...), and
// null input rows leave every final value unchanged.
TEST_F(GroupAggregatorTest, testMultipleAggregatesAndNulls) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {sumOfC(), countOfC(), avgOfC()},
          ROW({"k", "s", "cnt", "a"}, {BIGINT(), BIGINT(), BIGINT(), DOUBLE()}),
          /*generateUpdateBefore=*/true),
      std::move(capture));

  // Batch 1: +I (1, 30, 2, 15.0) and (2, 5, 1, 5.0).
  processBatch(*aggregator, appendOnlyRecord({1, 1, 2}, {10, 20, 5}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT, RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 2}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({30, 5}), record->record()->childAt(1));
  facebook::velox::test::assertEqualVectors(
      bigints({2, 1}), record->record()->childAt(2));
  facebook::velox::test::assertEqualVectors(
      makeFlatVector<double>(std::vector<double>{15.0, 5.0}),
      record->record()->childAt(3));
  capturePtr->clear();

  // Batch 2: a null row changes nothing: no output.
  processBatch(
      *aggregator,
      std::make_shared<StreamRecord>(
          "group-agg",
          makeRowVector(
              {"k", "c"},
              {bigints({2}),
               makeNullableFlatVector<int64_t>({std::nullopt})})));
  EXPECT_TRUE(capturePtr->records().empty());

  // Batch 3: key 1 advances: one record pairing the -U row (1, 30, 2, 15.0)
  // with the +U row (1, 40, 3, 40/3) adjacent.
  processBatch(*aggregator, appendOnlyRecord({1}, {10}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 1}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({30, 40}), record->record()->childAt(1));
  facebook::velox::test::assertEqualVectors(
      bigints({2, 3}), record->record()->childAt(2));
  facebook::velox::test::assertEqualVectors(
      makeFlatVector<double>(std::vector<double>{15.0, 40.0 / 3}),
      record->record()->childAt(3));
}

// sum(c) FILTER (WHERE f): masked-out rows (false or null f) never
// accumulate, but a key whose every row is masked still materializes its
// state and emits +I with a null sum on first sight - matching Flink, whose
// GroupAggFunction emits on the first record of a key regardless of the
// filter.
TEST_F(GroupAggregatorTest, testMaskFiltersAccumulation) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {sumOfCMasked()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/false,
          ROW({"k", "c", "f"}, {BIGINT(), BIGINT(), BOOLEAN()})),
      std::move(capture));

  // Batch 1: key 1 passes the filter, key 2 is masked out entirely: +I (1, 10)
  // and +I (2, null).
  processBatch(*aggregator, maskedRecord({1, 2}, {10, 5}, {true, false}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT, RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 2}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<int64_t>({10, std::nullopt}),
      record->record()->childAt(1));
  capturePtr->clear();

  // Batch 2: key 2 finally passes the filter: null -> 5 emits -U null next to
  // +U 5.
  processBatch(*aggregator, maskedRecord({2}, {5}, {true}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({2, 2}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<int64_t>({std::nullopt, 5}),
      record->record()->childAt(1));
  capturePtr->clear();

  // Batch 3: every row masked (false or null f): key 1 is unchanged, no
  // output.
  processBatch(
      *aggregator, maskedRecord({1, 1}, {7, 9}, {false, std::nullopt}));
  EXPECT_TRUE(capturePtr->records().empty());
}

// The key pair 391/32728 collides in the key table's hash; both keys in one
// batch must stay isolated, whatever their order in the batch.
TEST_F(GroupAggregatorTest, testCollidingKeysStayIsolated) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {sumOfC()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/false),
      std::move(capture));

  // Batch 1: two colliding keys, +I in first-occurrence order.
  processBatch(*aggregator, appendOnlyRecord({391, 32728}, {3, 4}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT, RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({391, 32728}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({3, 4}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 2: same keys in reversed order with asymmetric deltas; any cross
  // contamination between the colliding rows would swap or merge the sums.
  processBatch(*aggregator, appendOnlyRecord({32728, 391}, {10, 200}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_AFTER, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({32728, 391}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({14, 203}), record->record()->childAt(1));
}

// A null grouping key forms its own group and shares batches with non-null
// keys: both accumulate independently, and the null key round-trips through
// the key table into the emitted key column.
TEST_F(GroupAggregatorTest, testNullKeyAggregatesIndependently) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {sumOfC()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true),
      std::move(capture));

  // Batch 1: the null key and key 1 both emit +I in first-occurrence order.
  processBatch(
      *aggregator,
      std::make_shared<StreamRecord>(
          "group-agg",
          makeRowVector(
              {"k", "c"},
              {makeNullableFlatVector<int64_t>({std::nullopt, 1}),
               bigints({10, 5})})));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT, RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<int64_t>({std::nullopt, 1}),
      record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({10, 5}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 2: both keys change; the null key keeps its own sum (10 -> 110)
  // and its -U/+U pair carries the null key through the key column.
  processBatch(
      *aggregator,
      std::make_shared<StreamRecord>(
          "group-agg",
          makeRowVector(
              {"k", "c"},
              {makeNullableFlatVector<int64_t>({1, std::nullopt}),
               bigints({2, 100})})));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(
      record,
      {RowKind::UPDATE_BEFORE,
       RowKind::UPDATE_AFTER,
       RowKind::UPDATE_BEFORE,
       RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<int64_t>({1, 1, std::nullopt, std::nullopt}),
      record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({5, 7, 10, 110}), record->record()->childAt(1));
}

// A composite (BIGINT, VARCHAR) key: groups are keyed by both columns - (1,a)
// and (2,a) stay distinct despite sharing k2 - and every emitted row carries
// both key columns, VARCHAR keys included.
TEST_F(GroupAggregatorTest, testCompositeKeyAggregates) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {sumOfC()},
          ROW({"k1", "k2", "s"}, {BIGINT(), VARCHAR(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/false,
          ROW({"k1", "k2", "c"}, {BIGINT(), VARCHAR(), BIGINT()}),
          {0, 1},
          {BIGINT(), VARCHAR()}),
      std::move(capture));

  // Batch 1: three distinct keys sharing k2 values, +I in first-occurrence
  // order.
  processBatch(
      *aggregator, compositeKeyRecord({1, 1, 2}, {"a", "b", "a"}, {10, 5, 7}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT, RowKind::INSERT, RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 1, 2}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      makeFlatVector<std::string>({"a", "b", "a"}),
      record->record()->childAt(1));
  facebook::velox::test::assertEqualVectors(
      bigints({10, 5, 7}), record->record()->childAt(2));
  capturePtr->clear();

  // Batch 2: (2,a) grows 7 -> 8 and emits -U/+U with both key columns; (1,a)
  // is unchanged (c=0) and stays silent.
  processBatch(*aggregator, compositeKeyRecord({2, 1}, {"a", "a"}, {1, 0}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({2, 2}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      makeFlatVector<std::string>({"a", "a"}), record->record()->childAt(1));
  facebook::velox::test::assertEqualVectors(
      bigints({7, 8}), record->record()->childAt(2));
}

// sum(<constant 10>) never reads an input column: every accumulated row adds
// 10, so the sums track per-key row counts (3 rows -> 30, 1 row -> 10).
TEST_F(GroupAggregatorTest, testConstantArgumentAggregate) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {sumOfConstant()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true),
      std::move(capture));

  // Batch 1: key 1 sees three rows, key 2 one: +I (1, 30), +I (2, 10). The c
  // values are irrelevant to the aggregate.
  processBatch(*aggregator, appendOnlyRecord({1, 1, 1, 2}, {1, 2, 3, 4}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT, RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 2}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({30, 10}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 2: key 1 adds one more row: 30 -> 40 emits -U/+U.
  processBatch(*aggregator, appendOnlyRecord({1}, {9}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 1}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({30, 40}), record->record()->childAt(1));
}

// A handler output column whose type disagrees with what the aggregate's
// signature produces fails at initialization with the function and both
// types named, instead of crashing later at value extraction. The baseline
// avg(BIGINT) produces DOUBLE; declaring a BIGINT column mismatches.
TEST_F(GroupAggregatorTest, testMismatchedResultTypeFailsLoud) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  VELOX_ASSERT_THROW(
      makeAggregator(
          makeNode(
              {avgOfC()},
              ROW({"k", "a"}, {BIGINT(), BIGINT()}),
              /*generateUpdateBefore=*/true),
          std::move(capture)),
      "avg(BIGINT) produces DOUBLE, but the declared output column carries "
      "BIGINT");
}

// A mask column whose input type is not BOOLEAN fails at initialization,
// naming the column.
TEST_F(GroupAggregatorTest, testNonBooleanMaskFailsLoud) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  VELOX_ASSERT_THROW(
      makeAggregator(
          makeNode(
              {sumOfCMasked()},
              ROW({"k", "s"}, {BIGINT(), BIGINT()}),
              /*generateUpdateBefore=*/true,
              /*needRetraction=*/false,
              ROW({"k", "c", "f"}, {BIGINT(), BIGINT(), BIGINT()})),
          std::move(capture)),
      "Aggregation mask column 'f' must be BOOLEAN");
}

// A retracting row on a plan that does not ask for retraction is a planner
// contract violation and fails loud; an accumulate row (+U) accumulates
// like +I, as Flink's isAccumulateMsg split does.
TEST_F(GroupAggregatorTest, testRetractRowOnInsertOnlyPlanFailsLoud) {
  auto aggregator = makeAggregator(
      makeNode(
          {sumOfC()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true),
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId()));

  VELOX_ASSERT_THROW(
      processBatch(
          *aggregator, recordWithKinds({1}, {10}, {RowKind::UPDATE_BEFORE})),
      "non-INSERT row");
  VELOX_ASSERT_THROW(
      processBatch(*aggregator, recordWithKinds({1}, {10}, {RowKind::DELETE})),
      "non-INSERT row");
}

// A retraction plan probes every aggregate for RetractableAggregate at
// initialization: sum does not implement it, so the plan fails loud before
// the first input.
TEST_F(GroupAggregatorTest, testNeedRetractionPlanFailsLoud) {
  auto node = makeNode(
      {sumOfC()},
      ROW({"k", "s"}, {BIGINT(), BIGINT()}),
      /*generateUpdateBefore=*/true,
      /*needRetraction=*/true);
  auto op = std::make_unique<EmptyOperator>(0, driverCtx_.get(), node);
  auto aggregator = std::make_unique<GroupAggregator>(
      std::move(op), std::vector<StatefulOperatorPtr>{}, node);
  VELOX_ASSERT_THROW(aggregator->initialize(), "does not support retraction");
}

// One batch mixing row kinds for the same key, retract rows ahead of the
// accumulate row: the split applies both halves and the net effect lands
// (count 2 - 2 + 1 = 1); a batch whose halves cancel emits nothing. The plan
// carries no count(*), so the operator-owned count column carries the
// record count.
TEST_F(GroupAggregatorTest, testMixedRowKindBatchRetractsAndAccumulates) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {countOfC()},
          ROW({"k", "cnt"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  // Batch 1: two rows accumulate: +I (1, 2).
  processBatch(*aggregator, appendOnlyRecord({1, 1}, {10, 20}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({2}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 2: two -U rows ahead of one +U row in one batch: order inside the
  // batch does not matter, the update pair carries 2 -> 1.
  processBatch(
      *aggregator,
      recordWithKinds(
          {1, 1, 1},
          {20, 10, 5},
          {RowKind::UPDATE_BEFORE,
           RowKind::UPDATE_BEFORE,
           RowKind::UPDATE_AFTER}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 1}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({2, 1}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 3: one accumulate and one retract cancel: count returns to its
  // batch-before value, no output.
  processBatch(
      *aggregator,
      recordWithKinds({1, 1}, {5, 5}, {RowKind::INSERT, RowKind::DELETE}));
  EXPECT_TRUE(capturePtr->records().empty());
}

// A full retraction takes the record count to zero: -D carrying the
// batch-before values, then the key's state is cleared - the reborn key
// starts from zero (1, not 3) and emits +I again.
TEST_F(GroupAggregatorTest, testRetractToZeroEmitsDeleteAndClearsState) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {countOfC()},
          ROW({"k", "cnt"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  // Batch 1: +I (1, 2).
  processBatch(*aggregator, appendOnlyRecord({1, 1}, {10, 20}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  capturePtr->clear();

  // Batch 2: both rows retract: the record count hits zero -> -D (1, 2).
  processBatch(
      *aggregator,
      recordWithKinds({1, 1}, {10, 20}, {RowKind::DELETE, RowKind::DELETE}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::DELETE});
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({2}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 3: reborn on cleared state: +I (1, 1) - 1, not 2 + 1.
  processBatch(*aggregator, appendOnlyRecord({1}, {7}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(1));
}

// A key whose first-ever batch only retracts is dropped, as Flink drops a
// first message that retracts: no emission, and the next batch starts from
// clean state (+I 1, not an update from a negative residue).
TEST_F(GroupAggregatorTest, testNewKeyPureRetractDroppedSilently) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {countOfC()},
          ROW({"k", "cnt"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  // Batch 1: first sight of the key, retract rows only: dropped.
  processBatch(
      *aggregator,
      recordWithKinds({1, 1}, {10, 20}, {RowKind::DELETE, RowKind::DELETE}));
  EXPECT_TRUE(capturePtr->records().empty());

  // Batch 2: clean state: +I (1, 1).
  processBatch(*aggregator, appendOnlyRecord({1}, {7}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(1));
}

// A first batch whose accumulate and retract halves cancel (record count
// back to zero, count(c) back to nothing) emits nothing and keeps no state.
TEST_F(GroupAggregatorTest, testNewKeyBatchNetZeroEmitsNothing) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {countOfC()},
          ROW({"k", "cnt"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  processBatch(
      *aggregator,
      recordWithKinds({1, 1}, {10, 10}, {RowKind::INSERT, RowKind::DELETE}));
  EXPECT_TRUE(capturePtr->records().empty());

  processBatch(*aggregator, appendOnlyRecord({1}, {7}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(1));
}

// Over-retracting a live key stops at zero: the first two of three
// retractions exhaust a two-row key, the third is dropped, and the key dies
// with -D carrying its previous values. Flink's GroupAggFunction clears the
// accumulator the moment the record count reaches zero and ignores what
// retracts after that. The next accumulated row starts a fresh key.
TEST_F(GroupAggregatorTest, testOverRetractedKeyDiesAtZero) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {countOfC()},
          ROW({"k", "cnt"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  // Batch 1: +I (1, 2).
  processBatch(*aggregator, appendOnlyRecord({1, 1}, {10, 20}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  capturePtr->clear();

  // Batch 2: three retractions over a two-row key: -D (1, 2), nothing
  // negative.
  processBatch(
      *aggregator,
      recordWithKinds(
          {1, 1, 1},
          {10, 20, 5},
          {RowKind::DELETE, RowKind::DELETE, RowKind::DELETE}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::DELETE});
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({2}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 3: a fresh key again: +I (1, 1).
  processBatch(*aggregator, appendOnlyRecord({1}, {5}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(1));
}

TEST_F(GroupAggregatorTest, testRetractFromCountAboveInt32Max) {
  constexpr int64_t kCount = int64_t{1} << 31;
  registerRetractableCountForTest(kCount);
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {countStar()},
          ROW({"k", "cnt"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  processBatch(*aggregator, appendOnlyRecord({1}, {10}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  const auto initial = recordAt(*capturePtr, 0);
  assertRowKinds(initial, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({kCount}), initial->record()->childAt(1));
  capturePtr->clear();

  // Neither retraction exhausts the group. The second batch also checks
  // that the live count survived the first one.
  for (int64_t before : {kCount, kCount - 1}) {
    processBatch(*aggregator, recordWithKinds({1}, {10}, {RowKind::DELETE}));
    ASSERT_EQ(capturePtr->records().size(), 1);
    const auto update = recordAt(*capturePtr, 0);
    assertRowKinds(update, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
    facebook::velox::test::assertEqualVectors(
        bigints({before, before - 1}), update->record()->childAt(1));
    capturePtr->clear();
  }
}

// The plan's own qualifying count(*) column carries the record count (no
// operator-owned column declared): full retraction reads zero there and
// drives -D with every previous value, rebirth emits +I.
TEST_F(GroupAggregatorTest, testReusedCountStarDrivesDelete) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {countStar(), countOfC()},
          ROW({"k", "cnt", "c"}, {BIGINT(), BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  // Batch 1: +I (1, 2, 2).
  processBatch(*aggregator, appendOnlyRecord({1, 1}, {10, 20}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({2}), record->record()->childAt(1));
  facebook::velox::test::assertEqualVectors(
      bigints({2}), record->record()->childAt(2));
  capturePtr->clear();

  // Batch 2: count(*) 2 -> 0: -D (1, 2, 2).
  processBatch(
      *aggregator,
      recordWithKinds({1, 1}, {10, 20}, {RowKind::DELETE, RowKind::DELETE}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::DELETE});
  facebook::velox::test::assertEqualVectors(
      bigints({2}), record->record()->childAt(1));
  facebook::velox::test::assertEqualVectors(
      bigints({2}), record->record()->childAt(2));
  capturePtr->clear();

  // Batch 3: reborn: +I (1, 1, 1).
  processBatch(*aggregator, appendOnlyRecord({1}, {7}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(1));
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(2));
}

// The operator-owned record count counts rows, where the null-filtering
// count(c) skips them. A null-argument-only first batch still births the
// key (+I with cnt 0); retracting that null row later drives -D while
// count(c) itself has nothing to subtract.
TEST_F(GroupAggregatorTest, testOperatorColumnCountsRowsWhileCountSkipsNulls) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {countOfC()},
          ROW({"k", "cnt"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  // Batch 1: one row with a null argument: count(c) skips it (0), the
  // operator-owned count counts it (1): +I (1, 0).
  processBatch(
      *aggregator,
      std::make_shared<StreamRecord>(
          "group-agg",
          makeRowVector(
              {"k", "c"},
              {bigints({1}),
               makeNullableFlatVector<int64_t>({std::nullopt})})));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({0}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 2: a non-null row: count 0 -> 1: -U (1, 0), +U (1, 1).
  processBatch(*aggregator, appendOnlyRecord({1}, {10}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({0, 1}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 3: retract the non-null row: count 1 -> 0, record count 2 -> 1:
  // the key stays live, update to 0.
  processBatch(*aggregator, recordWithKinds({1}, {10}, {RowKind::DELETE}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 0}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 4: retract the null-argument row: count(c) subtracts nothing, the
  // record count reaches zero and kills the key: -D (1, 0).
  processBatch(
      *aggregator,
      std::make_shared<StreamRecord>(
          "group-agg",
          makeRowVector(
              {"k", "c"},
              {bigints({1}), makeNullableFlatVector<int64_t>({std::nullopt})}),
          makeFlatVector<int8_t>(
              std::vector<int8_t>{static_cast<int8_t>(RowKind::DELETE)})));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::DELETE});
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({0}), record->record()->childAt(1));
}

// A retracting plan without a count(*): the record count rides the
// operator-owned BIGINT column the state keeps next to the accumulators -
// no hidden aggregate - stepped +1 per accumulated row and -1 per retracted
// row; the count reaching zero drives -D with the previous sum, the reborn
// key starts from zero, and an over-retracted live key stays live.
TEST_F(GroupAggregatorTest, testOperatorColumnCountsWithoutCountStar) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {retractableSumOfC()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  // Batch 1: two rows accumulate: +I (1, 30).
  processBatch(*aggregator, appendOnlyRecord({1, 1}, {10, 20}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({30}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 2: both rows retract: record count 2 -> 0: -D carrying the
  // previous sum (30).
  processBatch(
      *aggregator,
      recordWithKinds({1, 1}, {10, 20}, {RowKind::DELETE, RowKind::DELETE}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::DELETE});
  facebook::velox::test::assertEqualVectors(
      bigints({30}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 3: reborn on cleared state: +I (1, 7) - not 30 + 7.
  processBatch(*aggregator, appendOnlyRecord({1}, {7}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({7}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 4: two retractions over a one-row key stop at zero: the key dies
  // with -D carrying the previous sum (7), and the second retraction is
  // dropped.
  processBatch(
      *aggregator,
      recordWithKinds({1, 1}, {10, 20}, {RowKind::DELETE, RowKind::DELETE}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::DELETE});
  facebook::velox::test::assertEqualVectors(
      bigints({7}), record->record()->childAt(1));
  capturePtr->clear();

  // Batch 5: a fresh key again: +I (1, 5).
  processBatch(*aggregator, appendOnlyRecord({1}, {5}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({5}), record->record()->childAt(1));
}

// The operator-owned count rides the checkpoint with the row: a restored
// retracting aggregation keeps its record counts, so retracting one of a
// key's two rows on the restored state is a live update (2 -> 1), not the
// silent drop of a fresh key, and the last retraction still drives -D.
TEST_F(GroupAggregatorTest, testOperatorColumnCountSurvivesSnapshotRestore) {
  auto aggregatorA = makeAggregator(
      makeNode(
          {retractableSumOfC()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId()));
  processBatch(*aggregatorA, appendOnlyRecord({1, 1}, {10, 20}));
  const auto bytes = aggregatorA->ownedKeyedStateBackend()->snapshotBytes();

  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregatorB = makeAggregator(
      makeNode(
          {retractableSumOfC()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));
  aggregatorB->ownedKeyedStateBackend()->restoreBytes(bytes);

  // Restored count 2: one retraction is a live update 30 -> 20.
  processBatch(*aggregatorB, recordWithKinds({1}, {10}, {RowKind::DELETE}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({30, 20}), record->record()->childAt(1));
  capturePtr->clear();

  // The last row: count 1 -> 0: -D (1, 20).
  processBatch(*aggregatorB, recordWithKinds({1}, {20}, {RowKind::DELETE}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::DELETE});
  facebook::velox::test::assertEqualVectors(
      bigints({20}), record->record()->childAt(1));
}

// The keyed state is released without close() too - a failed task is
// destroyed without it - and nothing the state allocated out of the
// operator's pool outlives the operator, closed or not.
TEST_F(GroupAggregatorTest, testStateReleasedWithoutClose) {
  auto captureA =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureAPtr = captureA.get();
  auto aggregatorA = makeAggregator(
      makeNode(
          {sumOfC()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true),
      std::move(captureA));
  processBatch(*aggregatorA, appendOnlyRecord({1, 2}, {10, 5}));
  processBatch(*aggregatorA, appendOnlyRecord({1}, {7}));
  auto* poolA = aggregatorA->memoryPool();
  captureAPtr->clear();
  // The warmed-up state is allocated out of the operator's pool.
  EXPECT_GT(poolA->usedBytes(), 0);
  aggregatorA->close();
  EXPECT_EQ(0, poolA->usedBytes());

  auto captureB =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureBPtr = captureB.get();
  auto aggregatorB = makeAggregator(
      makeNode(
          {sumOfC()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true),
      std::move(captureB));
  processBatch(*aggregatorB, appendOnlyRecord({1, 2}, {10, 5}));
  processBatch(*aggregatorB, appendOnlyRecord({1}, {7}));
  auto* poolB = aggregatorB->memoryPool();
  captureBPtr->clear();
  EXPECT_GT(poolB->usedBytes(), 0);
  // No close(): the destructor releases the state.
  aggregatorB.reset();
  EXPECT_EQ(0, poolB->usedBytes());
}

// Snapshot a warmed-up aggregation into a fresh operator: both the key table
// and the accumulators survive, so restored keys keep their histories.
TEST_F(GroupAggregatorTest, testSnapshotRestoreRoundTrip) {
  auto aggregatorA = makeAggregator(
      makeNode(
          {sumOfC()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true),
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId()));
  processBatch(*aggregatorA, appendOnlyRecord({1, 2}, {10, 5}));
  processBatch(*aggregatorA, appendOnlyRecord({1}, {7}));
  const auto bytes = aggregatorA->ownedKeyedStateBackend()->snapshotBytes();

  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregatorB = makeAggregator(
      makeNode(
          {sumOfC()},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true),
      std::move(capture));
  aggregatorB->ownedKeyedStateBackend()->restoreBytes(bytes);

  // Both keys exist with their pre-snapshot sums (1 -> 17, 2 -> 5): the
  // batch emits each key's -U row with the pre-batch value and +U row with
  // the incremented one, adjacent rows in one record.
  processBatch(*aggregatorB, appendOnlyRecord({1, 2}, {1, 1}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(
      record,
      {RowKind::UPDATE_BEFORE,
       RowKind::UPDATE_AFTER,
       RowKind::UPDATE_BEFORE,
       RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 1, 2, 2}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({17, 18, 5, 6}), record->record()->childAt(1));
}

// Snapshot round-trip for avg(BIGINT): the accumulator serializes through the
// row(double, bigint) intermediate and keeps its sum and count, so the
// restored average continues (21/2 -> 10.5, then 22/3 -> 7.333...).
TEST_F(GroupAggregatorTest, testAvgSnapshotRestoreRoundTrip) {
  auto aggregatorA = makeAggregator(
      makeNode(
          {avgOfC()},
          ROW({"k", "a"}, {BIGINT(), DOUBLE()}),
          /*generateUpdateBefore=*/true),
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId()));
  processBatch(*aggregatorA, appendOnlyRecord({1}, {10}));
  processBatch(*aggregatorA, appendOnlyRecord({1}, {11}));
  const auto bytes = aggregatorA->ownedKeyedStateBackend()->snapshotBytes();

  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregatorB = makeAggregator(
      makeNode(
          {avgOfC()},
          ROW({"k", "a"}, {BIGINT(), DOUBLE()}),
          /*generateUpdateBefore=*/true),
      std::move(capture));
  aggregatorB->ownedKeyedStateBackend()->restoreBytes(bytes);

  processBatch(*aggregatorB, appendOnlyRecord({1}, {1}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 1}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      makeFlatVector<double>(std::vector<double>{10.5, 22.0 / 3}),
      record->record()->childAt(1));
}

// Recovery through the task checkpoint path: StatefulTask::snapshotState
// collects the operator-owned backend's bytes through the operator-chain
// walk, and StatefulTask::initializeState routes them back, so a new task
// deployed over the same plan resumes from the checkpointed accumulators
// instead of starting from empty ones.
TEST_F(GroupAggregatorTest, testSnapshotRestoreThroughTaskCheckpoint) {
  // One aggregation node shared by both tasks, as a recovery redeploys the
  // same plan: the walk frames the record with the node's id, and the
  // restore walk routes it to the operator carrying the same id.
  auto aggregationNode = makeNode(
      {sumOfC()},
      ROW({"k", "s"}, {BIGINT(), BIGINT()}),
      /*generateUpdateBefore=*/true);
  const auto params = std::make_shared<const KeyedStateBackendParameters>(
      StateBackendType::HEAP, "job", "group-agg");
  // Task A: two batches warm the aggregation up (1 -> 17, 2 -> 5).
  auto taskA = makeCheckpointTask(
      aggregationNode,
      "group-agg-checkpoint-a",
      {makeRowVector({"k", "c"}, {bigints({1, 2}), bigints({10, 5})}),
       makeRowVector({"k", "c"}, {bigints({1}), bigints({7})})});
  taskA->initializeState(params);
  int32_t retCode = 0;
  // Drain the two changelog records before finishing the task; the walk
  // needs the operator chain alive to snapshot it.
  ASSERT_NE(nullptr, taskA->next(retCode));
  ASSERT_NE(nullptr, taskA->next(retCode));
  const auto records = taskA->snapshotState(1);
  ASSERT_EQ(1, records.size());
  // The drained task finishes with its outputs consumed.
  ASSERT_EQ(nullptr, taskA->next(retCode));
  ASSERT_EQ(1, retCode);

  // Task B: initialized from A's checkpoint records, then fed one more row
  // per key.
  auto taskB = makeCheckpointTask(
      aggregationNode,
      "group-agg-restore-b",
      {makeRowVector({"k", "c"}, {bigints({1, 2}), bigints({1, 1})})});
  taskB->initializeState(params, records);
  auto output = taskB->next(retCode);
  ASSERT_NE(nullptr, output);
  auto record = std::static_pointer_cast<StreamRecord>(output);
  ASSERT_TRUE(record->isRecord());
  // The restored groups continue from their pre-snapshot accumulators:
  // 1 -> 17 -> 18 and 2 -> 5 -> 6, each key's -U row ahead of its +U row.
  assertRowKinds(
      record,
      {RowKind::UPDATE_BEFORE,
       RowKind::UPDATE_AFTER,
       RowKind::UPDATE_BEFORE,
       RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 1, 2, 2}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({17, 18, 5, 6}), record->record()->childAt(1));
  ASSERT_EQ(nullptr, taskB->next(retCode));
  ASSERT_EQ(1, retCode);
}

TEST_F(GroupAggregatorTest, distinctAcrossTaskCheckpoint) {
  auto node = makeNode(
      {asDistinct(sumOfC())}, ROW({"k", "s"}, {BIGINT(), BIGINT()}), true);
  const auto params = std::make_shared<const KeyedStateBackendParameters>(
      StateBackendType::HEAP, "job", "group-agg");
  auto task = makeCheckpointTask(
      node,
      "distinct-a",
      {makeRowVector({"k", "c"}, {bigints({1, 1}), bigints({10, 10})})});
  task->initializeState(params);
  int32_t code = 0;
  ASSERT_NE(nullptr, task->next(code));
  auto records = task->snapshotState(1);
  ASSERT_EQ(1, records.size());
  ASSERT_EQ(nullptr, task->next(code));
  // A duplicate from the previous task must not be applied again.
  auto restored = makeCheckpointTask(
      node,
      "distinct-b",
      {makeRowVector({"k", "c"}, {bigints({1, 1}), bigints({10, 20})})});
  restored->initializeState(params, records);
  auto result = std::static_pointer_cast<StreamRecord>(restored->next(code));
  ASSERT_NE(nullptr, result);
  assertRowKinds(result, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({10, 30}), result->record()->childAt(1));
  ASSERT_EQ(nullptr, restored->next(code));
}

TEST_F(GroupAggregatorTest, testDistinctAggregatesDeduplicateAppendOnlyInput) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {asDistinct(countOfC()), asDistinct(sumOfC()), asDistinct(avgOfC())},
          ROW({"k", "cnt", "s", "a"}, {BIGINT(), BIGINT(), BIGINT(), DOUBLE()}),
          /*generateUpdateBefore=*/true),
      std::move(capture));

  processBatch(
      *aggregator,
      appendOnlyRecord(
          {1, 1, 1, 1, 2, 2},
          nullableBigints({10, 10, 20, std::nullopt, 10, 10})));
  assertChangelog(
      *capturePtr,
      {RowKind::INSERT, RowKind::INSERT},
      makeRowVector(
          {"k", "cnt", "s", "a"},
          {bigints({1, 2}),
           bigints({2, 1}),
           bigints({30, 10}),
           doubles({15.0, 10.0})}));
  capturePtr->clear();

  processBatch(
      *aggregator,
      appendOnlyRecord({1, 2}, nullableBigints({std::nullopt, std::nullopt})));
  EXPECT_TRUE(capturePtr->records().empty());

  processBatch(
      *aggregator,
      appendOnlyRecord(
          {1, 1, 1, 1, 2, 3},
          nullableBigints({10, 20, 30, std::nullopt, 10, 10})));
  assertChangelog(
      *capturePtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER, RowKind::INSERT},
      makeRowVector(
          {"k", "cnt", "s", "a"},
          {bigints({1, 1, 3}),
           bigints({2, 3, 1}),
           bigints({30, 60, 10}),
           doubles({15.0, 20.0, 10.0})}));
}

TEST_F(GroupAggregatorTest, testMixedDistinctAndNonDistinctAggregates) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {sumOfC(), asDistinct(countOfC())},
          ROW({"k", "s", "cnt"}, {BIGINT(), BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true),
      std::move(capture));

  processBatch(*aggregator, appendOnlyRecord({1, 1, 2}, {10, 10, 10}));
  assertChangelog(
      *capturePtr,
      {RowKind::INSERT, RowKind::INSERT},
      makeRowVector(
          {"k", "s", "cnt"},
          {bigints({1, 2}), bigints({20, 10}), bigints({1, 1})}));
  capturePtr->clear();

  processBatch(*aggregator, appendOnlyRecord({1}, {10}));
  assertChangelog(
      *capturePtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "s", "cnt"},
          {bigints({1, 1}), bigints({20, 30}), bigints({1, 1})}));
}

#ifdef VELOX_TEST_FLINK_DISTINCT
TEST_F(GroupAggregatorTest, flinkDistinctRetraction) {
  aggregate::flinksql::registerAggregateFunctions("native_", false);
  auto call = [&](const std::string& name) {
    auto aggregate = countOfC();
    aggregate.call = std::make_shared<core::CallTypedExpr>(
        BIGINT(), std::vector<core::TypedExprPtr>{fieldC()}, name);
    return asDistinct(aggregate);
  };
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {call("native_avg"), call("native_count")},
          ROW({"k", "avg", "cnt"}, {BIGINT(), BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  processBatch(*aggregator, appendOnlyRecord({1, 1, 1}, {10, 10, 20}));
  assertChangelog(
      *capturePtr,
      {RowKind::INSERT},
      makeRowVector(
          {"k", "avg", "cnt"}, {bigints({1}), bigints({15}), bigints({2})}));
  capturePtr->clear();

  processBatch(*aggregator, recordWithKinds({1}, {10}, {RowKind::DELETE}));
  EXPECT_TRUE(capturePtr->records().empty());

  processBatch(*aggregator, recordWithKinds({1}, {10}, {RowKind::DELETE}));
  assertChangelog(
      *capturePtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "avg", "cnt"},
          {bigints({1, 1}), bigints({15, 20}), bigints({2, 1})}));
  capturePtr->clear();

  processBatch(*aggregator, appendOnlyRecord({1}, {10}));
  assertChangelog(
      *capturePtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "avg", "cnt"},
          {bigints({1, 1}), bigints({20, 15}), bigints({1, 2})}));
}

TEST_F(GroupAggregatorTest, flinkDistinctMaskedRestoreAndRetract) {
  aggregate::flinksql::registerAggregateFunctions("masked_", false);
  auto count = asDistinct(countOfC());
  count.call = std::make_shared<core::CallTypedExpr>(
      BIGINT(), std::vector<core::TypedExprPtr>{fieldC()}, "masked_count");
  auto filtered = count;
  filtered.mask = std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(), "f");
  auto node = [&] {
    return makeNode(
        {filtered, count},
        ROW({"k", "filtered", "all"}, {BIGINT(), BIGINT(), BIGINT()}),
        /*generateUpdateBefore=*/true,
        /*needRetraction=*/true,
        ROW({"k", "c", "f"}, {BIGINT(), BIGINT(), BOOLEAN()}));
  };
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* target = capture.get();
  auto source = makeAggregator(node(), std::move(capture));
  processBatch(
      *source,
      std::make_shared<StreamRecord>(
          "group-agg",
          makeRowVector(
              {"k", "c", "f"},
              {bigints({1, 1, 1, 1, 1, 1}),
               nullableBigints({10, 10, 10, 20, std::nullopt, 30}),
               makeNullableFlatVector<bool>(
                   {true, true, false, std::nullopt, true, true})})));
  assertChangelog(
      *target,
      {RowKind::INSERT},
      makeRowVector(
          {"k", "filtered", "all"},
          {bigints({1}), bigints({2}), bigints({3})}));
  const auto bytes = source->ownedKeyedStateBackend()->snapshotBytes();
  auto sink = std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* out = sink.get();
  auto restored = makeAggregator(node(), std::move(sink));
  restored->ownedKeyedStateBackend()->restoreBytes(bytes);
  auto removeTen = [&](bool mask) {
    processBatch(
        *restored,
        std::make_shared<StreamRecord>(
            "group-agg",
            makeRowVector(
                {"k", "c", "f"},
                {bigints({1}),
                 bigints({10}),
                 makeNullableFlatVector<bool>({mask})}),
            makeFlatVector<int8_t>(
                std::vector<int8_t>{static_cast<int8_t>(RowKind::DELETE)})));
  };
  removeTen(true);
  EXPECT_TRUE(out->records().empty());
  // The third copy is still present, but only in the unfiltered call.
  removeTen(true);
  assertChangelog(
      *out,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "filtered", "all"},
          {bigints({1, 1}), bigints({2, 1}), bigints({3, 3})}));
  out->clear();
  removeTen(false);
  assertChangelog(
      *out,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "filtered", "all"},
          {bigints({1, 1}), bigints({1, 1}), bigints({3, 2})}));
}
#endif

TEST_F(GroupAggregatorTest, testDistinctRetractionTracksValueMultiplicity) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {asDistinct(retractableSumOfC()), asDistinct(countOfC())},
          ROW({"k", "s", "cnt"}, {BIGINT(), BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  processBatch(*aggregator, appendOnlyRecord({1, 1, 1}, {10, 10, 20}));
  assertChangelog(
      *capturePtr,
      {RowKind::INSERT},
      makeRowVector(
          {"k", "s", "cnt"}, {bigints({1}), bigints({30}), bigints({2})}));
  capturePtr->clear();

  processBatch(*aggregator, recordWithKinds({1}, {10}, {RowKind::DELETE}));
  EXPECT_TRUE(capturePtr->records().empty());

  processBatch(*aggregator, recordWithKinds({1}, {10}, {RowKind::DELETE}));
  assertChangelog(
      *capturePtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "s", "cnt"},
          {bigints({1, 1}), bigints({30, 20}), bigints({2, 1})}));
  capturePtr->clear();

  processBatch(*aggregator, appendOnlyRecord({1}, {10}));
  assertChangelog(
      *capturePtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "s", "cnt"},
          {bigints({1, 1}), bigints({20, 30}), bigints({1, 2})}));
}

TEST_F(GroupAggregatorTest, testDistinctNewKeyPureRetractClearsState) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {asDistinct(retractableSumOfC()), asDistinct(countOfC())},
          ROW({"k", "s", "cnt"}, {BIGINT(), BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  processBatch(
      *aggregator,
      recordWithKinds({1, 1}, {10, 10}, {RowKind::DELETE, RowKind::DELETE}));
  EXPECT_TRUE(capturePtr->records().empty());

  processBatch(*aggregator, appendOnlyRecord({1}, {10}));
  assertChangelog(
      *capturePtr,
      {RowKind::INSERT},
      makeRowVector(
          {"k", "s", "cnt"}, {bigints({1}), bigints({10}), bigints({1})}));
}

TEST_F(GroupAggregatorTest, testDistinctOverRetractionRequiresCompensation) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {asDistinct(retractableSumOfC()), asDistinct(countOfC())},
          ROW({"k", "s", "cnt"}, {BIGINT(), BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  processBatch(*aggregator, appendOnlyRecord({1, 1, 1}, {10, 20, 20}));
  assertChangelog(
      *capturePtr,
      {RowKind::INSERT},
      makeRowVector(
          {"k", "s", "cnt"}, {bigints({1}), bigints({30}), bigints({2})}));
  capturePtr->clear();

  processBatch(
      *aggregator,
      recordWithKinds({1, 1}, {10, 10}, {RowKind::DELETE, RowKind::DELETE}));
  assertChangelog(
      *capturePtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "s", "cnt"},
          {bigints({1, 1}), bigints({30, 20}), bigints({2, 1})}));
  capturePtr->clear();

  processBatch(*aggregator, appendOnlyRecord({1}, {10}));
  EXPECT_TRUE(capturePtr->records().empty());

  processBatch(*aggregator, appendOnlyRecord({1}, {10}));
  assertChangelog(
      *capturePtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "s", "cnt"},
          {bigints({1, 1}), bigints({20, 30}), bigints({1, 2})}));
}

TEST_F(GroupAggregatorTest, testDistinctLastRawRowDeleteClearsState) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {asDistinct(retractableSumOfC()), asDistinct(countOfC())},
          ROW({"k", "s", "cnt"}, {BIGINT(), BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  processBatch(*aggregator, appendOnlyRecord({1, 1}, {10, 20}));
  assertChangelog(
      *capturePtr,
      {RowKind::INSERT},
      makeRowVector(
          {"k", "s", "cnt"}, {bigints({1}), bigints({30}), bigints({2})}));
  capturePtr->clear();

  processBatch(
      *aggregator,
      recordWithKinds({1, 1}, {10, 20}, {RowKind::DELETE, RowKind::DELETE}));
  assertChangelog(
      *capturePtr,
      {RowKind::DELETE},
      makeRowVector(
          {"k", "s", "cnt"}, {bigints({1}), bigints({30}), bigints({2})}));
  capturePtr->clear();

  processBatch(*aggregator, appendOnlyRecord({1}, {10}));
  assertChangelog(
      *capturePtr,
      {RowKind::INSERT},
      makeRowVector(
          {"k", "s", "cnt"}, {bigints({1}), bigints({10}), bigints({1})}));
}

TEST_F(GroupAggregatorTest, testDistinctNullOnlyRowsMaintainGroupLifecycle) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {asDistinct(countOfC())},
          ROW({"k", "cnt"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  processBatch(
      *aggregator,
      appendOnlyRecord({1, 1}, nullableBigints({std::nullopt, std::nullopt})));
  assertChangelog(
      *capturePtr,
      {RowKind::INSERT},
      makeRowVector({"k", "cnt"}, {bigints({1}), bigints({0})}));
  capturePtr->clear();

  processBatch(
      *aggregator, appendOnlyRecord({1}, nullableBigints({std::nullopt})));
  EXPECT_TRUE(capturePtr->records().empty());

  processBatch(
      *aggregator,
      recordWithKinds({1}, nullableBigints({std::nullopt}), {RowKind::DELETE}));
  EXPECT_TRUE(capturePtr->records().empty());

  processBatch(
      *aggregator,
      recordWithKinds(
          {1, 1},
          nullableBigints({std::nullopt, std::nullopt}),
          {RowKind::DELETE, RowKind::DELETE}));
  assertChangelog(
      *capturePtr,
      {RowKind::DELETE},
      makeRowVector({"k", "cnt"}, {bigints({1}), bigints({0})}));
  capturePtr->clear();

  processBatch(*aggregator, appendOnlyRecord({1}, {10}));
  assertChangelog(
      *capturePtr,
      {RowKind::INSERT},
      makeRowVector({"k", "cnt"}, {bigints({1}), bigints({1})}));
}

TEST_F(GroupAggregatorTest, testDistinctConstantArgument) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {asDistinct(sumOfConstant())},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true),
      std::move(capture));

  processBatch(*aggregator, appendOnlyRecord({1, 1, 1, 2}, {1, 2, 3, 4}));
  assertChangelog(
      *capturePtr,
      {RowKind::INSERT, RowKind::INSERT},
      makeRowVector({"k", "s"}, {bigints({1, 2}), bigints({10, 10})}));
  capturePtr->clear();

  processBatch(*aggregator, appendOnlyRecord({1, 1}, {5, 6}));
  EXPECT_TRUE(capturePtr->records().empty());
}

TEST_F(GroupAggregatorTest, testDistinctMaskFiltersAccumulation) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {asDistinct(sumOfCMasked())},
          ROW({"k", "s"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/false,
          ROW({"k", "c", "f"}, {BIGINT(), BIGINT(), BOOLEAN()})),
      std::move(capture));

  processBatch(
      *aggregator, maskedRecord({1, 1, 2}, {10, 10, 5}, {true, false, false}));
  assertChangelog(
      *capturePtr,
      {RowKind::INSERT, RowKind::INSERT},
      makeRowVector(
          {"k", "s"}, {bigints({1, 2}), nullableBigints({10, std::nullopt})}));
  capturePtr->clear();

  processBatch(
      *aggregator, maskedRecord({1, 1, 2}, {10, 20, 5}, {true, false, true}));
  assertChangelog(
      *capturePtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "s"}, {bigints({2, 2}), nullableBigints({std::nullopt, 5})}));
}

TEST_F(GroupAggregatorTest, testDistinctSnapshotRestorePreservesMultiplicity) {
  auto captureA =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureAPtr = captureA.get();
  auto aggregatorA = makeAggregator(
      makeNode(
          {asDistinct(retractableSumOfC()), asDistinct(countOfC())},
          ROW({"k", "s", "cnt"}, {BIGINT(), BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(captureA));
  processBatch(*aggregatorA, appendOnlyRecord({1, 1, 1}, {10, 10, 20}));
  assertChangelog(
      *captureAPtr,
      {RowKind::INSERT},
      makeRowVector(
          {"k", "s", "cnt"}, {bigints({1}), bigints({30}), bigints({2})}));
  captureAPtr->clear();

  const auto bytes = aggregatorA->ownedKeyedStateBackend()->snapshotBytes();

  processBatch(*aggregatorA, appendOnlyRecord({1}, {10}));
  EXPECT_TRUE(captureAPtr->records().empty());
  processBatch(*aggregatorA, appendOnlyRecord({1}, {30}));
  assertChangelog(
      *captureAPtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "s", "cnt"},
          {bigints({1, 1}), bigints({30, 60}), bigints({2, 3})}));

  auto captureB =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureBPtr = captureB.get();
  auto aggregatorB = makeAggregator(
      makeNode(
          {asDistinct(retractableSumOfC()), asDistinct(countOfC())},
          ROW({"k", "s", "cnt"}, {BIGINT(), BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(captureB));
  aggregatorB->ownedKeyedStateBackend()->restoreBytes(bytes);

  processBatch(*aggregatorB, recordWithKinds({1}, {10}, {RowKind::DELETE}));
  EXPECT_TRUE(captureBPtr->records().empty());
  processBatch(*aggregatorB, recordWithKinds({1}, {10}, {RowKind::DELETE}));
  assertChangelog(
      *captureBPtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "s", "cnt"},
          {bigints({1, 1}), bigints({30, 20}), bigints({2, 1})}));
}

TEST_F(
    GroupAggregatorTest,
    testDistinctByteBackendCommitMaterializeAndRestore) {
  taskBackend_ = std::make_unique<ByteStateBackendForTest>(
      std::make_shared<const KeyedStateBackendParameters>(
          StateBackendType::HEAP,
          "job",
          "group-agg",
          /*maxParallelism=*/8,
          /*startKeyGroup=*/0,
          /*numKeyGroups=*/8));

  auto captureA =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureAPtr = captureA.get();
  auto aggregatorA = makeAggregator(
      makeNode(
          {asDistinct(retractableSumOfC()), asDistinct(countOfC())},
          ROW({"k", "s", "cnt"}, {BIGINT(), BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(captureA));

  processBatch(*aggregatorA, appendOnlyRecord({1, 1, 1}, {10, 10, 20}));
  assertChangelog(
      *captureAPtr,
      {RowKind::INSERT},
      makeRowVector(
          {"k", "s", "cnt"}, {bigints({1}), bigints({30}), bigints({2})}));
  captureAPtr->clear();

  // Commit dropped the first batch's row handles. Materialize both composite
  // intermediates; duplicate 20 changes only raw rows 3 -> 4.
  processBatch(*aggregatorA, appendOnlyRecord({1}, {20}));
  EXPECT_TRUE(captureAPtr->records().empty());

  const auto bytes = aggregatorA->ownedKeyedStateBackend()->snapshotBytes();
  aggregatorA.reset();

  auto captureB =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureBPtr = captureB.get();
  auto aggregatorB = makeAggregator(
      makeNode(
          {asDistinct(retractableSumOfC()), asDistinct(countOfC())},
          ROW({"k", "s", "cnt"}, {BIGINT(), BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(captureB));
  aggregatorB->ownedKeyedStateBackend()->restoreBytes(bytes);

  // Fresh materialization restores 10 twice and raw rows 4; 2 -> 1 is silent.
  processBatch(*aggregatorB, recordWithKinds({1}, {10}, {RowKind::DELETE}));
  EXPECT_TRUE(captureBPtr->records().empty());

  // The next batch materializes again; 1 -> 0 retracts inner sum/count.
  processBatch(*aggregatorB, recordWithKinds({1}, {10}, {RowKind::DELETE}));
  assertChangelog(
      *captureBPtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "s", "cnt"},
          {bigints({1, 1}), bigints({30, 20}), bigints({2, 1})}));
  captureBPtr->clear();

  // Another fresh materialization: reinserting 10 activates it exactly once.
  processBatch(*aggregatorB, appendOnlyRecord({1}, {10}));
  assertChangelog(
      *captureBPtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector(
          {"k", "s", "cnt"},
          {bigints({1, 1}), bigints({20, 30}), bigints({1, 2})}));
}

TEST_F(
    GroupAggregatorTest,
    testDistinctRealCanonicalizesNanAndSeparatesSignedZero) {
  const auto nanA = realFromBits(0x7fc00001U);
  const auto nanB = realFromBits(0x7fc12345U);
  const auto nanC = realFromBits(0x7fc00002U);
  const auto nanD = realFromBits(0x7fc00003U);
  const auto positiveZero = realFromBits(0x00000000U);
  const auto negativeZero = realFromBits(0x80000000U);

  auto captureA =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureAPtr = captureA.get();
  auto aggregatorA =
      makeAggregator(makeDistinctCountNode(REAL()), std::move(captureA));

  // Raw rows 0 -> 5: NaN payloads share one key and signed zeros do not.
  processBatch(
      *aggregatorA,
      appendOnlyRecord(
          {1, 1, 1, 1, 1},
          makeFlatVector<float>(std::vector<float>{
              nanA, nanB, positiveZero, negativeZero, negativeZero})));
  assertChangelog(
      *captureAPtr,
      {RowKind::INSERT},
      makeRowVector({"k", "cnt"}, {bigints({1}), bigints({3})}));
  captureAPtr->clear();

  // Raw rows 5 -> 2: both NaN copies and +0 disappear; two -0 rows remain.
  processBatch(
      *aggregatorA,
      recordWithKinds(
          {1, 1, 1},
          makeFlatVector<float>(std::vector<float>{nanC, nanD, positiveZero}),
          {RowKind::DELETE, RowKind::DELETE, RowKind::DELETE}));
  assertChangelog(
      *captureAPtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector({"k", "cnt"}, {bigints({1, 1}), bigints({3, 1})}));
  captureAPtr->clear();

  // Raw rows 2 -> 1: +0 goes 0 -> -1, so the distinct count stays at 1.
  processBatch(
      *aggregatorA,
      recordWithKinds(
          {1},
          makeFlatVector<float>(std::vector<float>{positiveZero}),
          {RowKind::DELETE}));
  EXPECT_TRUE(captureAPtr->records().empty());

  const auto bytes = aggregatorA->ownedKeyedStateBackend()->snapshotBytes();
  aggregatorA.reset();

  auto captureB =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureBPtr = captureB.get();
  auto aggregatorB =
      makeAggregator(makeDistinctCountNode(REAL()), std::move(captureB));
  aggregatorB->ownedKeyedStateBackend()->restoreBytes(bytes);

  // Restored raw rows 1 -> 2: +0 goes -1 -> 0 without driving inner count.
  processBatch(
      *aggregatorB,
      appendOnlyRecord(
          {1}, makeFlatVector<float>(std::vector<float>{positiveZero})));
  EXPECT_TRUE(captureBPtr->records().empty());

  // Raw rows 2 -> 3: the second +0 insertion activates it again.
  processBatch(
      *aggregatorB,
      appendOnlyRecord(
          {1}, makeFlatVector<float>(std::vector<float>{positiveZero})));
  assertChangelog(
      *captureBPtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector({"k", "cnt"}, {bigints({1, 1}), bigints({1, 2})}));
  captureBPtr->clear();

  // Raw rows 3 -> 0: RecordCounter drives -D with the pre-batch count.
  processBatch(
      *aggregatorB,
      recordWithKinds(
          {1, 1, 1},
          makeFlatVector<float>(
              std::vector<float>{negativeZero, negativeZero, positiveZero}),
          {RowKind::DELETE, RowKind::DELETE, RowKind::DELETE}));
  assertChangelog(
      *captureBPtr,
      {RowKind::DELETE},
      makeRowVector({"k", "cnt"}, {bigints({1}), bigints({2})}));
}

TEST_F(
    GroupAggregatorTest,
    testDistinctDoubleCanonicalizesNanAndSeparatesSignedZeroAfterRestore) {
  const auto nanA = doubleFromBits(0x7ff8000000000001ULL);
  const auto nanB = doubleFromBits(0x7ff8000000000002ULL);
  const auto nanC = doubleFromBits(0x7ff8000000000003ULL);
  const auto nanD = doubleFromBits(0x7ff8000000000004ULL);
  const auto positiveZero = doubleFromBits(0x0000000000000000ULL);
  const auto negativeZero = doubleFromBits(0x8000000000000000ULL);

  auto captureA =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureAPtr = captureA.get();
  auto aggregatorA =
      makeAggregator(makeDistinctCountNode(DOUBLE()), std::move(captureA));

  // Raw rows 0 -> 4: two NaNs canonicalize, while +0 and -0 stay separate.
  processBatch(
      *aggregatorA,
      appendOnlyRecord(
          {1, 1, 1, 1},
          makeFlatVector<double>(
              std::vector<double>{nanA, nanB, positiveZero, negativeZero})));
  assertChangelog(
      *captureAPtr,
      {RowKind::INSERT},
      makeRowVector({"k", "cnt"}, {bigints({1}), bigints({3})}));
  captureAPtr->clear();

  const auto bytes = aggregatorA->ownedKeyedStateBackend()->snapshotBytes();
  aggregatorA.reset();

  auto captureB =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureBPtr = captureB.get();
  auto aggregatorB =
      makeAggregator(makeDistinctCountNode(DOUBLE()), std::move(captureB));
  aggregatorB->ownedKeyedStateBackend()->restoreBytes(bytes);

  // Raw rows 4 -> 2: unseen NaN payloads retract the restored canonical key.
  processBatch(
      *aggregatorB,
      recordWithKinds(
          {1, 1},
          makeFlatVector<double>(std::vector<double>{nanC, nanD}),
          {RowKind::DELETE, RowKind::DELETE}));
  assertChangelog(
      *captureBPtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector({"k", "cnt"}, {bigints({1, 1}), bigints({3, 2})}));
  captureBPtr->clear();

  // Raw rows 2 -> 4: duplicate zeros leave the restored distinct count intact.
  processBatch(
      *aggregatorB,
      appendOnlyRecord(
          {1, 1},
          makeFlatVector<double>(
              std::vector<double>{positiveZero, negativeZero})));
  EXPECT_TRUE(captureBPtr->records().empty());

  // Raw rows 4 -> 2: only the second +0 retraction drives inner count 2 -> 1.
  processBatch(
      *aggregatorB,
      recordWithKinds(
          {1, 1},
          makeFlatVector<double>(
              std::vector<double>{positiveZero, positiveZero}),
          {RowKind::DELETE, RowKind::DELETE}));
  assertChangelog(
      *captureBPtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector({"k", "cnt"}, {bigints({1, 1}), bigints({2, 1})}));
}

TEST_F(GroupAggregatorTest, testDistinctVarcharOwnsLongKeysAcrossRestore) {
  const std::string alpha(128, 'a');
  const std::string beta(160, 'b');
  const std::string gamma(192, 'c');

  auto captureA =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureAPtr = captureA.get();
  auto aggregatorA =
      makeAggregator(makeDistinctCountNode(VARCHAR()), std::move(captureA));

  // Raw rows 0 -> 2. Each input vector is released after its batch.
  processBatch(
      *aggregatorA,
      appendOnlyRecord(
          {1, 1},
          makeFlatVector<std::string>(std::vector<std::string>{alpha, beta})));
  assertChangelog(
      *captureAPtr,
      {RowKind::INSERT},
      makeRowVector({"k", "cnt"}, {bigints({1}), bigints({2})}));
  captureAPtr->clear();

  // Raw rows 2 -> 4: equal contents in new buffers are duplicates.
  processBatch(
      *aggregatorA,
      appendOnlyRecord(
          {1, 1},
          makeFlatVector<std::string>(std::vector<std::string>{
              std::string(alpha), std::string(beta)})));
  EXPECT_TRUE(captureAPtr->records().empty());

  // Raw rows 4 -> 3: the first gamma retraction creates a negative key.
  processBatch(
      *aggregatorA,
      recordWithKinds(
          {1},
          makeFlatVector<std::string>(std::vector<std::string>{gamma}),
          {RowKind::DELETE}));
  EXPECT_TRUE(captureAPtr->records().empty());

  const auto bytes = aggregatorA->ownedKeyedStateBackend()->snapshotBytes();
  aggregatorA.reset();

  auto captureB =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureBPtr = captureB.get();
  auto aggregatorB =
      makeAggregator(makeDistinctCountNode(VARCHAR()), std::move(captureB));
  aggregatorB->ownedKeyedStateBackend()->restoreBytes(bytes);

  // Restored raw rows 3 -> 2: alpha 2 -> 1 does not change the inner count.
  processBatch(
      *aggregatorB,
      recordWithKinds(
          {1},
          makeFlatVector<std::string>(
              std::vector<std::string>{std::string(alpha)}),
          {RowKind::DELETE}));
  EXPECT_TRUE(captureBPtr->records().empty());

  // Raw rows 2 -> 1: a new alpha buffer retracts the last restored copy.
  processBatch(
      *aggregatorB,
      recordWithKinds(
          {1},
          makeFlatVector<std::string>(
              std::vector<std::string>{std::string(alpha)}),
          {RowKind::DELETE}));
  assertChangelog(
      *captureBPtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector({"k", "cnt"}, {bigints({1, 1}), bigints({2, 1})}));
  captureBPtr->clear();

  // Raw rows 1 -> 2: one gamma insert only compensates its restored debt.
  processBatch(
      *aggregatorB,
      appendOnlyRecord(
          {1},
          makeFlatVector<std::string>(
              std::vector<std::string>{std::string(gamma)})));
  EXPECT_TRUE(captureBPtr->records().empty());

  // Raw rows 2 -> 3: the next gamma buffer activates the owned restored key.
  processBatch(
      *aggregatorB,
      appendOnlyRecord(
          {1},
          makeFlatVector<std::string>(
              std::vector<std::string>{std::string(gamma)})));
  assertChangelog(
      *captureBPtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector({"k", "cnt"}, {bigints({1, 1}), bigints({1, 2})}));
}

TEST_F(GroupAggregatorTest, testDistinctDecimal20UsesInt128KeysAcrossRestore) {
  const auto decimalType = DECIMAL(20, 2);
  const int128_t valueA = (int128_t(1) << 66) + 123;
  const int128_t valueB = (int128_t(1) << 65) + 123;

  auto captureA =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureAPtr = captureA.get();
  auto aggregatorA =
      makeAggregator(makeDistinctCountNode(decimalType), std::move(captureA));

  // Key 1 raw rows 0 -> 3, key 2 raw rows 0 -> 1; low bits alone would collide.
  processBatch(
      *aggregatorA,
      appendOnlyRecord(
          {1, 1, 1, 2},
          makeFlatVector<int128_t>(
              std::vector<int128_t>{valueA, valueA, valueB, valueA},
              decimalType)));
  assertChangelog(
      *captureAPtr,
      {RowKind::INSERT, RowKind::INSERT},
      makeRowVector({"k", "cnt"}, {bigints({1, 2}), bigints({2, 1})}));
  captureAPtr->clear();

  const auto bytes = aggregatorA->ownedKeyedStateBackend()->snapshotBytes();
  aggregatorA.reset();

  auto captureB =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureBPtr = captureB.get();
  auto aggregatorB =
      makeAggregator(makeDistinctCountNode(decimalType), std::move(captureB));
  aggregatorB->ownedKeyedStateBackend()->restoreBytes(bytes);

  // Key 1 raw rows 3 -> 2: valueA 2 -> 1 leaves both distinct keys active.
  processBatch(
      *aggregatorB,
      recordWithKinds(
          {1},
          makeFlatVector<int128_t>(std::vector<int128_t>{valueA}, decimalType),
          {RowKind::DELETE}));
  EXPECT_TRUE(captureBPtr->records().empty());

  // Key 1 raw rows 2 -> 1: valueA 1 -> 0 updates only key 1.
  processBatch(
      *aggregatorB,
      recordWithKinds(
          {1},
          makeFlatVector<int128_t>(std::vector<int128_t>{valueA}, decimalType),
          {RowKind::DELETE}));
  assertChangelog(
      *captureBPtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector({"k", "cnt"}, {bigints({1, 1}), bigints({2, 1})}));
  captureBPtr->clear();

  // Key 1 raw rows 1 -> 2: reinsertion exercises the restored aligned state.
  processBatch(
      *aggregatorB,
      appendOnlyRecord(
          {1},
          makeFlatVector<int128_t>(
              std::vector<int128_t>{valueA}, decimalType)));
  assertChangelog(
      *captureBPtr,
      {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER},
      makeRowVector({"k", "cnt"}, {bigints({1, 1}), bigints({1, 2})}));
}

TEST_F(GroupAggregatorTest, testDistinctRejectsZeroAndMultipleArguments) {
  VELOX_ASSERT_THROW(
      makeAggregator(
          makeNode(
              {asDistinct(countStar())},
              ROW({"k", "cnt"}, {BIGINT(), BIGINT()}),
              /*generateUpdateBefore=*/true),
          std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId())),
      "Stateful DISTINCT requires exactly one argument");

  const auto mapType = MAP(BIGINT(), BIGINT());
  core::AggregationNode::Aggregate mapAgg;
  mapAgg.call = std::make_shared<core::CallTypedExpr>(
      mapType, std::vector<core::TypedExprPtr>{fieldC(), fieldC()}, "map_agg");
  mapAgg.rawInputTypes = {BIGINT(), BIGINT()};
  VELOX_ASSERT_THROW(
      makeAggregator(
          makeNode(
              {asDistinct(mapAgg)},
              ROW({"k", "m"}, {BIGINT(), mapType}),
              /*generateUpdateBefore=*/true),
          std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId())),
      "Stateful DISTINCT requires exactly one argument");
}

TEST_F(
    GroupAggregatorTest,
    testDistinctNeedRetractionRequiresRetractableInner) {
  VELOX_ASSERT_THROW(
      makeAggregator(
          makeNode(
              {asDistinct(sumOfC())},
              ROW({"k", "s"}, {BIGINT(), BIGINT()}),
              /*generateUpdateBefore=*/true,
              /*needRetraction=*/true),
          std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId())),
      "DISTINCT retraction requires a retractable inner aggregate");
}

// Global aggregation without a key: an empty key set declares global state
// (Flink's keyless aggregation), every input row maps to the backend's one
// key row, and the changelog carries the aggregate columns only.
TEST_F(GroupAggregatorTest, testGlobalAggregateWithoutKeys) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {sumOfC()},
          ROW({"s"}, {BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/false,
          ROW({"c"}, {BIGINT()}),
          /*keyChannels=*/{},
          /*keyTypes=*/{}),
      std::move(capture));

  // Batch 1: +I 15 (10 + 5 across the whole input) - the global key is new
  // on its first sight, like any other key.
  processBatch(
      *aggregator,
      std::make_shared<StreamRecord>(
          "group-agg", makeRowVector({"c"}, {bigints({10, 5})})));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  ASSERT_EQ(1, record->record()->size());
  ASSERT_EQ(1, record->record()->childrenSize());
  facebook::velox::test::assertEqualVectors(
      bigints({15}), record->record()->childAt(0));
  capturePtr->clear();

  // Batch 2: -U 15, +U 16 adjacent for the one global key.
  processBatch(
      *aggregator,
      std::make_shared<StreamRecord>(
          "group-agg", makeRowVector({"c"}, {bigints({1})})));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({15, 16}), record->record()->childAt(0));
}

// A FILTER mask that selects nothing must not drive the aggregate at all:
// calling addRawInput with an empty selection is not a no-op for every
// function - a constant-parameter aggregate such as approx_percentile would
// initialise its parameter from an all-filtered batch and reject a later batch
// carrying a different one. The fixture's call counter proves the skip.
TEST_F(GroupAggregatorTest, testAllFilteredBatchSkipsAggregateCalls) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {retractableSumOfCMasked()},
          ROW({"k", "sum"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/false,
          /*needRetraction=*/false,
          ROW({"k", "c", "f"}, {BIGINT(), BIGINT(), BOOLEAN()})),
      std::move(capture));

  // Batch 1: one row passes the mask: +I (1, 5).
  processBatch(*aggregator, maskedRecord({1, 1}, {5, 7}, {true, false}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({5}), record->record()->childAt(1));
  capturePtr->clear();
  const auto callsAfterFirstBatch = g_retractableSumRawInputCalls;
  ASSERT_GT(callsAfterFirstBatch, 0);

  // Batch 2: the mask selects nothing - no aggregate call, no emission, and
  // the state is untouched.
  processBatch(*aggregator, maskedRecord({1, 1}, {100, 200}, {false, false}));
  EXPECT_EQ(g_retractableSumRawInputCalls, callsAfterFirstBatch);
  EXPECT_TRUE(capturePtr->records().empty());

  // Batch 3: a passing row aggregates against the same state: 5 + 3 = 8.
  processBatch(*aggregator, maskedRecord({1}, {3}, {true}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({8}), record->record()->childAt(1));
}

// An existing key's -U applies before its +U (Flink's per-key event order),
// not after every accumulation of the batch. For a DOUBLE sum the difference
// is observable: the state holds 1e16 and the update replaces it with 1.
// Retracting first gives 1; accumulating 1 first rounds 1e16 + 1 back to 1e16
// and the later retraction leaves 0.
TEST_F(GroupAggregatorTest, testExistingKeyUpdatePreservesEventOrder) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {retractableSumDoubleOfC()},
          ROW({"k", "sum"}, {BIGINT(), DOUBLE()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true,
          ROW({"k", "c"}, {BIGINT(), DOUBLE()})),
      std::move(capture));

  processBatch(*aggregator, appendOnlyDoubleRecord({1}, {1e16}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      doubles({1e16}), record->record()->childAt(1));
  capturePtr->clear();

  // -U 1e16 followed by +U 1 for the same key, in one batch.
  processBatch(
      *aggregator,
      doubleRecordWithKinds(
          {1, 1},
          {1e16, 1.0},
          {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      doubles({1e16, 1.0}), record->record()->childAt(1));
}

// A retract for a key that has no state is dropped (Flink's GroupAggFunction),
// so a later insert of the same key survives - in one batch as well as split
// over two batches. Netting the batch instead would clear the fresh key and
// lose the insert.
TEST_F(GroupAggregatorTest, testAbsentKeyRetractThenAccumulateSameBatch) {
  const auto node = [&]() {
    return makeNode(
        {countOfC()},
        ROW({"k", "cnt"}, {BIGINT(), BIGINT()}),
        /*generateUpdateBefore=*/true,
        /*needRetraction=*/true);
  };

  // Layout A: -D then +I of one fresh key in a single batch.
  auto captureA =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureAPtr = captureA.get();
  auto aggregatorA = makeAggregator(node(), std::move(captureA));
  processBatch(
      *aggregatorA,
      recordWithKinds({7, 7}, {10, 20}, {RowKind::DELETE, RowKind::INSERT}));
  ASSERT_EQ(captureAPtr->records().size(), 1);
  auto recordA = recordAt(*captureAPtr, 0);
  assertRowKinds(recordA, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({7}), recordA->record()->childAt(0));
  // The insert survives: the count is 1, not a netted zero.
  facebook::velox::test::assertEqualVectors(
      bigints({1}), recordA->record()->childAt(1));

  // Layout B: the same two events in two batches; the final state must agree.
  auto captureB =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureBPtr = captureB.get();
  auto aggregatorB = makeAggregator(node(), std::move(captureB));
  processBatch(*aggregatorB, recordWithKinds({7}, {10}, {RowKind::DELETE}));
  EXPECT_TRUE(captureBPtr->records().empty());
  processBatch(*aggregatorB, recordWithKinds({7}, {20}, {RowKind::INSERT}));
  ASSERT_EQ(captureBPtr->records().size(), 1);
  auto recordB = recordAt(*captureBPtr, 0);
  assertRowKinds(recordB, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({7}), recordB->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({1}), recordB->record()->childAt(1));
}

// A retraction segment that exhausts a key's records is the state boundary
// inside a batch as well: the accumulator starts over and the retractions
// beyond zero are dropped. With one live row, DELETE(10), DELETE(10),
// INSERT(20) leaves one row - the same final state as the three events in
// three batches - instead of a final -D that loses the insert.
TEST_F(GroupAggregatorTest, testRetractPastZeroWithinBatchKeepsLaterInsert) {
  const auto node = [&]() {
    return makeNode(
        {retractableSumOfC()},
        ROW({"k", "sum"}, {BIGINT(), BIGINT()}),
        /*generateUpdateBefore=*/true,
        /*needRetraction=*/true);
  };

  // Layout A: the three events in one batch.
  auto captureA =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureAPtr = captureA.get();
  auto aggregatorA = makeAggregator(node(), std::move(captureA));
  processBatch(*aggregatorA, appendOnlyRecord({1}, {10}));
  captureAPtr->clear();
  processBatch(
      *aggregatorA,
      recordWithKinds(
          {1, 1, 1},
          {10, 10, 20},
          {RowKind::DELETE, RowKind::DELETE, RowKind::INSERT}));
  ASSERT_EQ(captureAPtr->records().size(), 1);
  auto recordA = recordAt(*captureAPtr, 0);
  assertRowKinds(recordA, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 1}), recordA->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      bigints({10, 20}), recordA->record()->childAt(1));

  // Layout B: the same events in three batches; the final state must agree.
  auto captureB =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* captureBPtr = captureB.get();
  auto aggregatorB = makeAggregator(node(), std::move(captureB));
  processBatch(*aggregatorB, appendOnlyRecord({1}, {10}));
  captureBPtr->clear();
  processBatch(*aggregatorB, recordWithKinds({1}, {10}, {RowKind::DELETE}));
  ASSERT_EQ(captureBPtr->records().size(), 1);
  assertRowKinds(recordAt(*captureBPtr, 0), {RowKind::DELETE});
  captureBPtr->clear();
  processBatch(*aggregatorB, recordWithKinds({1}, {10}, {RowKind::DELETE}));
  EXPECT_TRUE(captureBPtr->records().empty());
  processBatch(*aggregatorB, recordWithKinds({1}, {20}, {RowKind::INSERT}));
  ASSERT_EQ(captureBPtr->records().size(), 1);
  auto recordB = recordAt(*captureBPtr, 0);
  assertRowKinds(recordB, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({20}), recordB->record()->childAt(1));
}

// An exhausted DOUBLE sum starts from an empty accumulator: retracting the
// only row, +Infinity, and inserting 20 in one batch gives 20, as it does in
// two batches. Retracting into the old accumulator instead leaves
// +Infinity - +Infinity, which is NaN.
TEST_F(GroupAggregatorTest, testExhaustedDoubleSumStartsFresh) {
  const double kInfinity = std::numeric_limits<double>::infinity();
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {retractableSumDoubleOfC()},
          ROW({"k", "sum"}, {BIGINT(), DOUBLE()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true,
          ROW({"k", "c"}, {BIGINT(), DOUBLE()})),
      std::move(capture));

  processBatch(*aggregator, appendOnlyDoubleRecord({1}, {kInfinity}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  capturePtr->clear();

  processBatch(
      *aggregator,
      doubleRecordWithKinds(
          {1, 1}, {kInfinity, 20.0}, {RowKind::DELETE, RowKind::INSERT}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      doubles({kInfinity, 20.0}), record->record()->childAt(1));
}

// An insert that precedes a retraction of the same key in one batch keeps
// its place: the key's rows follow the arrival order, not a "retractions
// first" shortcut. With 1e16 in the state, +U 1 followed by -U 1e16 leaves 0
// (1e16 + 1 rounds back to 1e16); retracting first would leave 1.
TEST_F(GroupAggregatorTest, testInsertThenRetractKeepsArrivalOrder) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {retractableSumDoubleOfC()},
          ROW({"k", "sum"}, {BIGINT(), DOUBLE()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true,
          ROW({"k", "c"}, {BIGINT(), DOUBLE()})),
      std::move(capture));

  processBatch(*aggregator, appendOnlyDoubleRecord({1}, {1e16}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  capturePtr->clear();

  processBatch(
      *aggregator,
      doubleRecordWithKinds(
          {1, 1},
          {1.0, 1e16},
          {RowKind::UPDATE_AFTER, RowKind::UPDATE_BEFORE}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      doubles({1e16, 0.0}), record->record()->childAt(1));
}

// Rows of different keys interleave in one batch, each key with its own
// arrival order. Key 1 retracts before it accumulates and ends at 1; key 2
// accumulates, retracts and accumulates again, and ends at 3 (1e16 + 1
// rounds back to 1e16). Retracting first for key 2 would end at 4.
TEST_F(GroupAggregatorTest, testRoundsKeepEachKeysOrderAcrossKeys) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {retractableSumDoubleOfC()},
          ROW({"k", "sum"}, {BIGINT(), DOUBLE()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true,
          ROW({"k", "c"}, {BIGINT(), DOUBLE()})),
      std::move(capture));

  processBatch(*aggregator, appendOnlyDoubleRecord({1, 2}, {1e16, 1e16}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  capturePtr->clear();

  processBatch(
      *aggregator,
      doubleRecordWithKinds(
          {1, 2, 1, 2, 2},
          {1e16, 1.0, 1.0, 1e16, 3.0},
          {RowKind::UPDATE_BEFORE,
           RowKind::UPDATE_AFTER,
           RowKind::UPDATE_AFTER,
           RowKind::UPDATE_BEFORE,
           RowKind::UPDATE_AFTER}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(
      record,
      {RowKind::UPDATE_BEFORE,
       RowKind::UPDATE_AFTER,
       RowKind::UPDATE_BEFORE,
       RowKind::UPDATE_AFTER});
  facebook::velox::test::assertEqualVectors(
      bigints({1, 1, 2, 2}), record->record()->childAt(0));
  facebook::velox::test::assertEqualVectors(
      doubles({1e16, 1.0, 1e16, 3.0}), record->record()->childAt(1));
}

// A fresh key whose batch inserts and then retracts past zero keeps no
// state: the insert is exhausted by the first retraction, the second one is
// dropped, nothing is emitted, and the next batch starts a new key.
TEST_F(GroupAggregatorTest, testNewKeyRetractPastZeroDropsExtras) {
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {countOfC()},
          ROW({"k", "cnt"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  processBatch(
      *aggregator,
      recordWithKinds(
          {1, 1, 1},
          {10, 10, 10},
          {RowKind::INSERT, RowKind::DELETE, RowKind::DELETE}));
  EXPECT_TRUE(capturePtr->records().empty());

  processBatch(*aggregator, appendOnlyRecord({1}, {7}));
  ASSERT_EQ(capturePtr->records().size(), 1);
  auto record = recordAt(*capturePtr, 0);
  assertRowKinds(record, {RowKind::INSERT});
  facebook::velox::test::assertEqualVectors(
      bigints({1}), record->record()->childAt(1));
}

// A mixed batch costs a number of aggregate calls that does not grow with
// the number of keys: one accumulation call and one retraction call per
// round. Sixty-four keys of two rows each, updated in one batch by -U and
// +U rows interleaved with the other keys, take two calls; an
// accumulation-only batch on a retracting plan takes one.
TEST_F(GroupAggregatorTest, testMixedBatchCostsFewAggregateCalls) {
  constexpr int64_t kNumKeys = 64;
  auto capture =
      std::make_unique<CaptureTarget>(driverCtx_.get(), nextNodeId());
  auto* capturePtr = capture.get();
  auto aggregator = makeAggregator(
      makeNode(
          {retractableSumOfC()},
          ROW({"k", "sum"}, {BIGINT(), BIGINT()}),
          /*generateUpdateBefore=*/true,
          /*needRetraction=*/true),
      std::move(capture));

  // Two rows per key: a one-row retraction leaves each key live.
  std::vector<int64_t> keys;
  std::vector<int64_t> sums;
  for (int64_t k = 1; k <= kNumKeys; ++k) {
    keys.insert(keys.end(), {k, k});
    sums.insert(sums.end(), {10, 10});
  }
  processBatch(*aggregator, appendOnlyRecord(keys, sums));
  ASSERT_EQ(capturePtr->records().size(), 1);
  capturePtr->clear();

  // The update of every key, interleaved: one retraction call and one
  // accumulation call for the whole batch.
  std::vector<int64_t> updateKeys;
  std::vector<int64_t> updateValues;
  std::vector<RowKind> kinds;
  std::vector<int64_t> expectedSums;
  for (int64_t k = 1; k <= kNumKeys; ++k) {
    updateKeys.insert(updateKeys.end(), {k, k});
    updateValues.insert(updateValues.end(), {10, 20});
    kinds.insert(kinds.end(), {RowKind::UPDATE_BEFORE, RowKind::UPDATE_AFTER});
    expectedSums.insert(expectedSums.end(), {20, 30});
  }
  g_retractableSumRawInputCalls = 0;
  processBatch(*aggregator, recordWithKinds(updateKeys, updateValues, kinds));
  EXPECT_EQ(2, g_retractableSumRawInputCalls);
  ASSERT_EQ(capturePtr->records().size(), 1);
  facebook::velox::test::assertEqualVectors(
      bigints(expectedSums), recordAt(*capturePtr, 0)->record()->childAt(1));
  capturePtr->clear();

  // Accumulation rows only: one call for the whole batch.
  g_retractableSumRawInputCalls = 0;
  processBatch(*aggregator, appendOnlyRecord(keys, sums));
  EXPECT_EQ(1, g_retractableSumRawInputCalls);
  std::vector<int64_t> accumulatedSums;
  for (int64_t k = 1; k <= kNumKeys; ++k) {
    accumulatedSums.insert(accumulatedSums.end(), {30, 50});
  }
  facebook::velox::test::assertEqualVectors(
      bigints(accumulatedSums), recordAt(*capturePtr, 0)->record()->childAt(1));
}

} // namespace
} // namespace facebook::velox::stateful::test

int main(int argc, char* argv[]) {
  testing::InitGoogleTest(&argc, argv);
  folly::Init init(&argc, &argv, false);
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  return RUN_ALL_TESTS();
}
