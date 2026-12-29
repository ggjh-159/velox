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
#pragma once

#include <memory>

#include "velox/exec/Aggregate.h"

namespace facebook::velox::stateful {

/// Returns the intermediate type used by the stateful DISTINCT decorator:
/// ROW(counts MAP(inputType, BIGINT), nullCount BIGINT, inner intermediate).
TypePtr distinctIntermediateType(
    const TypePtr& inputType,
    const TypePtr& innerIntermediateType);

/// Decorates a single-input aggregate with signed per-value multiplicities.
/// Only active-membership transitions are forwarded to the inner aggregate.
/// Intermediate input is accepted only for a freshly initialized destination.
std::unique_ptr<exec::Aggregate> createDistinctAggregate(
    std::unique_ptr<exec::Aggregate> inner,
    const TypePtr& inputType,
    const TypePtr& innerIntermediateType,
    bool needRetraction);

} // namespace facebook::velox::stateful
