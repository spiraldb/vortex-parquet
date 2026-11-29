// SPDX-License-Identifier: Apache-2.0

//! Cached proof lookup is metadata-only. Execution may ask a standard aggregate kernel
//! for the weakest required Boolean bound, without recursively executing its input.

use vortex::array::aggregate_fn::AggregateFn;
use vortex::array::aggregate_fn::NumericalAggregateOpts;
use vortex::array::aggregate_fn::fns::max::Max;
use vortex::array::aggregate_fn::fns::min::Min;
use vortex::array::aggregate_fn::session::AggregateFnSessionExt;
use vortex::array::matcher::Matcher;
use vortex::array::stats::Precision;
use vortex::array::stats::Stat;
use vortex::array::stats::StatsProviderExt;

use super::*;

pub(super) struct CountReady;
impl Matcher for CountReady {
    type Match<'a> = usize;
    fn try_match(array: &ArrayRef) -> Option<usize> {
        if *array.dtype() != DType::Bool(Nullability::NonNullable) {
            return None;
        }
        if let Precision::Exact(count) = array.statistics().get_as::<usize>(Stat::Sum) {
            return Some(count);
        }
        if let Some(scalar) = array.as_constant() {
            return Some(if scalar.as_bool().value() == Some(true) {
                array.len()
            } else {
                0
            });
        }
        None
    }
}

pub(super) fn cached_bound(validity: &Validity, len: usize, minimum: bool) -> Option<bool> {
    if len == 0 {
        return Some(minimum);
    }
    match validity {
        Validity::NonNullable | Validity::AllValid => Some(true),
        Validity::AllInvalid => Some(false),
        Validity::Array(a) => {
            let stat = if minimum { Stat::Min } else { Stat::Max };
            if let Precision::Exact(value) = a.statistics().get_as::<bool>(stat) {
                return Some(value);
            }
            CountReady::try_match(a).map(|n| if minimum { n == len } else { n != 0 })
        }
    }
}

pub(super) fn prepare_bound(
    validity: &Validity,
    len: usize,
    minimum: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<bool>> {
    if let Some(value) = cached_bound(validity, len, minimum) {
        return Ok(Some(value));
    }
    let Validity::Array(a) = validity else {
        unreachable!()
    };
    if *a.dtype() != DType::Bool(Nullability::NonNullable) {
        return Ok(None);
    }
    let function = if minimum {
        AggregateFn::new(Min, NumericalAggregateOpts::default()).erased()
    } else {
        AggregateFn::new(Max, NumericalAggregateOpts::default()).erased()
    };
    let value = if a.slots().iter().all(Option::is_none)
        && let Some(kernel) = ctx
            .session()
            .aggregate_fns()
            .find_aggregate_kernel(a.encoding_id(), function.id())
        && let Some(result) = kernel.aggregate(&function, a, ctx)?
    {
        result.as_bool().value()
    } else if let Some(bits) = a.as_opt::<Bool>() {
        let view = bits.bit_buffer_view();
        let chunks = view.chunks();
        let mut remaining = len;
        let mut found = false;
        for word in chunks.iter_padded() {
            if remaining == 0 {
                break;
            }
            let n = remaining.min(64);
            let mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
            if (if minimum { !word } else { word }) & mask != 0 {
                found = true;
                break;
            }
            remaining -= n;
        }
        Some(if minimum { !found } else { found })
    } else {
        None
    };
    if let Some(value) = value {
        a.statistics().set(
            if minimum { Stat::Min } else { Stat::Max },
            Precision::exact(value),
        );
    }
    Ok(value)
}
