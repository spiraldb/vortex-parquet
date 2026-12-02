// SPDX-License-Identifier: Apache-2.0

//! Parquet statistics translated into Vortex's generic falsification predicates.
//!
//! Trusted bounds can directly disprove simple comparisons in totally ordered scalar domains.
//! Other expressions use the aggregate properties requested by [`BoundExpression::falsify`],
//! leaving unsupported expressions, dynamic values, and floating-point semantics to Vortex.

use std::cmp::Ordering;
use std::sync::Arc;

use parquet::data_type::ByteArray;
use parquet::data_type::FixedLenByteArray;
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use parquet::file::statistics::Statistics;
use parquet::schema::types::ColumnDescriptor;
use vortex::aggregate_fn::AggregateFnRef;
use vortex::aggregate_fn::fns::all_non_null::AllNonNull;
use vortex::aggregate_fn::fns::all_null::AllNull;
use vortex::aggregate_fn::fns::max::Max;
use vortex::aggregate_fn::fns::min::Min;
use vortex::aggregate_fn::fns::null_count::NullCount;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::ConstantArray;
use vortex::array::builtins::ArrayBuiltins;
use vortex::buffer::ByteBuffer;
use vortex::dtype::DType;
use vortex::dtype::FieldName;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::dtype::extension::Matcher;
use vortex::error::VortexResult;
use vortex::expr::ArrayExprExt;
use vortex::expr::BoundExpression;
use vortex::expr::bound::lit;
use vortex::expr::lambda::row_count::contains_row_count;
use vortex::expr::lambda::row_count::substitute_row_count;
use vortex::expr::stats::bind::StatBinder;
use vortex::expr::stats::bind::bind_stats;
use vortex::extension::datetime::AnyTemporal;
use vortex::functions::between::Between;
use vortex::functions::dynamic_expression::DynamicExpression;
use vortex::functions::dynamic_expression::input_field_name;
use vortex::mask::Mask;
use vortex::scalar::DecimalValue;
use vortex::scalar::Scalar;
use vortex::scalar_fn::builtin::boolean::Boolean;
use vortex::scalar_fn::builtin::compare::Compare;
use vortex::scalar_fn::builtin::get_item::GetItem;
use vortex::scalar_fn::builtin::literal::Literal;
use vortex::scalar_fn::builtin::operators::BooleanOperator;
use vortex::scalar_fn::builtin::operators::CompareOperator;
use vortex::scalar_fn::builtin::pack::Pack;
use vortex::session::VortexSession;

mod prepared;
pub(crate) use prepared::PreparedProof;
pub(crate) use prepared::ReaderProofs;

/// Footer or page statistics over one flat physical Parquet column.
pub(crate) struct ParquetStats<'a> {
    pub(crate) dtype: &'a DType,
    pub(crate) statistics: &'a Statistics,
    pub(crate) row_count: u64,
    /// Whether the min/max bytes use an ordering compatible with `dtype`.
    ///
    /// Null counts remain useful when this is false. Older Parquet files wrote min/max using the
    /// deprecated fields, whose ordering is undefined for byte arrays and unsigned values; binding
    /// those bounds can prune rows that actually match.
    pub(crate) min_max_safe: bool,
}

impl StatBinder for ParquetStats<'_> {
    fn bind_aggregate(
        &self,
        input: &BoundExpression,
        aggregate_fn: &AggregateFnRef,
        _stat_dtype: &DType,
    ) -> VortexResult<Option<BoundExpression>> {
        if !input.is_root() {
            return Ok(None);
        }

        if aggregate_fn.is::<NullCount>() {
            return Ok(self.statistics.null_count_opt().map(lit));
        }
        if aggregate_fn.is::<AllNull>() {
            return Ok(self
                .statistics
                .null_count_opt()
                .map(|count| lit(count == self.row_count)));
        }
        if aggregate_fn.is::<AllNonNull>() {
            return Ok(self
                .statistics
                .null_count_opt()
                .map(|count| lit(count == 0)));
        }
        if aggregate_fn.is::<Min>() {
            return Ok(self
                .min_max_safe
                .then(|| stat_scalar(self.statistics, self.dtype, Bound::Min))
                .flatten()
                .map(lit));
        }
        if aggregate_fn.is::<Max>() {
            return Ok(self
                .min_max_safe
                .then(|| stat_scalar(self.statistics, self.dtype, Bound::Max))
                .flatten()
                .map(lit));
        }

        Ok(None)
    }
}

/// Returns whether Parquet's statistics prove `expr` false for this entire statistics scope.
#[cfg(test)]
pub(crate) fn can_prune(
    expr: &BoundExpression,
    stats: &ParquetStats<'_>,
    session: &VortexSession,
) -> VortexResult<bool> {
    PruningPredicate::new(expr, session).can_prune(stats)
}

/// A proof structure used across pages; query readers can share its prepared template.
///
/// Only the expression-to-proof rewrite is reused. Each page binds its own statistics, and dynamic
/// proof nodes still consult their source generation when executed. Keeping the proof alive also
/// preserves those nodes' generation/scope caches instead of rebuilding them for every page.
/// This object never caches a pruning result. Reader-owned templates outlive individual passes.
pub(crate) struct PruningPredicate<'a> {
    expr: &'a BoundExpression,
    session: &'a VortexSession,
    predicate: Arc<PreparedProof>,
    attempted_generic: bool,
}

impl<'a> PruningPredicate<'a> {
    #[cfg(test)]
    pub(crate) fn new(expr: &'a BoundExpression, session: &'a VortexSession) -> Self {
        Self {
            expr,
            session,
            predicate: Arc::new(PreparedProof::new(expr.clone())),
            attempted_generic: false,
        }
    }

    pub(crate) fn shared(
        expr: &'a BoundExpression,
        session: &'a VortexSession,
        predicate: Arc<PreparedProof>,
    ) -> Self {
        Self {
            expr,
            session,
            predicate,
            attempted_generic: false,
        }
    }

    pub(crate) fn can_prune(&mut self, stats: &ParquetStats<'_>) -> VortexResult<bool> {
        // Once generic pruning is needed, its retained dynamic proof already refreshes the
        // source. Avoid reading and optimizing that same dynamic predicate again for every page.
        let direct = if !self.attempted_generic {
            direct_predicate_prunes(self.expr, stats, &StatsInput::Root)?
        } else {
            direct_comparison_prunes(self.expr, stats, &StatsInput::Root)
                .or_else(|| direct_between_prunes(self.expr, stats, &StatsInput::Root))
        };
        if let Some(prunes) = direct {
            return Ok(prunes);
        }
        let predicate = self.predicate.get(self.session)?;
        self.attempted_generic = true;
        let Some(predicate) = predicate else {
            return Ok(false);
        };
        let predicate = bind_stats(predicate.clone(), stats)?;
        let input = ConstantArray::new(Scalar::null(stats.dtype.as_nullable()), 1).into_array();
        let mut applied = input.apply_bound(&predicate)?;
        if contains_row_count(&applied) {
            let count = ConstantArray::new(stats.row_count, 1).into_array();
            applied = substitute_row_count(applied, &count)?;
        }
        let mut ctx = self.session.create_execution_ctx();
        let mask = applied.fill_null(false)?.execute::<Mask>(&mut ctx)?;
        Ok(mask.value(0))
    }
}

/// The same physical column, either at the reader root or in a unary dynamic source's scope.
enum StatsInput {
    Root,
    Dynamic(FieldName),
}

impl StatsInput {
    fn matches(&self, mut expr: &BoundExpression) -> bool {
        // CF's dynamic scope adapter packs named fields around the unary input. Follow just
        // these field projections, borrowing the original nodes instead of optimizing the
        // entire current predicate (which can also contain large opaque callback subtrees).
        while let Some(field) = expr.as_opt::<GetItem>() {
            let packed = expr.child(0);
            let Some(pack) = packed.as_opt::<Pack>() else {
                break;
            };
            if pack.nullability.is_nullable() {
                return false;
            }
            let Some(index) = pack.names.find(field) else {
                return false;
            };
            expr = packed.child(index);
        }
        match self {
            Self::Root => expr.is_root(),
            Self::Dynamic(name) => {
                expr.as_opt::<GetItem>().is_some_and(|field| field == name)
                    && expr.child(0).is_root()
            }
        }
    }
}

/// Prove simple bounds before asking the generic rewrite cache. A disjoint conjunct is already
/// sufficient even when its siblings are opaque callbacks. Unknown branches retain generic
/// pruning, and dynamic sources are read here at execution time, never when a future is built.
fn direct_predicate_prunes(
    expr: &BoundExpression,
    stats: &ParquetStats<'_>,
    input: &StatsInput,
) -> VortexResult<Option<bool>> {
    if let Some(prunes) = direct_comparison_prunes(expr, stats, input) {
        return Ok(Some(prunes));
    }
    if let Some(prunes) = direct_between_prunes(expr, stats, input) {
        return Ok(Some(prunes));
    }
    if let Some(operator) = expr.as_opt::<Boolean>() {
        let lhs = direct_predicate_prunes(expr.child(0), stats, input)?;
        if *operator == BooleanOperator::And && lhs == Some(true) {
            return Ok(Some(true));
        }
        let rhs = direct_predicate_prunes(expr.child(1), stats, input)?;
        return Ok(match (operator, lhs, rhs) {
            (BooleanOperator::And, _, Some(true)) => Some(true),
            (BooleanOperator::And, Some(lhs), Some(rhs)) => Some(lhs || rhs),
            (BooleanOperator::Or, Some(lhs), Some(rhs)) => Some(lhs && rhs),
            _ => None,
        });
    }
    if let Some(options) = expr.as_opt::<DynamicExpression>()
        && matches!(input, StatsInput::Root)
        && expr.children().len() == 1
        && expr.child(0).is_root()
    {
        let name = input_field_name(0);
        let scope = DType::struct_(
            [(name.clone(), stats.dtype.clone())],
            Nullability::NonNullable,
        );
        let current = options.current(&scope)?;
        return direct_predicate_prunes(&current, stats, &StatsInput::Dynamic(name));
    }
    Ok(None)
}

/// Evaluate the bounds proof for supported root/literal comparisons without building a generic
/// stats expression. Those rewrites repeat these same endpoint comparisons, including when the
/// bounds cannot disprove the predicate. Null rows cannot satisfy these comparisons either.
/// Temporal values use their integer storage order after checking that units and timezone match.
/// Floats, other extensions and other expressions keep the generic rewrite path.
fn direct_comparison_prunes(
    expr: &BoundExpression,
    stats: &ParquetStats<'_>,
    input: &StatsInput,
) -> Option<bool> {
    if !stats.min_max_safe
        || !match stats.dtype {
            DType::Primitive(ptype, _) => ptype.is_int(),
            DType::Bool(_) | DType::Utf8(_) | DType::Binary(_) | DType::Decimal(..) => true,
            DType::Extension(ext) => AnyTemporal::try_match(ext).is_some(),
            _ => false,
        }
    {
        return None;
    }
    let operator = expr.as_opt::<Compare>()?.operator();
    let (operator, value) = if input.matches(expr.child(0)) {
        (operator, expr.child(1).as_opt::<Literal>()?)
    } else if input.matches(expr.child(1)) {
        (operator.swap(), expr.child(0).as_opt::<Literal>()?)
    } else {
        return None;
    };
    if value.is_null() || !value.dtype().eq_ignore_nullability(stats.dtype) {
        return None;
    }
    let minimum = || min_scalar(stats.statistics, stats.dtype)?.partial_cmp(value);
    let maximum = || max_scalar(stats.statistics, stats.dtype)?.partial_cmp(value);
    Some(match operator {
        CompareOperator::Eq => {
            minimum() == Some(Ordering::Greater) || maximum() == Some(Ordering::Less)
        }
        CompareOperator::NotEq => {
            minimum() == Some(Ordering::Equal) && maximum() == Some(Ordering::Equal)
        }
        CompareOperator::Lt => minimum().is_some_and(|order| order != Ordering::Less),
        CompareOperator::Lte => minimum() == Some(Ordering::Greater),
        CompareOperator::Gt => maximum().is_some_and(|order| order != Ordering::Greater),
        CompareOperator::Gte => maximum() == Some(Ordering::Less),
    })
}

/// Check a root/literal interval directly, preserving the generic path for Boolean expressions.
#[inline(never)]
fn direct_between_prunes(
    expr: &BoundExpression,
    stats: &ParquetStats<'_>,
    input: &StatsInput,
) -> Option<bool> {
    if !stats.min_max_safe
        || !match stats.dtype {
            DType::Primitive(ptype, _) => ptype.is_int(),
            DType::Bool(_) | DType::Utf8(_) | DType::Binary(_) | DType::Decimal(..) => true,
            DType::Extension(ext) => AnyTemporal::try_match(ext).is_some(),
            _ => false,
        }
    {
        return None;
    }
    if let Some(options) = expr.as_opt::<Between>() {
        if !input.matches(expr.child(0)) {
            return None;
        }
        let lower = expr.child(1).as_opt::<Literal>()?;
        let upper = expr.child(2).as_opt::<Literal>()?;
        if lower.is_null()
            || upper.is_null()
            || !lower.dtype().eq_ignore_nullability(stats.dtype)
            || !upper.dtype().eq_ignore_nullability(stats.dtype)
        {
            return None;
        }
        let below = max_scalar(stats.statistics, stats.dtype)?.partial_cmp(lower);
        let above = min_scalar(stats.statistics, stats.dtype)?.partial_cmp(upper);
        return Some(
            below == Some(Ordering::Less)
                || (options.lower_strict.is_strict() && below == Some(Ordering::Equal))
                || above == Some(Ordering::Greater)
                || (options.upper_strict.is_strict() && above == Some(Ordering::Equal)),
        );
    }
    None
}

#[derive(Clone, Copy)]
enum Bound {
    Min,
    Max,
}

/// Decodes a footer minimum into the declared logical dtype.
pub(crate) fn min_scalar(statistics: &Statistics, dtype: &DType) -> Option<Scalar> {
    stat_scalar(statistics, dtype, Bound::Min)
}

/// Decodes a footer maximum into the declared logical dtype.
pub(crate) fn max_scalar(statistics: &Statistics, dtype: &DType) -> Option<Scalar> {
    stat_scalar(statistics, dtype, Bound::Max)
}

fn stat_scalar(statistics: &Statistics, dtype: &DType, bound: Bound) -> Option<Scalar> {
    // Parquet's float statistics do not provide the all-non-NaN proof that Vortex's comparison
    // rewrites require, so binding their bounds cannot by itself cause unsafe pruning. They remain
    // useful once a writer supplies the additional proof through another statistics source.
    let nullability = Nullability::Nullable;
    if let DType::Decimal(decimal_dtype, _) = dtype {
        return match statistics {
            Statistics::Int32(values) => selected(values.min_opt(), values.max_opt(), bound)
                .copied()
                .map(|value| {
                    Scalar::decimal(DecimalValue::I32(value), *decimal_dtype, nullability)
                }),
            Statistics::Int64(values) => selected(values.min_opt(), values.max_opt(), bound)
                .copied()
                .map(|value| {
                    Scalar::decimal(DecimalValue::I64(value), *decimal_dtype, nullability)
                }),
            _ => None,
        };
    }
    let physical = match statistics {
        Statistics::Boolean(values) => selected(values.min_opt(), values.max_opt(), bound)
            .copied()
            .map(|value| Scalar::bool(value, nullability)),
        Statistics::Int32(values) => selected(values.min_opt(), values.max_opt(), bound)
            .copied()
            .map(|value| Scalar::primitive(value, nullability)),
        Statistics::Int64(values) => selected(values.min_opt(), values.max_opt(), bound)
            .copied()
            .map(|value| Scalar::primitive(value, nullability)),
        Statistics::Float(values) => selected(values.min_opt(), values.max_opt(), bound)
            .copied()
            .map(|value| Scalar::primitive(value, nullability)),
        Statistics::Double(values) => selected(values.min_opt(), values.max_opt(), bound)
            .copied()
            .map(|value| Scalar::primitive(value, nullability)),
        Statistics::ByteArray(values) => {
            let bytes = selected(values.min_opt(), values.max_opt(), bound)
                .map(|value| ByteBuffer::copy_from(value.data()));
            match dtype {
                DType::Utf8(_) => bytes.and_then(|bytes| Scalar::try_utf8(bytes, nullability).ok()),
                DType::Binary(_) => bytes.map(|bytes| Scalar::binary(bytes, nullability)),
                _ => None,
            }
        }
        Statistics::Int96(_) | Statistics::FixedLenByteArray(_) => None,
    }?;

    // Statistics are decoded according to the Parquet physical type. The expression being
    // falsified is typed according to the Arrow/Vortex logical schema, which may narrow INT32 to
    // i8/i16 or wrap INT32/INT64 in a temporal extension. Bind a scalar of that declared dtype; a
    // physical scalar in its place either prevents pruning or, worse, gives the optimizer bounds in
    // a different comparison domain. A malformed out-of-range bound disables pruning rather than
    // turning metadata into a scan failure.
    match dtype {
        DType::Primitive(PType::U32, _) if physical.dtype().as_ptype() == PType::I32 => physical
            .primitive_reinterpret_cast(PType::U32)
            .and_then(|value| value.cast(dtype))
            .ok(),
        DType::Primitive(PType::U64, _) if physical.dtype().as_ptype() == PType::I64 => physical
            .primitive_reinterpret_cast(PType::U64)
            .and_then(|value| value.cast(dtype))
            .ok(),
        DType::Extension(ext) => {
            Scalar::try_extension_ref(ext.clone(), physical.cast(ext.storage_dtype()).ok()?).ok()
        }
        _ => physical.cast(dtype).ok(),
    }
}

fn selected<'a, T>(min: Option<&'a T>, max: Option<&'a T>, bound: Bound) -> Option<&'a T> {
    match bound {
        Bound::Min => min,
        Bound::Max => max,
    }
}

/// Builds typed statistics for one decoded parquet-rs column-index entry.
///
/// parquet-rs uses its own compact-Thrift decoder for column indexes (not the generated `thrift`
/// crate protocol used by older APIs), so pruning consumes its typed metadata directly. Besides
/// avoiding a second conversion, this handles compact boolean-list encodings that the generated
/// protocol rejects as malformed.
pub(crate) fn page_index_statistics(
    index: &ColumnIndexMetaData,
    page: usize,
    null_count: Option<u64>,
) -> Option<Statistics> {
    Some(match index {
        ColumnIndexMetaData::NONE => return None,
        ColumnIndexMetaData::BOOLEAN(index) => Statistics::new(
            index.min_value(page).copied(),
            index.max_value(page).copied(),
            None,
            null_count,
            false,
        ),
        ColumnIndexMetaData::INT32(index) => Statistics::new(
            index.min_value(page).copied(),
            index.max_value(page).copied(),
            None,
            null_count,
            false,
        ),
        ColumnIndexMetaData::INT64(index) => Statistics::new(
            index.min_value(page).copied(),
            index.max_value(page).copied(),
            None,
            null_count,
            false,
        ),
        ColumnIndexMetaData::INT96(index) => Statistics::new(
            index.min_value(page).copied(),
            index.max_value(page).copied(),
            None,
            null_count,
            false,
        ),
        ColumnIndexMetaData::FLOAT(index) => Statistics::new(
            index.min_value(page).copied(),
            index.max_value(page).copied(),
            None,
            null_count,
            false,
        ),
        ColumnIndexMetaData::DOUBLE(index) => Statistics::new(
            index.min_value(page).copied(),
            index.max_value(page).copied(),
            None,
            null_count,
            false,
        ),
        ColumnIndexMetaData::BYTE_ARRAY(index) => Statistics::new(
            index
                .min_value(page)
                .map(|value| ByteArray::from(value.to_vec())),
            index
                .max_value(page)
                .map(|value| ByteArray::from(value.to_vec())),
            None,
            null_count,
            false,
        ),
        ColumnIndexMetaData::FIXED_LEN_BYTE_ARRAY(index) => Statistics::new(
            index
                .min_value(page)
                .map(|value| FixedLenByteArray::from(value.to_vec())),
            index
                .max_value(page)
                .map(|value| FixedLenByteArray::from(value.to_vec())),
            None,
            null_count,
            false,
        ),
    })
}

/// Whether a column chunk's `min`/`max` may be trusted as bounds in the column's **logical** domain.
///
/// # Why the obvious check is not enough
///
/// Parquet's pre-2.0 `min`/`max` fields were written using the *signed* comparison order of the
/// physical type. arrow-rs exposes `is_min_max_backwards_compatible()` for this, and the natural
/// reading — "deprecated bounds are fine when they are backwards compatible" — is what both callers
/// used. It is wrong for unsigned logical types.
///
/// For a `UINT32` column holding the values `2^31` and `0`, the deprecated bounds decode in *signed*
/// order, so the logical bounds come back as `min = 2^31, max = 0` — inverted. A predicate `x = 0`
/// then falls outside `[min, max]` and the page is pruned, **discarding a row that matched**. No
/// error is raised and the query simply returns the wrong answer.
///
/// That is the one direction of pruning error that is never acceptable: under-pruning costs time,
/// over-pruning costs correctness. So deprecated bounds are additionally required to come from a
/// column whose schema sort order is signed, which is exactly the domain they were written in.
///
/// Centralised because it was duplicated at the two footer-statistics call sites, and a rule that
/// decides what may be skipped must not be able to disagree with itself.
pub(crate) fn min_max_trustworthy(statistics: &Statistics, descriptor: &ColumnDescriptor) -> bool {
    !statistics.is_min_max_deprecated()
        || (statistics.is_min_max_backwards_compatible() && descriptor.sort_order().is_signed())
}

#[cfg(test)]
mod tests {
    use std::fmt;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering as AtomicOrdering;

    use arrow_array::ArrayRef;
    use arrow_array::RecordBatch;
    use arrow_array::StringArray;
    use bytes::Bytes;
    use parquet::arrow::ArrowWriter;
    use parquet::basic::LogicalType;
    use parquet::basic::Type as PhysicalType;
    use parquet::file::properties::WriterProperties;
    use parquet::file::reader::FileReader;
    use parquet::file::serialized_reader::ReadOptionsBuilder;
    use parquet::file::serialized_reader::SerializedFileReader;
    use parquet::file::statistics::ValueStatistics;
    use parquet::schema::types::ColumnPath;
    use parquet::schema::types::Type as SchemaType;
    use vortex::VortexSessionDefault;
    use vortex::dtype::DecimalDType;
    use vortex::error::VortexResult;
    use vortex::expr::Expression;
    use vortex::expr::and;
    use vortex::expr::between;
    use vortex::expr::dynamic_expression;
    use vortex::expr::eq;
    use vortex::expr::get_item;
    use vortex::expr::gt;
    use vortex::expr::gt_eq;
    use vortex::expr::is_not_null;
    use vortex::expr::is_null;
    use vortex::expr::lit;
    use vortex::expr::lt;
    use vortex::expr::lt_eq;
    use vortex::expr::not_eq;
    use vortex::expr::or;
    use vortex::expr::pack;
    use vortex::expr::root;
    use vortex::expr::stats::StatsSessionExt;
    use vortex::expr::stats::rewrite::StatsRewriteRule;
    use vortex::extension::datetime::Date;
    use vortex::extension::datetime::Time;
    use vortex::extension::datetime::TimeUnit;
    use vortex::extension::datetime::Timestamp;
    use vortex::functions::between::BetweenOptions;
    use vortex::functions::between::StrictComparison;
    use vortex::functions::dynamic_expression::DynamicExpressionSource;
    use vortex::functions::dynamic_expression::input_field_name;
    use vortex::scalar_fn::ScalarFnId;
    use vortex::scalar_fn::ScalarFnVTable;

    use super::*;

    #[derive(Debug)]
    struct Threshold {
        value: AtomicUsize,
        with_null: bool,
    }

    impl fmt::Display for Threshold {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("pruning-test-threshold")
        }
    }

    impl DynamicExpressionSource for Threshold {
        fn generation(&self) -> u64 {
            self.value.load(AtomicOrdering::SeqCst) as u64
        }

        fn current(&self, scope: &DType) -> VortexResult<BoundExpression> {
            let input = get_item(
                "physical",
                pack(
                    [("physical", get_item(input_field_name(0), root()))],
                    Nullability::NonNullable,
                ),
            );
            let expr = lt(
                input.clone(),
                lit(i64::try_from(self.value.load(AtomicOrdering::SeqCst))?),
            );
            if self.with_null {
                or(expr, is_null(input)).bind(scope)
            } else {
                expr.bind(scope)
            }
        }
    }

    #[derive(Debug)]
    struct CountComparisonProofs(Arc<AtomicUsize>);

    impl StatsRewriteRule for CountComparisonProofs {
        fn scalar_fn_id(&self) -> ScalarFnId {
            Compare.id()
        }

        fn is_cacheable(&self) -> bool {
            false
        }

        fn falsify(
            &self,
            _expr: &BoundExpression,
            _session: &VortexSession,
        ) -> VortexResult<Option<BoundExpression>> {
            self.0.fetch_add(1, AtomicOrdering::SeqCst);
            Ok(None)
        }
    }

    #[test]
    fn sharing_a_ready_template_preserves_the_first_cheap_check_of_each_pass() -> VortexResult<()> {
        let session = VortexSession::default();
        let rewrites = Arc::new(AtomicUsize::new(0));
        session
            .stats()
            .register_rewrite(CountComparisonProofs(Arc::clone(&rewrites)));
        let source = Arc::new(Threshold {
            value: AtomicUsize::new(5),
            with_null: false,
        });
        let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
        let expr = dynamic_expression(source as Arc<dyn DynamicExpressionSource>, [root()])
            .bind(&dtype)?;
        let owner = ReaderProofs::default();
        let shared = owner.get(&expr, &session);
        // Another row group already requested the generic template. The next pass should still
        // have its normal first chance at the direct comparison, without compiling its body.
        assert!(shared.get(&session)?.is_some());
        assert_eq!(rewrites.load(AtomicOrdering::SeqCst), 0);
        let mut pass = PruningPredicate::shared(&expr, &session, shared);
        let high = Statistics::int64(Some(7), Some(9), None, Some(0), false);
        assert!(pass.can_prune(&ParquetStats {
            dtype: &dtype,
            statistics: &high,
            row_count: 3,
            min_max_safe: true
        })?);
        assert_eq!(rewrites.load(AtomicOrdering::SeqCst), 0);
        Ok(())
    }

    #[test]
    fn independent_readers_prepare_one_shared_proof_under_concurrency() -> VortexResult<()> {
        use std::sync::Barrier;
        use std::thread;

        let session = VortexSession::default();
        let rewrites = Arc::new(AtomicUsize::new(0));
        session
            .stats()
            .register_rewrite(CountComparisonProofs(Arc::clone(&rewrites)));
        let barrier = Arc::new(Barrier::new(16));
        let results = thread::scope(|scope| {
            let workers = (0..16)
                .map(|_| {
                    let session = session.clone();
                    let barrier = Arc::clone(&barrier);
                    scope.spawn(move || -> VortexResult<_> {
                        let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
                        // Each file binds its own tree: sharing must not require equal Arc addresses.
                        let expr = lt(root(), lit(5i64)).bind(&dtype)?;
                        let owner = ReaderProofs::default();
                        barrier.wait();
                        let proof = owner.get(&expr, &session);
                        proof.get(&session)?;
                        Ok((owner, proof))
                    })
                })
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .map(|worker| worker.join().unwrap())
                .collect::<VortexResult<Vec<_>>>()
        })?;
        assert_eq!(rewrites.load(AtomicOrdering::SeqCst), 1);
        assert!(
            results
                .iter()
                .all(|(_, proof)| Arc::ptr_eq(proof, &results[0].1))
        );

        let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
        let expr = lt(root(), lit(5i64)).bind(&dtype)?;
        let owner = ReaderProofs::default();
        assert!(!Arc::ptr_eq(&owner.get(&expr, &session), &results[0].1));
        Ok(())
    }

    #[test]
    fn shared_proof_rebinds_pages_and_refreshes_each_dynamic_generation() -> VortexResult<()> {
        let session = VortexSession::default();
        let rewrites = Arc::new(AtomicUsize::new(0));
        session
            .stats()
            .register_rewrite(CountComparisonProofs(Arc::clone(&rewrites)));
        let threshold = Arc::new(Threshold {
            value: AtomicUsize::new(5),
            with_null: true,
        });
        let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
        let bind = || {
            dynamic_expression(
                Arc::clone(&threshold) as Arc<dyn DynamicExpressionSource>,
                [root()],
            )
            .bind(&dtype)
        };
        let expr1 = bind()?;
        let expr2 = bind()?;
        let owner1 = ReaderProofs::default();
        let owner2 = ReaderProofs::default();
        let first = owner1.get(&expr1, &session);
        let second = owner2.get(&expr2, &session);
        assert!(Arc::ptr_eq(&first, &second));
        let mut a = PruningPredicate::shared(&expr1, &session, first);
        let mut b = PruningPredicate::shared(&expr2, &session, second);
        let low = Statistics::int64(Some(1), Some(3), None, Some(0), false);
        let high = Statistics::int64(Some(7), Some(9), None, Some(0), false);
        let stats = |statistics| ParquetStats {
            dtype: &dtype,
            statistics,
            row_count: 3,
            min_max_safe: true,
        };
        assert!(!a.can_prune(&stats(&low))?);
        assert!(b.can_prune(&stats(&high))?);
        assert_eq!(rewrites.load(AtomicOrdering::SeqCst), 1);
        threshold.value.store(10, AtomicOrdering::SeqCst);
        assert!(!b.can_prune(&stats(&high))?);
        assert!(!a.can_prune(&stats(&low))?);
        assert_eq!(rewrites.load(AtomicOrdering::SeqCst), 2);
        threshold.value.store(1, AtomicOrdering::SeqCst);
        assert!(a.can_prune(&stats(&low))?);
        assert!(b.can_prune(&stats(&high))?);
        assert_eq!(rewrites.load(AtomicOrdering::SeqCst), 3);
        Ok(())
    }

    #[test]
    fn session_lookup_does_not_retain_a_dropped_query_source() -> VortexResult<()> {
        let session = VortexSession::default();
        let source = Arc::new(Threshold {
            value: AtomicUsize::new(5),
            with_null: true,
        });
        let weak = Arc::downgrade(&source);
        {
            let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
            let expr = dynamic_expression(
                Arc::clone(&source) as Arc<dyn DynamicExpressionSource>,
                [root()],
            )
            .bind(&dtype)?;
            let owner = ReaderProofs::default();
            owner.get(&expr, &session).get(&session)?;
        }
        drop(source);
        assert!(weak.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn shared_reader_releases_completed_query_sources() -> VortexResult<()> {
        let session = VortexSession::default();
        let reader = ReaderProofs::new(false);
        let source = Arc::new(Threshold {
            value: AtomicUsize::new(5),
            with_null: true,
        });
        let weak = Arc::downgrade(&source);
        let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
        let expr = dynamic_expression(source as Arc<dyn DynamicExpressionSource>, [root()])
            .bind(&dtype)?;
        let first = reader.get(&expr, &session);
        let second = reader.get(&expr, &session);
        assert!(Arc::ptr_eq(&first, &second));
        first.get(&session)?;
        drop((expr, first, second));
        assert!(weak.upgrade().is_none());
        drop(reader);
        Ok(())
    }

    #[test]
    fn reused_page_proof_binds_each_page_and_follows_dynamic_generations() -> VortexResult<()> {
        let session = VortexSession::default();
        let rewrites = Arc::new(AtomicUsize::new(0));
        session
            .stats()
            .register_rewrite(CountComparisonProofs(Arc::clone(&rewrites)));
        let threshold = Arc::new(Threshold {
            value: AtomicUsize::new(5),
            with_null: true,
        });
        let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
        let expr = dynamic_expression(
            Arc::clone(&threshold) as Arc<dyn DynamicExpressionSource>,
            [root()],
        )
        .bind(&dtype)?;
        let mut predicate = PruningPredicate::new(&expr, &session);
        let low = Statistics::int64(Some(1), Some(3), None, Some(0), false);
        let high = Statistics::int64(Some(7), Some(9), None, Some(0), false);
        let scope = |statistics| ParquetStats {
            dtype: &dtype,
            statistics,
            row_count: 3,
            min_max_safe: true,
        };

        assert!(!predicate.can_prune(&scope(&low))?);
        assert!(predicate.can_prune(&scope(&high))?);
        assert!(predicate.can_prune(&scope(&high))?);
        assert_eq!(rewrites.load(AtomicOrdering::SeqCst), 1);

        // Loosening must revive the high page; tightening must then exclude the low one too.
        threshold.value.store(10, AtomicOrdering::SeqCst);
        assert!(!predicate.can_prune(&scope(&high))?);
        assert!(!predicate.can_prune(&scope(&low))?);
        assert_eq!(rewrites.load(AtomicOrdering::SeqCst), 2);
        threshold.value.store(1, AtomicOrdering::SeqCst);
        assert!(predicate.can_prune(&scope(&low))?);
        assert!(predicate.can_prune(&scope(&high))?);
        assert_eq!(rewrites.load(AtomicOrdering::SeqCst), 3);
        Ok(())
    }

    #[test]
    fn dynamic_bounds_precheck_avoids_generic_rewrites_and_keeps_unknown_disjuncts()
    -> VortexResult<()> {
        let session = VortexSession::default();
        let rewrites = Arc::new(AtomicUsize::new(0));
        session
            .stats()
            .register_rewrite(CountComparisonProofs(Arc::clone(&rewrites)));
        let threshold = Arc::new(Threshold {
            value: AtomicUsize::new(5),
            with_null: false,
        });
        let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
        let expr = dynamic_expression(
            Arc::clone(&threshold) as Arc<dyn DynamicExpressionSource>,
            [root()],
        )
        .bind(&dtype)?;
        let mut predicate = PruningPredicate::new(&expr, &session);
        let statistics = Statistics::int64(Some(7), Some(9), None, Some(0), false);
        let stats = ParquetStats {
            dtype: &dtype,
            statistics: &statistics,
            row_count: 3,
            min_max_safe: true,
        };
        assert!(predicate.can_prune(&stats)?);
        threshold.value.store(10, AtomicOrdering::SeqCst);
        assert!(!predicate.can_prune(&stats)?);
        threshold.value.store(1, AtomicOrdering::SeqCst);
        assert!(predicate.can_prune(&stats)?);
        assert_eq!(rewrites.load(AtomicOrdering::SeqCst), 0);

        // Bounds can disprove an AND despite an unknown sibling, but not an OR.
        let bounds = lt(root(), lit(5i64));
        let unknown = is_null(root());
        assert_eq!(
            direct_predicate_prunes(
                &and(bounds.clone(), unknown.clone()).bind(&dtype)?,
                &stats,
                &StatsInput::Root,
            )?,
            Some(true),
        );
        assert_eq!(
            direct_predicate_prunes(
                &or(bounds, unknown).bind(&dtype)?,
                &stats,
                &StatsInput::Root,
            )?,
            None,
        );
        Ok(())
    }

    fn prunes(
        expr: &Expression,
        dtype: &DType,
        statistics: &Statistics,
        row_count: u64,
        min_max_safe: bool,
    ) -> VortexResult<bool> {
        can_prune(
            &expr.bind(dtype)?,
            &ParquetStats {
                dtype,
                statistics,
                row_count,
                min_max_safe,
            },
            &VortexSession::default(),
        )
    }

    fn utf8_statistics(min: &str, max: &str, min_is_exact: bool, max_is_exact: bool) -> Statistics {
        Statistics::ByteArray(
            ValueStatistics::new(
                Some(ByteArray::from(min.as_bytes().to_vec())),
                Some(ByteArray::from(max.as_bytes().to_vec())),
                None,
                Some(0),
                false,
            )
            .with_min_is_exact(min_is_exact)
            .with_max_is_exact(max_is_exact),
        )
    }

    fn string_page_statistics(truncation_length: Option<usize>) -> Statistics {
        let values = Arc::new(StringArray::from(vec!["bookkeeper", "bookshelf"])) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("word", values)]).expect("the batch builds");
        let properties = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_data_page_row_count_limit(2)
            .set_column_index_truncate_length(truncation_length)
            .build();
        let mut bytes = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut bytes, batch.schema(), Some(properties))
            .expect("the writer builds");
        writer.write(&batch).expect("the batch writes");
        writer.close().expect("the writer closes");

        let options = ReadOptionsBuilder::new().with_page_index().build();
        let reader = SerializedFileReader::new_with_options(Bytes::from(bytes), options)
            .expect("the page index reads");
        let indexes = reader
            .metadata()
            .column_index()
            .expect("the writer emitted a column index");
        let index = &indexes[0][0];
        assert_eq!(
            index.num_pages(),
            1,
            "the fixture should have one data page"
        );
        page_index_statistics(index, 0, Some(0)).expect("the page has typed statistics")
    }

    /// Exact extrema are values in the page, so inclusive predicates at either boundary must stay.
    ///
    /// The strict neighbors are asserted too: they prove this reaches both bound binders instead of
    /// merely disabling pruning for the fixture's dtype.
    #[test]
    fn exact_scalar_extrema_keep_their_boundary_rows() -> VortexResult<()> {
        let nullable = Nullability::Nullable;
        // Temporal comparisons use integer storage in one fixed unit and timezone. Dates and
        // timestamps also exercise values before the epoch; time-of-day values stay positive.
        let dtypes = [
            (DType::Primitive(PType::I32, nullable), PType::I32, 0),
            (
                DType::Extension(Date::new(TimeUnit::Days, nullable).erased()),
                PType::I32,
                -30,
            ),
            (
                DType::Extension(Date::new(TimeUnit::Milliseconds, nullable).erased()),
                PType::I64,
                -30,
            ),
            (
                DType::Extension(Time::new(TimeUnit::Seconds, nullable).erased()),
                PType::I32,
                0,
            ),
            (
                DType::Extension(Time::new(TimeUnit::Milliseconds, nullable).erased()),
                PType::I32,
                0,
            ),
            (
                DType::Extension(Time::new(TimeUnit::Microseconds, nullable).erased()),
                PType::I64,
                0,
            ),
            (
                DType::Extension(Time::new(TimeUnit::Nanoseconds, nullable).erased()),
                PType::I64,
                0,
            ),
            (
                DType::Extension(Timestamp::new(TimeUnit::Seconds, nullable).erased()),
                PType::I64,
                -30,
            ),
            (
                DType::Extension(Timestamp::new(TimeUnit::Milliseconds, nullable).erased()),
                PType::I64,
                -30,
            ),
            (
                DType::Extension(Timestamp::new(TimeUnit::Microseconds, nullable).erased()),
                PType::I64,
                -30,
            ),
            (
                DType::Extension(
                    Timestamp::new_with_tz(
                        TimeUnit::Nanoseconds,
                        Some("Europe/London".into()),
                        nullable,
                    )
                    .erased(),
                ),
                PType::I64,
                -30,
            ),
        ];
        for (dtype, physical, offset) in dtypes {
            let literal = |value: i64| {
                let value = Scalar::from(value + offset);
                lit(match &dtype {
                    DType::Extension(ext) => {
                        let storage = value.cast(ext.storage_dtype()).unwrap();
                        Scalar::try_extension_ref(ext.clone(), storage).unwrap()
                    }
                    _ => value.cast(&dtype).unwrap(),
                })
            };
            let stats = |minimum: i64, maximum: i64, null_count| match physical {
                PType::I32 => Statistics::int32(
                    Some(i32::try_from(minimum + offset).unwrap()),
                    Some(i32::try_from(maximum + offset).unwrap()),
                    None,
                    Some(null_count),
                    false,
                ),
                PType::I64 => Statistics::int64(
                    Some(minimum + offset),
                    Some(maximum + offset),
                    None,
                    Some(null_count),
                    false,
                ),
                _ => unreachable!("the fixture uses signed integer storage"),
            };
            let statistics = stats(10, 20, 0);
            for (expr, expected) in [
                (eq(root(), literal(10)), false),
                (eq(root(), literal(20)), false),
                (eq(root(), literal(9)), true),
                (eq(root(), literal(21)), true),
                (lt(root(), literal(10)), true),
                (lt_eq(root(), literal(10)), false),
                (gt(root(), literal(20)), true),
                (gt_eq(root(), literal(20)), false),
                (lt(literal(10), root()), false),
                (lt_eq(literal(9), root()), false),
                (gt(literal(20), root()), false),
                (gt_eq(literal(21), root()), false),
                (eq(literal(10), root()), false),
                (eq(literal(21), root()), true),
                (lt(literal(20), root()), true),
                (lt_eq(literal(20), root()), false),
                (gt(literal(10), root()), true),
                (gt_eq(literal(10), root()), false),
                (not_eq(root(), literal(10)), false),
                (not_eq(literal(15), root()), false),
            ] {
                assert_eq!(
                    prunes(&expr, &dtype, &statistics, 8, true)?,
                    expected,
                    "{dtype}: {expr}"
                );
            }
            for (lower, upper, lower_strict, upper_strict, expected) in [
                (10, 20, false, false, false),
                (10, 20, true, true, false),
                (0, 10, false, false, false),
                (0, 10, false, true, true),
                (20, 30, false, false, false),
                (20, 30, true, false, true),
                (0, 9, false, false, true),
                (21, 30, false, false, true),
            ] {
                let strictness = |strict| {
                    if strict {
                        StrictComparison::Strict
                    } else {
                        StrictComparison::NonStrict
                    }
                };
                let expr = between(
                    root(),
                    literal(lower),
                    literal(upper),
                    BetweenOptions {
                        lower_strict: strictness(lower_strict),
                        upper_strict: strictness(upper_strict),
                    },
                );
                assert_eq!(
                    prunes(&expr, &dtype, &statistics, 8, true)?,
                    expected,
                    "{dtype}: {expr}"
                );
                assert!(
                    !prunes(&expr, &dtype, &statistics, 8, false)?,
                    "{dtype}: untrusted {expr}"
                );
            }
            assert!(
                !prunes(&eq(root(), literal(9)), &dtype, &statistics, 8, false)?,
                "{dtype}: untrusted bounds"
            );
            // All non-null values equal the minimum; NULL cannot satisfy either inequality.
            let singleton = stats(10, 10, 3);
            for (expr, expected) in [
                (not_eq(root(), literal(10)), true),
                (not_eq(literal(10), root()), true),
                (not_eq(root(), literal(11)), false),
                (not_eq(literal(11), root()), false),
            ] {
                assert_eq!(
                    prunes(&expr, &dtype, &singleton, 8, true)?,
                    expected,
                    "{dtype}: {expr}"
                );
            }
        }
        Ok(())
    }

    /// A truncated minimum is a lower bound and a truncated maximum is an upper bound, not values
    /// known to occur. In particular, equality with either bound must remain inconclusive.
    ///
    /// Treating the inexact maximum as a shortened exact value can prune `bookshelf`, even though it
    /// lies below the safe `bp` upper bound.
    #[test]
    fn inexact_string_bounds_remain_one_sided() -> VortexResult<()> {
        let dtype = DType::Utf8(Nullability::Nullable);
        let exact = utf8_statistics("bookkeeper", "bookshelf", true, true);
        let truncated = utf8_statistics("bo", "bp", false, false);
        assert!(exact.min_is_exact() && exact.max_is_exact());
        assert!(!truncated.min_is_exact() && !truncated.max_is_exact());

        for statistics in [&exact, &truncated] {
            assert!(!prunes(
                &eq(root(), lit("bookshelf")),
                &dtype,
                statistics,
                2,
                true,
            )?);
        }
        assert!(prunes(&gt(root(), lit("bp")), &dtype, &truncated, 2, true,)?);
        assert!(!prunes(
            &gt_eq(root(), lit("bp")),
            &dtype,
            &truncated,
            2,
            true,
        )?);
        assert!(!prunes(
            &lt_eq(root(), lit("bo")),
            &dtype,
            &truncated,
            2,
            true,
        )?);
        Ok(())
    }

    /// Page indexes have no exactness bits, so their truncated strings must survive conversion as
    /// directional bounds. This uses a real parquet-rs column index rather than footer-shaped stats.
    ///
    /// Reversing the page-index maximum and minimum makes `bookshelf` look greater than the maximum
    /// and reproduces the over-prune this test guards against.
    #[test]
    fn truncated_page_index_maximum_keeps_matching_strings() -> VortexResult<()> {
        let dtype = DType::Utf8(Nullability::Nullable);
        let exact = string_page_statistics(None);
        let truncated = string_page_statistics(Some(2));
        assert_eq!(exact.min_bytes_opt(), Some(&b"bookkeeper"[..]));
        assert_eq!(exact.max_bytes_opt(), Some(&b"bookshelf"[..]));
        assert_eq!(truncated.min_bytes_opt(), Some(&b"bo"[..]));
        assert_eq!(truncated.max_bytes_opt(), Some(&b"bp"[..]));

        assert!(!prunes(
            &eq(root(), lit("bookshelf")),
            &dtype,
            &truncated,
            2,
            true,
        )?);
        assert!(prunes(&gt(root(), lit("bp")), &dtype, &truncated, 2, true,)?);
        assert!(!prunes(
            &gt_eq(root(), lit("bp")),
            &dtype,
            &truncated,
            2,
            true,
        )?);
        Ok(())
    }

    /// Deprecated bounds are usable only when their signed ordering matches the logical dtype.
    /// Turning bounds off must not also discard independent null-count evidence.
    ///
    /// This covers both outcomes of parquet-rs's compatibility bit: signed legacy bounds still
    /// prune, while explicitly incompatible bounds do not.
    #[test]
    fn deprecated_bounds_are_gated_without_losing_null_counts() -> VortexResult<()> {
        let signed_dtype = DType::Primitive(PType::I32, Nullability::Nullable);
        let signed = Statistics::Int32(
            ValueStatistics::new(Some(-5), Some(5), None, Some(0), true)
                .with_backwards_compatible_min_max(true),
        );
        assert!(signed.is_min_max_deprecated());
        assert!(signed.is_min_max_backwards_compatible());
        let signed_safe =
            !signed.is_min_max_deprecated() || signed.is_min_max_backwards_compatible();
        assert!(prunes(
            &eq(root(), lit(6i32)),
            &signed_dtype,
            &signed,
            4,
            signed_safe,
        )?);
        assert!(!prunes(
            &eq(root(), lit(5i32)),
            &signed_dtype,
            &signed,
            4,
            signed_safe,
        )?);

        let unsigned_dtype = DType::Primitive(PType::U32, Nullability::Nullable);
        let incompatible = Statistics::Int32(
            ValueStatistics::new(Some(i32::MIN), Some(0), None, Some(0), true)
                .with_backwards_compatible_min_max(false),
        );
        assert!(incompatible.is_min_max_deprecated());
        assert!(!incompatible.is_min_max_backwards_compatible());
        let unsigned_safe =
            !incompatible.is_min_max_deprecated() || incompatible.is_min_max_backwards_compatible();
        assert!(!prunes(
            &eq(root(), lit(0u32)),
            &unsigned_dtype,
            &incompatible,
            2,
            unsigned_safe,
        )?);
        assert!(prunes(
            &is_null(root()),
            &unsigned_dtype,
            &incompatible,
            2,
            unsigned_safe,
        )?);
        Ok(())
    }

    /// Deprecated `min`/`max` on an **unsigned** column must not be trusted as logical bounds.
    ///
    /// The rows represented here are `2^31` and `0`. Written pre-2.0, their bounds are in *signed*
    /// order, so read as unsigned they inverted to `min = 2^31, max = 0` — and a predicate `x = 0`
    /// fell outside that range and pruned the page holding the matching row. A wrong answer with no
    /// error, on the one column type where `is_min_max_backwards_compatible()` alone is not enough.
    ///
    /// This asserts the gate through [`min_max_trustworthy`] rather than restating the rule, so the
    /// test fails if a caller ever reverts to the looser check.
    #[test]
    fn deprecated_unsigned_bounds_are_not_trusted() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::U32, Nullability::Nullable);
        let statistics = Statistics::int32(Some(i32::MIN), Some(0), None, Some(0), true);
        assert!(statistics.is_min_max_deprecated());
        // arrow-rs says these are backwards compatible, which is true *in the signed domain*.
        assert!(statistics.is_min_max_backwards_compatible());

        assert!(
            !min_max_trustworthy(&statistics, &unsigned_descriptor()),
            "deprecated signed bounds must not be trusted for an unsigned column"
        );
        assert!(
            !prunes(
                &eq(root(), lit(0u32)),
                &dtype,
                &statistics,
                2,
                min_max_trustworthy(&statistics, &unsigned_descriptor()),
            )?,
            "a statistics scope containing 0 must not be pruned for x = 0"
        );

        // The same deprecated bounds on a *signed* column remain usable: the fix must not throw away
        // every deprecated statistic, only the ones read in the wrong domain.
        assert!(
            min_max_trustworthy(&statistics, &signed_descriptor()),
            "deprecated bounds on a signed column are still in their own domain"
        );
        Ok(())
    }

    /// A `UINT32` column descriptor, whose schema sort order is unsigned.
    fn unsigned_descriptor() -> ColumnDescriptor {
        descriptor(Some(LogicalType::Integer {
            bit_width: 32,
            is_signed: false,
        }))
    }

    /// A plain `INT32` column descriptor, whose sort order is signed.
    fn signed_descriptor() -> ColumnDescriptor {
        descriptor(None)
    }

    fn descriptor(logical: Option<LogicalType>) -> ColumnDescriptor {
        let primitive = SchemaType::primitive_type_builder("c", PhysicalType::INT32)
            .with_logical_type(logical)
            .build()
            .expect("a primitive column type");
        ColumnDescriptor::new(
            Arc::new(primitive),
            0,
            0,
            ColumnPath::new(vec!["c".to_string()]),
        )
    }

    /// Null counts are proofs in their own right: zero nulls, some nulls, all nulls, and an unknown
    /// count each permit different pruning. Min/max still describe only the non-null subset.
    ///
    /// The partial-null boundary assertion catches treating nullable extrema as if null itself were
    /// ordered below the minimum.
    #[test]
    fn null_counts_only_prune_impossible_nullable_predicates() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::I32, Nullability::Nullable);
        let no_nulls = Statistics::int32(Some(1), Some(9), None, Some(0), false);
        assert!(prunes(&is_null(root()), &dtype, &no_nulls, 10, true)?);
        assert!(!prunes(&is_not_null(root()), &dtype, &no_nulls, 10, true,)?);

        let partial_nulls = Statistics::int32(Some(1), Some(9), None, Some(3), false);
        assert!(!prunes(&is_null(root()), &dtype, &partial_nulls, 10, true,)?);
        assert!(!prunes(
            &is_not_null(root()),
            &dtype,
            &partial_nulls,
            10,
            true,
        )?);
        assert!(!prunes(
            &eq(root(), lit(1i32)),
            &dtype,
            &partial_nulls,
            10,
            true,
        )?);
        assert!(prunes(
            &eq(root(), lit(10i32)),
            &dtype,
            &partial_nulls,
            10,
            true,
        )?);

        let all_null = Statistics::int32(None, None, None, Some(10), false);
        assert!(!prunes(&is_null(root()), &dtype, &all_null, 10, true)?);
        assert!(prunes(&is_not_null(root()), &dtype, &all_null, 10, true,)?);

        let unknown = Statistics::int32(Some(1), Some(9), None, None, false);
        assert!(!prunes(&is_null(root()), &dtype, &unknown, 10, true)?);
        assert!(!prunes(&is_not_null(root()), &dtype, &unknown, 10, true,)?);
        Ok(())
    }

    /// INT32/INT64 statistics carry unsigned logical values in their bit patterns. Casting the
    /// signed physical numbers would drop the bounds or compare them in the wrong domain.
    ///
    /// Both endpoints are known rows; the below-range probes prove the reinterpretation remained
    /// available for pruning.
    #[test]
    fn unsigned_bounds_are_reinterpreted_in_the_logical_domain() -> VortexResult<()> {
        let u32_dtype = DType::Primitive(PType::U32, Nullability::Nullable);
        let u32_statistics = Statistics::int32(Some(i32::MIN), Some(-1), None, Some(0), false);
        assert!(!prunes(
            &eq(root(), lit(1u32 << 31)),
            &u32_dtype,
            &u32_statistics,
            2,
            true,
        )?);
        assert!(!prunes(
            &eq(root(), lit(u32::MAX)),
            &u32_dtype,
            &u32_statistics,
            2,
            true,
        )?);
        assert!(prunes(
            &eq(root(), lit(0u32)),
            &u32_dtype,
            &u32_statistics,
            2,
            true,
        )?);

        let u64_dtype = DType::Primitive(PType::U64, Nullability::Nullable);
        let u64_statistics = Statistics::int64(Some(i64::MIN), Some(-1), None, Some(0), false);
        assert!(!prunes(
            &eq(root(), lit(1u64 << 63)),
            &u64_dtype,
            &u64_statistics,
            2,
            true,
        )?);
        assert!(!prunes(
            &eq(root(), lit(u64::MAX)),
            &u64_dtype,
            &u64_statistics,
            2,
            true,
        )?);
        assert!(prunes(
            &eq(root(), lit(0u64)),
            &u64_dtype,
            &u64_statistics,
            2,
            true,
        )?);
        Ok(())
    }

    /// Decimal footer bounds are unscaled integers. Applying the scale while decoding statistics
    /// shifts the pruning domain and can discard a row exactly at an encoded endpoint.
    #[test]
    fn decimal_bounds_stay_in_the_unscaled_domain() -> VortexResult<()> {
        let decimal32 = DecimalDType::new(8, 2);
        let dtype32 = DType::Decimal(decimal32, Nullability::Nullable);
        let statistics32 = Statistics::int32(Some(-125), Some(450), None, Some(0), false);
        let min32 = Scalar::decimal(DecimalValue::I32(-125), decimal32, Nullability::NonNullable);
        let above32 = Scalar::decimal(DecimalValue::I32(451), decimal32, Nullability::NonNullable);
        assert!(!prunes(
            &eq(root(), lit(min32)),
            &dtype32,
            &statistics32,
            5,
            true,
        )?);
        assert!(prunes(
            &eq(root(), lit(above32)),
            &dtype32,
            &statistics32,
            5,
            true,
        )?);

        let decimal64 = DecimalDType::new(15, 4);
        let dtype64 = DType::Decimal(decimal64, Nullability::Nullable);
        let statistics64 = Statistics::int64(
            Some(-5_000_000_000),
            Some(9_000_000_000),
            None,
            Some(0),
            false,
        );
        let max64 = Scalar::decimal(
            DecimalValue::I64(9_000_000_000),
            decimal64,
            Nullability::NonNullable,
        );
        let above64 = Scalar::decimal(
            DecimalValue::I64(9_000_000_001),
            decimal64,
            Nullability::NonNullable,
        );
        assert!(!prunes(
            &eq(root(), lit(max64)),
            &dtype64,
            &statistics64,
            5,
            true,
        )?);
        assert!(prunes(
            &eq(root(), lit(above64)),
            &dtype64,
            &statistics64,
            5,
            true,
        )?);
        Ok(())
    }

    /// Float min/max cannot prove a comparison false without proof that every value is non-NaN.
    /// parquet-rs also canonicalizes a zero-only range to `-0.0..=0.0`; decoding must preserve both
    /// signs even though Vortex deliberately declines to prune from those bounds alone.
    #[test]
    fn float_bounds_preserve_signed_zero_but_do_not_prune() -> VortexResult<()> {
        let dtype = DType::Primitive(PType::F32, Nullability::Nullable);
        let statistics = Statistics::float(Some(-0.0), Some(0.0), None, Some(0), false);
        let min = min_scalar(&statistics, &dtype).expect("the float minimum decodes");
        let max = max_scalar(&statistics, &dtype).expect("the float maximum decodes");
        assert_eq!(
            min.as_primitive()
                .as_::<f32>()
                .expect("the minimum is f32")
                .to_bits(),
            (-0.0f32).to_bits(),
        );
        assert_eq!(
            max.as_primitive()
                .as_::<f32>()
                .expect("the maximum is f32")
                .to_bits(),
            0.0f32.to_bits(),
        );

        assert!(!prunes(
            &eq(root(), lit(1.0f32)),
            &dtype,
            &statistics,
            2,
            true,
        )?);
        assert!(!prunes(
            &eq(root(), lit(f32::NAN)),
            &dtype,
            &statistics,
            2,
            true,
        )?);
        Ok(())
    }

    /// Binary statistics compare unsigned bytes, including across the signed-byte boundary. A cast
    /// through `i8` would reverse `0x7f < 0x80` and make a present high-byte value disappear.
    #[test]
    fn binary_bounds_use_unsigned_byte_order() -> VortexResult<()> {
        let dtype = DType::Binary(Nullability::Nullable);
        let statistics = Statistics::byte_array(
            Some(ByteArray::from(vec![0x7f])),
            Some(ByteArray::from(vec![0x80])),
            None,
            Some(0),
            false,
        );
        let at_max = Scalar::binary(ByteBuffer::copy_from([0x80]), Nullability::NonNullable);
        let above = Scalar::binary(ByteBuffer::copy_from([0x81]), Nullability::NonNullable);
        assert!(!prunes(
            &eq(root(), lit(at_max)),
            &dtype,
            &statistics,
            2,
            true,
        )?);
        assert!(prunes(
            &eq(root(), lit(above)),
            &dtype,
            &statistics,
            2,
            true,
        )?);
        Ok(())
    }
}
