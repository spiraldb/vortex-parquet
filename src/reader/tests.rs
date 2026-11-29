// SPDX-License-Identifier: Apache-2.0
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use parquet::file::properties::WriterProperties;
use vortex::VortexSessionDefault;
use vortex::array::ExecutionCtx;
use vortex::array::aggregate_fn::AggregateFnVTableExt;
use vortex::array::aggregate_fn::NumericalAggregateOpts;
use vortex::array::aggregate_fn::fns::min::Min;
use vortex::array::arrays::ConstantArray;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::StructArray;
use vortex::array::buffer::BufferHandle;
use vortex::buffer::BitBuffer;
use vortex::dtype::Nullability;
use vortex::expr::Expression;
use vortex::expr::get_item;
use vortex::expr::gt_eq;
use vortex::expr::lit;
use vortex::expr::root;
use vortex::expr::stats::StatsSessionExt;
use vortex::expr::stats::rewrite::StatsRewriteRule;
use vortex::expr::stats::stat;
use vortex::io::runtime::single::block_on;
use vortex::scalar_fn::Arity;
use vortex::scalar_fn::ChildName;
use vortex::scalar_fn::ExecutionArgs;
use vortex::scalar_fn::ScalarFnId;
use vortex::scalar_fn::ScalarFnVTable;
use vortex::scalar_fn::ScalarFnVTableExt;
use vortex::session::VortexSession;

use super::*;

static PAGE_PROOFS: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone)]
struct OpaquePredicate;
#[derive(Clone)]
struct CountProof;

macro_rules! probe_function {
    ($function:ty, $id:literal, $value:expr, $count:expr) => {
        impl ScalarFnVTable for $function {
            type Options = bool;
            fn id(&self) -> ScalarFnId {
                ScalarFnId::new_static($id)
            }
            fn arity(&self, _: &bool) -> Arity {
                Arity::Exact(1)
            }
            fn child_name(&self, _: &bool, _: usize) -> ChildName {
                "x".into()
            }
            fn return_dtype(&self, _: &bool, _: &[DType]) -> VortexResult<DType> {
                Ok(DType::Bool(Nullability::NonNullable))
            }
            fn execute(
                &self,
                _: &bool,
                args: &dyn ExecutionArgs,
                _: &mut ExecutionCtx,
            ) -> VortexResult<ArrayRef> {
                if $count {
                    PAGE_PROOFS.fetch_add(1, Ordering::Relaxed);
                }
                Ok(ConstantArray::new($value, args.row_count()).into_array())
            }
        }
    };
}
probe_function!(OpaquePredicate, "test.scan.opaque", true, false);
probe_function!(CountProof, "test.scan.proof", false, true);

#[derive(Debug)]
struct ProofRule;
impl StatsRewriteRule for ProofRule {
    fn scalar_fn_id(&self) -> ScalarFnId {
        OpaquePredicate.id()
    }
    fn is_cacheable(&self) -> bool {
        false
    }
    fn falsify(
        &self,
        expr: &BoundExpression,
        _: &VortexSession,
    ) -> VortexResult<Option<BoundExpression>> {
        let minimum = stat(root(), Min.bind(NumericalAggregateOpts::default()));
        Expression::try_new(CountProof.bind(false), vec![minimum])?
            .bind(expr.child(0).dtype())
            .map(Some)
    }
}

#[derive(Clone)]
struct Reads {
    bytes: vortex::buffer::ByteBuffer,
    ranges: Arc<parking_lot::Mutex<Vec<Range<u64>>>>,
}
impl vortex::io::VortexReadAt for Reads {
    fn concurrency(&self) -> usize {
        16
    }
    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        let len = self.bytes.len() as u64;
        async move { Ok(len) }.boxed()
    }
    fn read_at(
        &self,
        offset: u64,
        len: usize,
        alignment: vortex::buffer::Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        self.ranges.lock().push(offset..offset + len as u64);
        self.bytes.read_at(offset, len, alignment)
    }
}

#[test]
fn interval_overlap_and_row_selection_preserve_sparse_offsets() {
    let mask = Mask::from_slices(140, vec![(3, 8), (64, 65), (95, 138)]);
    let mut live = LiveRows::new(&mask);
    assert!(!live.overlaps(0, 3));
    assert!(live.overlaps(3, 10));
    assert!(!live.overlaps(10, 64));
    assert!(live.overlaps(64, 95));
    assert!(live.overlaps(95, 130));
    assert!(live.overlaps(130, 140));
    let selected = row_selection(&(11..151), &mask);
    assert_eq!(selected.row_count(), mask.true_count());
    let expected = RowSelection::from(vec![
        RowSelector::skip(14),
        RowSelector::select(5),
        RowSelector::skip(56),
        RowSelector::select(1),
        RowSelector::skip(30),
        RowSelector::select(43),
        RowSelector::skip(2),
    ]);
    assert_eq!(selected, expected);
}

#[test]
fn local_index_validation_visits_only_the_supplied_column_locations() {
    let batch = arrow_array::RecordBatch::try_from_iter([
        (
            "x",
            Arc::new(arrow_array::Int32Array::from_iter_values(0..100)) as arrow_array::ArrayRef,
        ),
        (
            "y",
            Arc::new(arrow_array::Int32Array::from_iter_values(100..200)) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(10))
        .set_dictionary_enabled(false)
        .build();
    let mut bytes = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut bytes, batch.schema(), Some(properties)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes)).unwrap();
    let metadata = reader.metadata();
    assert_eq!(metadata.num_row_groups(), 10);
    let column = metadata.row_group(7).column(1);
    let visited = std::cell::Cell::new(0);
    let locations = std::iter::once((
        column.data_page_offset(),
        i32::try_from(column.compressed_size()).unwrap(),
        0,
    ))
    .inspect(|_| visited.set(visited.get() + 1));
    assert!(column_page_locations_are_sound(metadata, 7, 1, locations));
    assert_eq!(visited.get(), 1);
    assert!(!column_page_locations_are_sound(
        metadata,
        7,
        1,
        [(
            column.data_page_offset(),
            i32::try_from(column.compressed_size()).unwrap() + 1,
            0
        )]
    ));
}

#[test]
fn pruning_and_selective_projection_share_one_offset_load() {
    block_on(|handle| async move {
        let session = VortexSession::default().with_handle(handle);
        let values = arrow_array::Int32Array::from_iter_values(0..240);
        let batch = arrow_array::RecordBatch::try_from_iter([(
            "x",
            Arc::new(values) as arrow_array::ArrayRef,
        )])
        .unwrap();
        let mut bytes = Vec::new();
        let properties = WriterProperties::builder()
            .set_data_page_row_count_limit(10)
            .set_write_batch_size(10)
            .set_data_page_size_limit(40)
            .set_dictionary_enabled(false)
            .build();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(&mut bytes, batch.schema(), Some(properties))
                .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let bytes = vortex::buffer::ByteBuffer::copy_from(bytes);
        let size = bytes.len() as u64;
        let format = crate::ParquetFormat::new();
        let reader = format
            .open(crate::file::FileHandle::new(
                Arc::new(bytes),
                size,
                session.clone(),
            ))
            .await
            .unwrap();
        let expr = gt_eq(get_item("x", root()), lit(120i32))
            .bind(reader.dtype())
            .unwrap();
        let first = reader
            .pruning_evaluation(&(0..240), &expr, Mask::new_true(240))
            .unwrap()
            .await
            .unwrap();
        assert!(first.true_count() < 240 && first.true_count() >= 120);
        let parsed = format.metrics().offset_index_decodes();
        assert_eq!(parsed, 1);
        let exact = reader
            .filter_evaluation(&(0..240), &expr, MaskFuture::ready(first))
            .unwrap()
            .await
            .unwrap();
        let projection = get_item("x", root()).bind(reader.dtype()).unwrap();
        let result = reader
            .projection_evaluation(&(0..240), &projection, MaskFuture::ready(exact))
            .unwrap()
            .await
            .unwrap();
        let actual = result
            .execute::<PrimitiveArray>(&mut session.create_execution_ctx())
            .unwrap();
        assert_eq!(actual.as_slice::<i32>(), (120..240).collect::<Vec<_>>());
        assert_eq!(format.metrics().offset_index_decodes(), parsed);
    });
}

#[test]
fn dense_nested_selection_fetches_the_full_chunk_without_first_fetching_page_ranges() {
    block_on(|handle| async move {
        let session = VortexSession::default().with_handle(handle);
        let nested = arrow_array::StructArray::from(vec![
            (
                Arc::new(arrow_schema::Field::new(
                    "a",
                    arrow_schema::DataType::Int32,
                    false,
                )),
                Arc::new(arrow_array::Int32Array::from_iter_values(0..200))
                    as arrow_array::ArrayRef,
            ),
            (
                Arc::new(arrow_schema::Field::new(
                    "b",
                    arrow_schema::DataType::Int32,
                    false,
                )),
                Arc::new(arrow_array::Int32Array::from_iter_values(1000..1200))
                    as arrow_array::ArrayRef,
            ),
        ]);
        let batch = arrow_array::RecordBatch::try_from_iter([(
            "nested",
            Arc::new(nested) as arrow_array::ArrayRef,
        )])
        .unwrap();
        let properties = WriterProperties::builder()
            .set_data_page_row_count_limit(20)
            .set_write_batch_size(20)
            .set_data_page_size_limit(80)
            .set_dictionary_enabled(false)
            .set_compression(parquet::basic::Compression::UNCOMPRESSED)
            .build();
        let mut bytes = Vec::new();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(&mut bytes, batch.schema(), Some(properties))
                .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let bytes = vortex::buffer::ByteBuffer::copy_from(bytes);
        let size = bytes.len() as u64;
        let ranges = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let format = crate::ParquetFormat::new();
        let opened = format
            .open_file(crate::file::FileHandle::new(
                Arc::new(Reads {
                    bytes,
                    ranges: Arc::clone(&ranges),
                }),
                size,
                session.clone(),
            ))
            .await
            .unwrap();
        let field = opened
            .layout
            .slot(0)
            .unwrap()
            .unwrap()
            .slot(0)
            .unwrap()
            .unwrap()
            .slot(0)
            .unwrap()
            .unwrap()
            .slot(1)
            .unwrap()
            .unwrap();
        let data = field.as_::<crate::layout::ParquetField>().data();
        let chunk = data.byte_offset..data.byte_offset + data.byte_length;
        ranges.lock().clear();
        let projection = get_item("nested", root())
            .bind(opened.reader.dtype())
            .unwrap();
        let result = opened
            .reader
            .projection_evaluation(
                &(0..200),
                &projection,
                MaskFuture::ready(Mask::from_slices(200, vec![(20, 200)])),
            )
            .unwrap()
            .await
            .unwrap();
        assert_eq!(result.len(), 180);
        let reads = ranges.lock();
        let overlaps = reads
            .iter()
            .filter_map(|range| {
                let start = range.start.max(chunk.start);
                let end = range.end.min(chunk.end);
                (start < end).then(|| end - start)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            overlaps.iter().sum::<u64>(),
            chunk.end - chunk.start,
            "{reads:?}"
        );
        assert_eq!(overlaps.len(), 1, "{reads:?}");
        drop(reads);
        let array = result
            .execute::<StructArray>(&mut session.create_execution_ctx())
            .unwrap();
        use vortex::array::arrays::struct_::StructArrayExt;
        let a = array
            .unmasked_field(0)
            .clone()
            .execute::<PrimitiveArray>(&mut session.create_execution_ctx())
            .unwrap();
        assert_eq!(a.as_slice::<i32>(), (20..200).collect::<Vec<_>>());
    });
}

#[test]
fn page_proofs_ignore_pages_outside_the_live_mask() {
    block_on(|handle| async move {
        let session = VortexSession::default().with_handle(handle);
        session.stats().register_rewrite(ProofRule);
        let batch = arrow_array::RecordBatch::try_from_iter([(
            "x",
            Arc::new(arrow_array::Int32Array::from_iter_values(0..100)) as arrow_array::ArrayRef,
        )])
        .unwrap();
        let properties = WriterProperties::builder()
            .set_data_page_row_count_limit(10)
            .set_write_batch_size(10)
            .set_data_page_size_limit(40)
            .set_dictionary_enabled(false)
            .build();
        let mut bytes = Vec::new();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(&mut bytes, batch.schema(), Some(properties))
                .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let bytes = vortex::buffer::ByteBuffer::copy_from(bytes);
        let size = bytes.len() as u64;
        let reader = crate::ParquetFormat::new()
            .open(crate::file::FileHandle::new(
                Arc::new(bytes),
                size,
                session.clone(),
            ))
            .await
            .unwrap();
        let expr = Expression::try_new(OpaquePredicate.bind(false), vec![get_item("x", root())])
            .unwrap()
            .bind(reader.dtype())
            .unwrap();
        let live = Mask::from_slices(100, vec![(20, 40)]);
        PAGE_PROOFS.store(0, Ordering::Relaxed);
        let result = reader
            .pruning_evaluation(&(0..100), &expr, live.clone())
            .unwrap()
            .await
            .unwrap();
        assert_eq!(result, live);
        // One footer proof plus exactly the two still-live ten-row pages.
        assert_eq!(PAGE_PROOFS.load(Ordering::Relaxed), 3);
    });
}

#[test]
fn page_overlap_reads_offset_bits_without_materializing_all_intervals() {
    let source = (0..400)
        .map(|row| row % 31 < 7)
        .collect::<BitBuffer>();
    let mask = Mask::from_buffer(source.slice(5..394));
    assert!(mask.values().unwrap().cached_slices().is_none());
    let mut live = LiveRows::new(&mask);
    assert!(!live.overlaps(0, 0));
    for start in (0..mask.len()).step_by(17) {
        let end = (start + 17).min(mask.len());
        assert_eq!(
            live.overlaps(start, end),
            (start..end).any(|row| (row + 5) % 31 < 7)
        );
    }
    assert!(mask.values().unwrap().cached_slices().is_none());
    assert!(LiveRows::new(&Mask::new_true(130)).overlaps(65, 130));
    assert!(!LiveRows::new(&Mask::new_false(130)).overlaps(65, 130));
}

#[test]
fn bloom_equality_respects_float_comparison_modes() {
    use vortex::expr::compare_with_mode;
    use vortex::scalar_fn::builtin::operators::CompareMode;
    use vortex::scalar_fn::builtin::operators::FloatOrder;

    let dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
    for (mode, value, eligible) in [
        (CompareMode::TOTAL_ORDER, 0.0, true),
        (CompareMode::new(FloatOrder::Ieee754), 0.0, false),
        (CompareMode::new(FloatOrder::Ieee754), -0.0, false),
        (CompareMode::new(FloatOrder::Canonical), f64::NAN, false),
        (CompareMode::new(FloatOrder::Canonical), 1.5, true),
    ] {
        for commuted in [false, true] {
            let (lhs, rhs) = if commuted {
                (lit(value), root())
            } else {
                (root(), lit(value))
            };
            let expr = compare_with_mode(CompareOperator::Eq, mode, lhs, rhs)
                .bind(&dtype)
                .unwrap();
            assert_eq!(equality_literal(&expr).is_some(), eligible);
        }
    }
}
