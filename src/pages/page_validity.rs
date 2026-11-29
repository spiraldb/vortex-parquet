// SPDX-License-Identifier: Apache-2.0

//! Deferred definition levels for validity requests on an unexecuted page.

use vortex::array::aggregate_fn::fns::{max::Max, min::Min, min_max::MinMax};
use vortex::array::aggregate_fn::kernels::DynAggregateKernel;
use vortex::array::aggregate_fn::session::AggregateFnSessionExt;
use vortex::array::aggregate_fn::{AggregateFnRef, AggregateFnVTable};
use vortex::array::arrays::ConstantArray;
use vortex::array::stats::StatsProviderExt;
use vortex::dtype::Nullability;

use super::*;

pub(super) fn validity(data: &ParquetPageData, len: usize) -> VortexResult<Validity> {
    if data.page.is_data_page() && data.descriptor.max_rep_level() == 0 {
        match data.page.null_count {
            Some(0) => return Ok(Validity::AllValid),
            Some(n) if n == len => return Ok(Validity::AllInvalid),
            _ => {}
        }
    }
    if data.descriptor.max_def_level() == 0 || data.page.is_dictionary_page() {
        return Ok(Validity::AllValid);
    }
    let value = if let Some(value) = data.validity_array.get() {
        value.clone()
    } else {
        // Own only the immutable compressed-page handle, not ParquetPageData/the value array.
        // This cache therefore cannot form a value-array -> validity -> value-array cycle.
        let value = Array::try_from_parts(ArrayParts::new(
            PageValidity,
            DType::Bool(Nullability::NonNullable),
            len,
            ValidityData {
                identity: data.identity,
                page: data.page.clone(),
                maximum: data.descriptor.max_def_level(),
                exposed: Arc::new(OnceLock::new()),
            },
            ArraySlots::new(),
        ))?
        .into_array();
        if data.page.is_data_page()
            && data.descriptor.max_rep_level() == 0
            && let Some(nulls) = data.page.null_count
        {
            value
                .statistics()
                .set(Stat::Sum, Precision::exact(u64::try_from(len - nulls)?));
            if len != 0 {
                value
                    .statistics()
                    .set(Stat::Min, Precision::exact(nulls == 0));
                value
                    .statistics()
                    .set(Stat::Max, Precision::exact(nulls < len));
            }
        }
        drop(data.validity_array.set(value));
        data.validity_array
            .get()
            .ok_or_else(|| vortex_err!("page validity cache publication"))?
            .clone()
    };
    Ok(Validity::Array(value))
}
#[derive(Clone, Debug)]
struct ValidityData {
    identity: u64,
    page: LazyParquetPage,
    maximum: i16,
    exposed: Arc<OnceLock<ArrayRef>>,
}
impl Display for ValidityData {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "deferred Parquet validity")
    }
}
impl ArrayHash for ValidityData {
    fn array_hash<H: Hasher>(&self, h: &mut H, _: EqMode) {
        self.identity.hash(h);
    }
}
impl ArrayEq for ValidityData {
    fn array_eq(&self, other: &Self, _: EqMode) -> bool {
        self.identity == other.identity
    }
}
#[derive(Clone, Debug)]
struct PageValidity;
impl VTable for PageValidity {
    type TypedArrayData = ValidityData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;
    fn id(&self) -> vortex::array::ArrayId {
        static ID: CachedId = CachedId::new("vortex.parquet.page-validity");
        *ID
    }
    fn validate(
        &self,
        data: &ValidityData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(
            *dtype == DType::Bool(Nullability::NonNullable) && slots.is_empty(),
            "page validity shape"
        );
        vortex_ensure!(
            len == usize::try_from(data.page.num_values())?,
            "page validity row count"
        );
        Ok(())
    }
    fn nbuffers(_: ArrayView<'_, Self>) -> usize {
        0
    }
    fn buffer(_: ArrayView<'_, Self>, _: usize) -> BufferHandle {
        vortex_panic!("deferred validity owns a page handle")
    }
    fn buffer_name(_: ArrayView<'_, Self>, _: usize) -> Option<String> {
        None
    }
    fn with_buffers(
        &self,
        a: ArrayView<'_, Self>,
        b: &[BufferHandle],
    ) -> VortexResult<ArrayParts<Self>> {
        with_empty_buffers(self, a, b)
    }
    fn slot_name(_: ArrayView<'_, Self>, _: usize) -> String {
        vortex_panic!("deferred validity has no child slots")
    }
    fn execute(a: Array<Self>, _: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        Ok(ExecutionResult::done(expose(a.data(), a.len())?))
    }
}
fn expose(data: &ValidityData, len: usize) -> VortexResult<ArrayRef> {
    if let Some(array) = data.exposed.get() {
        return Ok(array.clone());
    }
    // V2 level bytes are an uncompressed prefix; the returned value slice is deliberately
    // ignored. V1 levels share the outer codec with values and still require decompression.
    let presence = data.page.presence(data.maximum)?;
    let result = presence.map_or_else(|| ConstantArray::new(true, len).into_array(), |p| p.array());
    // Only independent presence/constant results are stored; neither owns this wrapper.
    // Failed exposure is retryable, and concurrent first callers may duplicate preparation.
    drop(data.exposed.set(result));
    data.exposed
        .get()
        .cloned()
        .ok_or_else(|| vortex_err!("exposed validity cache publication"))
}
impl OperationsVTable<PageValidity> for PageValidity {
    type ProbeState = ();
    fn scalar_at(
        a: ArrayView<'_, Self>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        expose(a.data(), a.len())?.execute_scalar(index, ctx)
    }
}
impl ValidityVTable<PageValidity> for PageValidity {
    fn validity(_: ArrayView<'_, Self>) -> VortexResult<Validity> {
        Ok(Validity::NonNullable)
    }
}

pub(super) fn register(session: &VortexSession) {
    for function in [Min.id(), Max.id(), MinMax.id()] {
        session.aggregate_fns().register_aggregate_kernel(
            PageValidity.id(),
            Some(function),
            &ValidityBounds,
        );
    }
}

#[derive(Debug)]
struct ValidityBounds;
impl DynAggregateKernel for ValidityBounds {
    fn aggregate(
        &self,
        function: &AggregateFnRef,
        array: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<Scalar>> {
        let Some(page) = array.as_opt::<PageValidity>() else {
            return Ok(None);
        };
        if !function.is::<Min>() && !function.is::<Max>() && !function.is::<MinMax>() {
            return Ok(None);
        }
        if let Some(result) = cached_bound(function, array) {
            return Ok(Some(result));
        }
        let exposed = expose(page.data(), page.len())?;
        if let Some(result) = cached_bound(function, &exposed) {
            return Ok(Some(result));
        }
        // Dispatch the independent source directly. Unknown wrappers decline to normal scheduling.
        let Some(kernel) = ctx
            .session()
            .aggregate_fns()
            .find_aggregate_kernel(exposed.encoding_id(), function.id())
        else {
            return Ok(None);
        };
        kernel.aggregate(function, &exposed, ctx)
    }
}

fn cached_bound(function: &AggregateFnRef, array: &ArrayRef) -> Option<Scalar> {
    let dtype = function.return_dtype(array.dtype())?;
    if array.is_empty() {
        return Some(Scalar::null(dtype));
    }
    let min = array.statistics().get_as::<bool>(Stat::Min);
    let max = array.statistics().get_as::<bool>(Stat::Max);
    if function.is::<Min>() {
        match min {
            Precision::Exact(v) => Some(Scalar::bool(v, Nullability::Nullable)),
            _ => None,
        }
    } else if function.is::<Max>() {
        match max {
            Precision::Exact(v) => Some(Scalar::bool(v, Nullability::Nullable)),
            _ => None,
        }
    } else {
        match (min, max) {
            (Precision::Exact(min), Precision::Exact(max)) => Some(Scalar::struct_(
                dtype,
                vec![
                    Scalar::bool(min, Nullability::NonNullable),
                    Scalar::bool(max, Nullability::NonNullable),
                ],
            )),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int32Array, RecordBatch};
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
    use parquet::file::reader::FileReader;
    use parquet::file::serialized_reader::SerializedFileReader;
    use vortex::VortexSessionDefault;
    use vortex::array::VortexSessionExecute;
    use vortex::array::aggregate_fn::AggregateFnVTableExt;
    use vortex::array::arrays::bool::BoolArrayExt;
    use vortex::array::stats::StatsProvider;

    #[test]
    fn missing_header_count_forwards_only_requested_bounds_to_encoded_presence() {
        let session = VortexSession::default();
        register_kernels(&session);
        let mut ctx = session.create_execution_ctx();
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "v",
            arrow_schema::DataType::Int32,
            true,
        )]));
        let expected = (0..97)
            .map(|i| (i % 3 != 1).then_some(i))
            .collect::<Vec<_>>();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(expected.clone()))],
        )
        .unwrap();
        let properties = WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_1_0)
            .set_statistics_enabled(EnabledStatistics::None)
            .set_write_page_header_statistics(false)
            .set_dictionary_enabled(false)
            .set_compression(Compression::ZSTD(Default::default()))
            .build();
        let mut writer = ArrowWriter::try_new(Vec::new(), schema, Some(properties)).unwrap();
        writer.write(&batch).unwrap();
        let bytes = Bytes::from(writer.into_inner().unwrap());
        let file = SerializedFileReader::new(bytes.clone()).unwrap();
        let column = file.metadata().row_group(0).column(0);
        let page = read_compressed_chunk(&bytes, column)
            .unwrap()
            .into_iter()
            .find(LazyParquetPage::is_data_page)
            .unwrap();
        assert!(page.null_count.is_none());
        let array = new_page_array(
            page,
            None,
            None,
            column.column_descr_ptr(),
            DType::Primitive(PType::I32, Nullability::Nullable),
            ReaderOptions::default(),
            Arc::new(ScanMetrics::default()),
        )
        .unwrap();
        let Validity::Array(valid) = array.validity().unwrap() else {
            panic!("mixed validity");
        };
        assert!(!matches!(
            valid.statistics().get(Stat::Sum),
            Precision::Exact(_)
        ));
        for function in [
            Max.bind(Default::default()),
            Min.bind(Default::default()),
            MinMax.bind(Default::default()),
        ] {
            let kernel = session
                .aggregate_fns()
                .find_aggregate_kernel(valid.encoding_id(), function.id())
                .unwrap();
            let result = kernel
                .aggregate(&function, &valid, &mut ctx)
                .unwrap()
                .unwrap();
            let expected = if function.is::<Max>() {
                Scalar::bool(true, Nullability::Nullable)
            } else if function.is::<Min>() {
                Scalar::bool(false, Nullability::Nullable)
            } else {
                Scalar::struct_(
                    function.return_dtype(valid.dtype()).unwrap(),
                    vec![
                        Scalar::bool(false, Nullability::NonNullable),
                        Scalar::bool(true, Nullability::NonNullable),
                    ],
                )
            };
            assert_eq!(result, expected);
        }
        let exposed = valid.as_::<PageValidity>().data().exposed.get().unwrap();
        assert!(!matches!(
            exposed.statistics().get(Stat::Sum),
            Precision::Exact(_)
        ));
        let bits = valid.execute::<BoolArray>(&mut ctx).unwrap();
        for (i, value) in expected.iter().enumerate() {
            assert_eq!(bits.to_bit_buffer().value(i), value.is_some());
        }
    }

    #[test]
    fn whole_page_header_counts_seed_standard_bounds_without_exposure() {
        let session = VortexSession::default();
        register_kernels(&session);
        let mut ctx = session.create_execution_ctx();
        let values = (0..97)
            .map(|i| (i % 3 != 1).then_some(i))
            .collect::<Vec<_>>();
        let count = values.iter().filter(|v| v.is_some()).count();
        let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "v",
            arrow_schema::DataType::Int32,
            true,
        )]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(values))],
        )
        .unwrap();
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            let properties = WriterProperties::builder()
                .set_writer_version(version)
                .set_statistics_enabled(EnabledStatistics::Page)
                .set_write_page_header_statistics(true)
                .set_dictionary_enabled(false)
                .set_compression(Compression::ZSTD(Default::default()))
                .build();
            let mut writer =
                ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), Some(properties)).unwrap();
            writer.write(&batch).unwrap();
            let bytes = Bytes::from(writer.into_inner().unwrap());
            let file = SerializedFileReader::new(bytes.clone()).unwrap();
            let column = file.metadata().row_group(0).column(0);
            let page = read_compressed_chunk(&bytes, column)
                .unwrap()
                .into_iter()
                .find(LazyParquetPage::is_data_page)
                .unwrap();
            let shared = Arc::clone(&page.shared);
            let array = new_page_array(
                page,
                None,
                None,
                column.column_descr_ptr(),
                DType::Primitive(PType::I32, Nullability::Nullable),
                ReaderOptions::default(),
                Arc::new(ScanMetrics::default()),
            )
            .unwrap();
            let Validity::Array(valid) = array.validity().unwrap() else {
                panic!("mixed validity");
            };
            assert_eq!(
                valid.statistics().get_as::<u64>(Stat::Sum),
                Precision::exact(u64::try_from(count).unwrap())
            );
            assert_eq!(
                valid.statistics().get_as::<bool>(Stat::Min),
                Precision::exact(false)
            );
            assert_eq!(
                valid.statistics().get_as::<bool>(Stat::Max),
                Precision::exact(true)
            );
            for function in [
                Min.bind(Default::default()),
                Max.bind(Default::default()),
                MinMax.bind(Default::default()),
            ] {
                let kernel = session
                    .aggregate_fns()
                    .find_aggregate_kernel(valid.encoding_id(), function.id())
                    .unwrap();
                let result = kernel
                    .aggregate(&function, &valid, &mut ctx)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    result.dtype(),
                    &function.return_dtype(valid.dtype()).unwrap()
                );
                assert!(!result.is_null());
            }
            assert!(shared.decompressed.get().is_none());
            assert!(valid.as_::<PageValidity>().data().exposed.get().is_none());
            assert!(!matches!(
                valid.slice(1..5).unwrap().statistics().get(Stat::Sum),
                Precision::Exact(_)
            ));
        }
    }
}
