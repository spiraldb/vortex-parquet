// SPDX-License-Identifier: Apache-2.0

//! Prepare the small Boolean value table before deciding whether codes need decoding.

use vortex::array::EmptyArrayData;
use vortex::array::ProbeState;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::DictArray;
use vortex::array::require_child;

use super::*;

const CODES: usize = 0;
const VALUES: usize = 1;
const CODE_VALIDITY: usize = 2;
const VALUE_VALIDITY: usize = 3;

/// Keep the pending Take opaque until its index validity is ready. Returning a Dict here
/// would let a surrounding native FillNull search/execute the whole encoded value source.
pub(super) fn take(indices: &ArrayRef, values: &ArrayRef) -> VortexResult<ArrayRef> {
    Array::try_from_parts(ArrayParts::new(
        PrepareTake,
        values
            .dtype()
            .union_nullability(indices.dtype().nullability()),
        indices.len(),
        EmptyArrayData,
        [
            Some(indices.clone()),
            Some(values.clone()),
            Some(indices.validity()?.to_array(indices.len())),
        ]
        .into_iter()
        .collect::<ArraySlots>(),
    ))
    .map(IntoArray::into_array)
}

#[derive(Clone, Debug)]
pub(super) struct PrepareTake;

impl VTable for PrepareTake {
    type TypedArrayData = EmptyArrayData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;
    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.parquet.prepare-take");
        *ID
    }
    fn validate(
        &self,
        _: &EmptyArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(slots.len() == 3, "prepared Take slot count");
        let indices = slots[CODES]
            .as_ref()
            .ok_or_else(|| vortex_err!("missing indices"))?;
        let values = slots[VALUES]
            .as_ref()
            .ok_or_else(|| vortex_err!("missing source"))?;
        let validity = slots[CODE_VALIDITY]
            .as_ref()
            .ok_or_else(|| vortex_err!("missing validity"))?;
        vortex_ensure!(
            indices.is::<Primitive>()
                && indices.len() == len
                && indices.dtype().is_nullable()
                && indices.dtype().as_ptype().is_int()
                && values.is::<HybridCodes>()
                && *dtype
                    == values
                        .dtype()
                        .union_nullability(indices.dtype().nullability())
                && validity.len() == len
                && *validity.dtype() == DType::Bool(Nullability::NonNullable),
            "prepared Take types and shape"
        );
        Ok(())
    }
    fn nbuffers(_: ArrayView<'_, Self>) -> usize {
        0
    }
    fn buffer(_: ArrayView<'_, Self>, _: usize) -> BufferHandle {
        vortex_panic!("prepared Take has no buffers")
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
    fn slot_name(_: ArrayView<'_, Self>, slot: usize) -> String {
        match slot {
            CODES => "indices",
            VALUES => "source",
            CODE_VALIDITY => "index_validity",
            _ => vortex_panic!("invalid Take slot"),
        }
        .to_owned()
    }
    fn execute(a: Array<Self>, _: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        require_validity!(a, CODE_VALIDITY);
        let indices = a.slots()[CODES]
            .as_ref()
            .vortex_expect("indices slot")
            .as_::<Primitive>();
        let mask = ready_mask(
            &Validity::Array(
                a.slots()[CODE_VALIDITY]
                    .as_ref()
                    .vortex_expect("index validity")
                    .clone(),
            ),
            a.len(),
        );
        let indices = PrimitiveArray::from_buffer_handle(
            indices.buffer_handle().clone(),
            indices.ptype(),
            Validity::from_mask(mask, indices.dtype().nullability()),
        )
        .into_array();
        let source = a.slots()[VALUES].as_ref().vortex_expect("source slot");
        Ok(ExecutionResult::done(
            <HybridCodes as TakeReduce>::take(source.as_::<HybridCodes>(), &indices)?
                .vortex_expect("ready Take selection"),
        ))
    }
}
impl ValidityVTable<PrepareTake> for PrepareTake {
    fn validity(a: ArrayView<'_, Self>) -> VortexResult<Validity> {
        take_dictionary(a)?.validity()
    }
}
fn take_dictionary(a: ArrayView<'_, PrepareTake>) -> VortexResult<ArrayRef> {
    DictArray::try_new(
        a.slots()[CODES]
            .as_ref()
            .vortex_expect("indices slot")
            .clone(),
        a.slots()[VALUES]
            .as_ref()
            .vortex_expect("source slot")
            .clone(),
    )
    .map(IntoArray::into_array)
}
impl OperationsVTable<PrepareTake> for PrepareTake {
    type ProbeState = ();
    fn probe_scalar(
        state: &mut ProbeState<'_, Self>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::scalar_at(state.array(), index, ctx)
    }
    fn scalar_at(
        a: ArrayView<'_, Self>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        take_dictionary(a)?.execute_scalar(index, ctx)
    }
}

#[derive(Clone, Debug)]
pub(super) struct PrepareBoolDict;

fn dictionary(a: ArrayView<'_, PrepareBoolDict>) -> VortexResult<ArrayRef> {
    DictArray::try_new(
        a.slots()[CODES]
            .as_ref()
            .vortex_expect("codes slot")
            .clone(),
        a.slots()[VALUES]
            .as_ref()
            .vortex_expect("values slot")
            .clone(),
    )
    .map(IntoArray::into_array)
}

pub(super) fn prepare(codes: &ArrayRef, parent: &ArrayRef) -> VortexResult<ArrayRef> {
    // execute_parent may receive a suspended Dict whose active codes slot is absent.
    // The separately supplied child is the current physical codes representation.
    let dict = parent.as_::<Dict>();
    Array::try_from_parts(ArrayParts::new(
        PrepareBoolDict,
        parent.dtype().clone(),
        parent.len(),
        EmptyArrayData,
        [
            Some(codes.clone()),
            Some(dict.values().clone()),
            validity_to_child(&codes.validity()?, parent.len()),
            None,
        ]
        .into_iter()
        .collect::<ArraySlots>(),
    ))
    .map(IntoArray::into_array)
}

impl VTable for PrepareBoolDict {
    type TypedArrayData = EmptyArrayData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;
    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.parquet.prepare-bool-dict");
        *ID
    }
    fn validate(
        &self,
        _: &EmptyArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(slots.len() == 4, "prepared dictionary slot count");
        let codes = slots[CODES]
            .as_ref()
            .ok_or_else(|| vortex_err!("missing codes"))?;
        let values = slots[VALUES]
            .as_ref()
            .ok_or_else(|| vortex_err!("missing values"))?;
        vortex_ensure!(
            codes.is::<HybridCodes>()
                && codes.len() == len
                && matches!(values.dtype(), DType::Bool(_)),
            "prepared Boolean dictionary types"
        );
        vortex_ensure!(
            *dtype
                == values
                    .dtype()
                    .union_nullability(codes.dtype().nullability()),
            "prepared Boolean dictionary dtype"
        );
        for (slot, length) in [(CODE_VALIDITY, len), (VALUE_VALIDITY, values.len())] {
            vortex_ensure!(
                slots[slot]
                    .as_ref()
                    .is_none_or(|a| a.len() == length
                        && *a.dtype() == DType::Bool(Nullability::NonNullable)),
                "prepared dictionary validity shape"
            );
        }
        Ok(())
    }
    fn nbuffers(_: ArrayView<'_, Self>) -> usize {
        0
    }
    fn buffer(_: ArrayView<'_, Self>, _: usize) -> BufferHandle {
        vortex_panic!("prepared dictionary has no buffers")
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
    fn slot_name(_: ArrayView<'_, Self>, slot: usize) -> String {
        match slot {
            CODES => "codes",
            VALUES => "values",
            CODE_VALIDITY => "code_validity",
            VALUE_VALIDITY => "value_validity",
            _ => vortex_panic!("invalid prepared slot"),
        }
        .to_owned()
    }
    fn execute(a: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        if a.is_empty() {
            return Ok(ExecutionResult::done(Canonical::empty(a.dtype())));
        }
        let codes = a.slots()[CODES].as_ref().vortex_expect("codes slot");
        let code_validity = child_to_validity(
            a.slots()[CODE_VALIDITY].as_ref(),
            codes.dtype().nullability(),
        );
        let present =
            if let Some(value) = summary::prepare_bound(&code_validity, a.len(), false, ctx)? {
                value
            } else {
                require_validity!(a, CODE_VALIDITY);
                summary::prepare_bound(&code_validity, a.len(), false, ctx)?
                    .vortex_expect("canonical Boolean presence bound")
            };
        if !present {
            return Ok(ExecutionResult::done(ConstantArray::new(
                Scalar::null(a.dtype().as_nullable()),
                a.len(),
            )));
        }
        let a = require_child!(a, a.slots()[VALUES].as_ref().vortex_expect("values slot"), VALUES => AnyColumnar);
        let values = a.slots()[VALUES].as_ref().vortex_expect("values slot");
        let values = if let Some(table) = values.as_opt::<Bool>() {
            let validity = if let Some(validity) = a.slots()[VALUE_VALIDITY].as_ref() {
                require_validity!(a, VALUE_VALIDITY);
                Validity::from_mask(
                    ready_mask(&Validity::Array(validity.clone()), table.len()),
                    table.dtype().nullability(),
                )
            } else {
                let validity = table.validity()?;
                if let Some(validity_array) = validity.as_array()
                    && !validity_array.is::<AnyColumnar>()
                {
                    let mut slots = a.slots().iter().cloned().collect::<ArraySlots>();
                    slots[VALUE_VALIDITY] = Some(validity_array.clone());
                    return Ok(ExecutionResult::done(Array::try_from_parts(
                        ArrayParts::new(
                            PrepareBoolDict,
                            a.dtype().clone(),
                            a.len(),
                            EmptyArrayData,
                            slots,
                        ),
                    )?));
                }
                Validity::from_mask(
                    ready_mask(&validity, table.len()),
                    table.dtype().nullability(),
                )
            };
            BoolArray::new(table.to_bit_buffer(), validity).into_array()
        } else {
            values.clone()
        };
        let codes = a.slots()[CODES].as_ref().vortex_expect("codes slot");
        let mut data = state(codes.as_::<HybridCodes>());
        data.validity = code_validity;
        let codes = build(data, codes.dtype().clone(), a.len())?;
        Ok(ExecutionResult::done(DictArray::try_new(codes, values)?))
    }
}

/// Suspend only the validity proof; the encoded code payload stays untouched.
pub(super) fn cast(codes: &ArrayRef, dtype: &DType) -> VortexResult<ArrayRef> {
    Array::try_from_parts(ArrayParts::new(
        PrepareCast,
        dtype.clone(),
        codes.len(),
        EmptyArrayData,
        [
            Some(codes.clone()),
            None,
            validity_to_child(&codes.validity()?, codes.len()),
        ]
        .into_iter()
        .collect::<ArraySlots>(),
    ))
    .map(IntoArray::into_array)
}

#[derive(Clone, Debug)]
struct PrepareCast;
impl VTable for PrepareCast {
    type TypedArrayData = EmptyArrayData;
    type OperationsVTable = Self;
    type ValidityVTable = Self;
    fn id(&self) -> ArrayId {
        static ID: CachedId = CachedId::new("vortex.parquet.prepare-code-cast");
        *ID
    }
    fn validate(
        &self,
        _: &EmptyArrayData,
        dtype: &DType,
        len: usize,
        slots: &[Option<ArrayRef>],
    ) -> VortexResult<()> {
        vortex_ensure!(slots.len() == 3, "prepared cast slots");
        let codes = slots[CODES].as_ref().vortex_expect("cast codes");
        vortex_ensure!(
            codes.is::<HybridCodes>()
                && codes.len() == len
                && dtype.is_unsigned_int()
                && !dtype.is_nullable()
                && dtype.as_ptype().bit_width() >= codes.dtype().as_ptype().bit_width(),
            "prepared code cast types"
        );
        vortex_ensure!(
            slots[CODE_VALIDITY].as_ref().is_none_or(
                |a| a.len() == len && *a.dtype() == DType::Bool(Nullability::NonNullable)
            ),
            "cast validity"
        );
        Ok(())
    }
    fn nbuffers(_: ArrayView<'_, Self>) -> usize {
        0
    }
    fn buffer(_: ArrayView<'_, Self>, _: usize) -> BufferHandle {
        vortex_panic!("cast owns slots")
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
    fn slot_name(_: ArrayView<'_, Self>, slot: usize) -> String {
        if slot == CODES { "codes" } else { "validity" }.to_owned()
    }
    fn execute(a: Array<Self>, ctx: &mut ExecutionCtx) -> VortexResult<ExecutionResult> {
        let codes = a.slots()[CODES].as_ref().vortex_expect("cast codes");
        let validity = child_to_validity(
            a.slots()[CODE_VALIDITY].as_ref(),
            codes.dtype().nullability(),
        );
        let valid = if let Some(value) = summary::prepare_bound(&validity, a.len(), true, ctx)? {
            value
        } else {
            require_validity!(a, CODE_VALIDITY);
            summary::prepare_bound(&validity, a.len(), true, ctx)?.vortex_expect("ready cast proof")
        };
        vortex_ensure!(valid, "cannot cast NULL codes to nonnullable");
        let mut data = state(codes.as_::<HybridCodes>());
        data.validity = Validity::NonNullable;
        Ok(ExecutionResult::done(build(
            data,
            a.dtype().clone(),
            a.len(),
        )?))
    }
}
impl ValidityVTable<PrepareCast> for PrepareCast {
    fn validity(_: ArrayView<'_, Self>) -> VortexResult<Validity> {
        Ok(Validity::NonNullable)
    }
}
impl OperationsVTable<PrepareCast> for PrepareCast {
    type ProbeState = ();
    fn scalar_at(
        a: ArrayView<'_, Self>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        a.slots()[CODES]
            .as_ref()
            .vortex_expect("cast codes")
            .execute_scalar(index, ctx)?
            .cast(a.dtype())
    }
}

impl ValidityVTable<PrepareBoolDict> for PrepareBoolDict {
    fn validity(a: ArrayView<'_, Self>) -> VortexResult<Validity> {
        dictionary(a)?.validity()
    }
}
impl OperationsVTable<PrepareBoolDict> for PrepareBoolDict {
    type ProbeState = ();
    fn probe_scalar(
        state: &mut ProbeState<'_, Self>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::scalar_at(state.array(), index, ctx)
    }
    fn scalar_at(
        a: ArrayView<'_, Self>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        dictionary(a)?.execute_scalar(index, ctx)
    }
}

#[cfg(test)]
mod tests {
    use vortex::VortexSessionDefault;
    use vortex::array::ExecutionStep;
    use vortex::array::VortexSessionExecute;
    use vortex::scalar_fn::builtin::operators::CompareMode;
    use vortex::scalar_fn::builtin::operators::CompareOperator;

    use super::*;

    fn input() -> ArrayRef {
        codes(
            Bytes::from(vec![0x80, 0x02, 0, 0x80, 0x02, 1]),
            1,
            256,
            2,
            None,
            false,
        )
        .unwrap()
    }

    #[test]
    fn constant_boolean_table_is_prepared_without_parsing_codes() {
        let session = VortexSession::default();
        register(&session);
        let mut ctx = session.create_execution_ctx();
        let codes = input();
        let source = Arc::clone(&codes.as_::<HybridCodes>().data().source);
        let table = BoolArray::from_iter([true, true])
            .into_array()
            .not()
            .unwrap();
        assert!(!table.is::<AnyColumnar>());
        let dict = DictArray::try_new(codes.clone(), table)
            .unwrap()
            .into_array();
        let prepared = map_code_runs(&codes, &dict, 0, &mut ctx).unwrap().unwrap();
        assert!(prepared.is::<PrepareBoolDict>());
        let (_, step) =
            PrepareBoolDict::execute(prepared.clone().downcast::<PrepareBoolDict>(), &mut ctx)
                .unwrap()
                .into_parts();
        assert!(matches!(step, ExecutionStep::ExecuteSlot(VALUES, _)));
        assert!(source.index.get().is_none());
        let result = prepared.execute::<BoolArray>(&mut ctx).unwrap();
        assert_eq!(result.len(), 256);
        assert_eq!(result.to_bit_buffer().true_count(), 0);
        assert!(source.index.get().is_none());
        assert_eq!(source.canonical_rows.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn all_null_codes_skip_an_unused_failing_boolean_table() {
        let session = VortexSession::default();
        let mut ctx = session.create_execution_ctx();
        let codes = codes(Bytes::new(), 0, 32, 1, Some(vec![false; 32]), true).unwrap();
        let table = PrimitiveArray::from_iter([1000i16])
            .into_array()
            .cast(DType::Primitive(PType::I8, Nullability::NonNullable))
            .unwrap()
            .compare(
                ConstantArray::new(0i8, 1).into_array(),
                CompareOperator::Gt,
                CompareMode::TOTAL_ORDER,
            )
            .unwrap();
        assert!(table.clone().execute::<BoolArray>(&mut ctx).is_err());
        let dict = DictArray::try_new(codes, table).unwrap().into_array();
        let prepared = prepare(dict.as_::<Dict>().codes(), &dict).unwrap();
        let (result, step) =
            PrepareBoolDict::execute(prepared.downcast::<PrepareBoolDict>(), &mut ctx)
                .unwrap()
                .into_parts();
        assert!(matches!(step, ExecutionStep::Done));
        assert!(result.as_constant().unwrap().is_null());
        assert_eq!(result.len(), 32);
    }

    #[test]
    fn lazy_table_validity_is_scheduled_and_declared_nullability_survives() {
        let session = VortexSession::default();
        register(&session);
        let mut ctx = session.create_execution_ctx();
        let codes = input();
        let source = Arc::clone(&codes.as_::<HybridCodes>().data().source);
        let valid = BoolArray::from_iter([false, false])
            .into_array()
            .not()
            .unwrap();
        let table =
            BoolArray::new(BitBuffer::from(vec![true, true]), Validity::Array(valid)).into_array();
        let dict = DictArray::try_new(codes.clone(), table)
            .unwrap()
            .into_array();
        let prepared = map_code_runs(&codes, &dict, 0, &mut ctx).unwrap().unwrap();
        let (prepared, step) =
            PrepareBoolDict::execute(prepared.downcast::<PrepareBoolDict>(), &mut ctx)
                .unwrap()
                .into_parts();
        assert!(matches!(step, ExecutionStep::Done));
        let (_, step) =
            PrepareBoolDict::execute(prepared.clone().downcast::<PrepareBoolDict>(), &mut ctx)
                .unwrap()
                .into_parts();
        assert!(matches!(
            step,
            ExecutionStep::ExecuteSlot(VALUE_VALIDITY, _)
        ));
        assert!(source.index.get().is_none());
        let result = prepared.execute::<BoolArray>(&mut ctx).unwrap();
        assert_eq!(result.dtype(), &DType::Bool(Nullability::Nullable));
        assert_eq!(result.to_bit_buffer().true_count(), 256);
        assert!(source.index.get().is_none());
    }
}
