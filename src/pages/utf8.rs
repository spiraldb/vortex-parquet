// SPDX-License-Identifier: Apache-2.0

//! Referenced-only UTF8 validation after the executor gathers binary dictionary values.

use std::fmt;

use vortex::array::AnyColumnar;
use vortex::array::ArrayRef;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;
use vortex::array::arrays::Bool;
use vortex::array::arrays::ScalarFnArray;
use vortex::array::arrays::VarBinView;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::arrays::bool::BoolArrayExt;
use vortex::array::arrays::varbinview::BinaryView;
use vortex::array::require_input;
use vortex::array::validity::Validity;
use vortex::buffer::Buffer;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::error::VortexResult;
use vortex::error::vortex_ensure;
use vortex::error::vortex_panic;
use vortex::scalar_fn::Arity;
use vortex::scalar_fn::ChildName;
use vortex::scalar_fn::ExecutionArgs;
use vortex::scalar_fn::ScalarFnExecutionResult;
use vortex::scalar_fn::ScalarFnId;
use vortex::scalar_fn::ScalarFnVTable;
use vortex::scalar_fn::TypedScalarFnInstance;

pub(super) fn validate_selected(binary: ArrayRef, dtype: &DType) -> VortexResult<ArrayRef> {
    ScalarFnArray::try_new(
        TypedScalarFnInstance::new(
            ValidateUtf8,
            Options {
                dtype: dtype.clone(),
                prepared_validity: false,
            },
        )
        .erased(),
        [binary],
    )
    .map(IntoArray::into_array)
}

#[derive(Clone)]
struct ValidateUtf8;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Options {
    dtype: DType,
    prepared_validity: bool,
}

impl fmt::Display for Options {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.dtype.fmt(f)
    }
}

impl ScalarFnVTable for ValidateUtf8 {
    type Options = Options;

    fn id(&self) -> ScalarFnId {
        ScalarFnId::new_static("vortex.parquet.validate-selected-utf8")
    }

    fn arity(&self, options: &Options) -> Arity {
        Arity::Exact(1 + usize::from(options.prepared_validity))
    }

    fn child_name(&self, _: &Options, index: usize) -> ChildName {
        if index == 0 { "binary" } else { "validity" }.into()
    }

    fn return_dtype(&self, options: &Options, args: &[DType]) -> VortexResult<DType> {
        let dtype = &options.dtype;
        vortex_ensure!(
            dtype.is_utf8()
                && args.len() == 1 + usize::from(options.prepared_validity)
                && matches!(args.first(), Some(DType::Binary(_)))
                && args[0].nullability() == dtype.nullability()
                && (!options.prepared_validity || args[1] == DType::Bool(Nullability::NonNullable)),
            "UTF8 validation requires Binary input with matching nullability"
        );
        Ok(dtype.clone())
    }

    fn execute(
        &self,
        _: &Options,
        _: &dyn ExecutionArgs,
        _: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        vortex_panic!("UTF8 validation uses incremental execute_step")
    }

    fn execute_step(
        &self,
        options: &Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        require_input!(args, 0 => VarBinView);
        let binary = args.get(0)?;
        let validity = if options.prepared_validity {
            require_input!(args, 1 => AnyColumnar);
            ready_validity(&args.get(1)?)
        } else {
            let validity = binary.validity()?;
            if let Validity::Array(mask) = &validity {
                if !mask.is::<AnyColumnar>() {
                    return Ok(ScalarFnExecutionResult::done(
                        ScalarFnArray::try_new(
                            TypedScalarFnInstance::new(
                                ValidateUtf8,
                                Options {
                                    dtype: options.dtype.clone(),
                                    prepared_validity: true,
                                },
                            )
                            .erased(),
                            [binary, mask.clone()],
                        )?
                        .into_array(),
                    ));
                }
                ready_validity(mask)
            } else {
                validity
            }
        };
        // The scheduler gathers Binary first. The unreferenced dictionary entries are absent
        // from these views and therefore cannot cause an otherwise-unused UTF8 error.
        let parts = binary.downcast::<VarBinView>().into_data_parts();
        let views = Buffer::<BinaryView>::from_byte_buffer(parts.views.as_host().clone());
        let buffers = parts
            .buffers
            .iter()
            .map(|buffer| buffer.as_host().clone())
            .collect::<Vec<_>>()
            .into();
        Ok(ScalarFnExecutionResult::done(
            VarBinViewArray::try_new(views, buffers, options.dtype.clone(), validity, ctx)?
                .into_array(),
        ))
    }

    fn is_strict(&self, _: &Options) -> bool {
        true
    }
}

fn ready_validity(array: &ArrayRef) -> Validity {
    if let Some(scalar) = array.as_constant() {
        if scalar.as_bool().value() == Some(true) {
            Validity::AllValid
        } else {
            Validity::AllInvalid
        }
    } else {
        Validity::from(array.as_::<Bool>().to_bit_buffer())
    }
}

#[cfg(test)]
mod tests {
    use vortex::VortexSessionDefault;
    use vortex::array::Canonical;
    use vortex::array::ExecutionStep;
    use vortex::array::VTable;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::BoolArray;
    use vortex::array::arrays::ScalarFn;
    use vortex::array::builtins::ArrayBuiltins;
    use vortex::buffer::BitBuffer;
    use vortex::session::VortexSession;

    use super::*;

    #[test]
    fn lazy_validity_is_scheduled_before_utf8_validation() {
        let session = VortexSession::default();
        let mut ctx = session.create_execution_ctx();
        let values = VarBinViewArray::from_iter_bin([b"valid".as_slice(), &[0xff]]);
        let parts = values.into_data_parts();
        let lazy = BoolArray::new(BitBuffer::from(vec![false, true]), Validity::NonNullable)
            .into_array()
            .not()
            .unwrap();
        assert!(!lazy.is::<AnyColumnar>());
        let binary = VarBinViewArray::new_handle(
            parts.views,
            parts.buffers,
            DType::Binary(Nullability::Nullable),
            Validity::Array(lazy),
        )
        .into_array();
        let expression = validate_selected(binary, &DType::Utf8(Nullability::Nullable)).unwrap();
        let (prepared, step) = ScalarFn::execute(expression.downcast::<ScalarFn>(), &mut ctx)
            .unwrap()
            .into_parts();
        assert!(matches!(step, ExecutionStep::Done));
        assert_eq!(prepared.slots().len(), 2);
        let (_, step) = ScalarFn::execute(prepared.clone().downcast::<ScalarFn>(), &mut ctx)
            .unwrap()
            .into_parts();
        assert!(matches!(step, ExecutionStep::ExecuteSlot(1, _)));
        let actual = prepared
            .execute::<Canonical>(&mut ctx)
            .unwrap()
            .into_array();
        assert_eq!(actual.dtype(), &DType::Utf8(Nullability::Nullable));
        assert_eq!(actual.len(), 2);
        let first = actual.execute_scalar(0, &mut ctx).unwrap();
        assert_eq!(first.as_utf8().value().unwrap().as_str(), "valid");
        assert!(actual.execute_scalar(1, &mut ctx).unwrap().is_null());
    }
}
