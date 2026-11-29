// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Prepared-set dictionary pushdown from vortex-data/vortex c3c70274c510.
//! Register through the session until the pinned Vortex revision includes this rule.

use vortex::array::AnyColumnar;
use vortex::array::ArrayRef;
use vortex::array::ArrayView;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;
use vortex::array::VTable;
use vortex::array::arrays::ConstantArray;
use vortex::array::arrays::Dict;
use vortex::array::arrays::DictArray;
use vortex::array::arrays::Filter;
use vortex::array::arrays::ScalarFn;
use vortex::array::arrays::ScalarFnArray;
use vortex::array::arrays::dict::DictArrayExt;
use vortex::array::arrays::dict::DictArraySlotsExt;
use vortex::array::arrays::scalar_fn::AnyScalarFn;
use vortex::array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex::array::builtins::ArrayBuiltins;
use vortex::array::matcher::Matcher;
use vortex::array::optimizer::ArrayOptimizer;
use vortex::array::optimizer::kernels::ArrayKernelsExt;
use vortex::array::optimizer::rules::ArrayParentReduceRule;
use vortex::array::require_input;
use vortex::dtype::DType;
use vortex::error::VortexResult;
use vortex::error::vortex_panic;
use vortex::functions::list_contains::ListContains;
use vortex::functions::list_contains::PreparedSet;
use vortex::scalar::Scalar;
use vortex::scalar_fn::Arity;
use vortex::scalar_fn::ChildName;
use vortex::scalar_fn::ExecutionArgs;
use vortex::scalar_fn::ScalarFnExecutionResult;
use vortex::scalar_fn::ScalarFnId;
use vortex::scalar_fn::ScalarFnVTable;
use vortex::scalar_fn::TypedScalarFnInstance;
use vortex::session::VortexSession;

pub(super) fn register(session: &VortexSession) {
    let kernels = session.kernels();
    // Scan filters execute directly, without a recursive session optimization pass.
    kernels.register_reduce_parent_rule(ListContains, Dict, &DictionaryMembershipRule);
    if !kernels.has_execute_parent(ListContains.id(), Dict.id()) {
        kernels.register_execute_parent(ListContains.id(), Dict.id(), &[execute]);
    }
    if !kernels.has_execute_parent(ListContains.id(), Filter.id()) {
        kernels.register_execute_parent(ListContains.id(), Filter.id(), &[execute_filtered]);
    }
}

#[derive(Debug)]
struct DictionaryMembershipRule;

impl ArrayParentReduceRule<Dict> for DictionaryMembershipRule {
    type Parent = AnyScalarFn;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, Dict>,
        parent: ArrayView<'_, ScalarFn>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        reduce(array.as_ref(), parent.as_ref(), child_idx)
    }
}

fn execute_filtered(
    child: &ArrayRef,
    parent: &ArrayRef,
    child_idx: usize,
    _ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    if child_idx != 1 {
        return Ok(None);
    }
    let Some(parent) = parent.as_opt::<ScalarFn>() else {
        return Ok(None);
    };
    let Some(options) = parent.scalar_fn().as_opt::<ListContains>() else {
        return Ok(None);
    };
    let list = parent.get_child(0);
    if PreparedSet::set_of(list).is_none() {
        return Ok(None);
    }
    Ok(Some(
        ScalarFnArray::try_new(
            TypedScalarFnInstance::new(SelectedMembership, *options).erased(),
            [list.clone(), child.clone()],
        )?
        .into_array(),
    ))
}

#[derive(Clone)]
struct SelectedMembership;

#[derive(Debug)]
struct DictionaryOrColumnar;
impl Matcher for DictionaryOrColumnar {
    type Match<'a> = &'a ArrayRef;
    fn try_match(array: &ArrayRef) -> Option<Self::Match<'_>> {
        (array.is::<Dict>() || array.is::<AnyColumnar>()).then_some(array)
    }
}

impl ScalarFnVTable for SelectedMembership {
    type Options = <ListContains as ScalarFnVTable>::Options;
    fn id(&self) -> ScalarFnId {
        ScalarFnId::new_static("vortex.parquet.selected-membership")
    }
    fn arity(&self, _: &Self::Options) -> Arity {
        Arity::Exact(2)
    }
    fn child_name(&self, _: &Self::Options, i: usize) -> ChildName {
        if i == 0 { "list" } else { "needles" }.into()
    }
    fn return_dtype(&self, options: &Self::Options, inputs: &[DType]) -> VortexResult<DType> {
        ListContains.return_dtype(options, inputs)
    }
    fn execute(
        &self,
        _: &Self::Options,
        _: &dyn ExecutionArgs,
        _: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        vortex_panic!("selected membership uses incremental execute_step")
    }
    fn execute_step(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        // The scheduler stops at Dict when the selected page exposes it, or at a columnar
        // fallback. It never has to flatten a useful dictionary to satisfy this request.
        require_input!(args, 1 => DictionaryOrColumnar);
        let list = args.get(0)?;
        let needles = args.get(1)?;
        let parent = ListContains::try_new_opts(list, needles.clone(), *options)?.into_array();
        Ok(ScalarFnExecutionResult::done(
            reduce(&needles, &parent, 1)?.unwrap_or(parent),
        ))
    }
    fn is_strict(&self, options: &Self::Options) -> bool {
        ListContains.is_strict(options)
    }
    fn is_infallible(&self, options: &Self::Options) -> bool {
        ListContains.is_infallible(options)
    }
}

fn execute(
    child: &ArrayRef,
    parent: &ArrayRef,
    child_idx: usize,
    _ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    reduce(child, parent, child_idx)
}

fn reduce(child: &ArrayRef, parent: &ArrayRef, child_idx: usize) -> VortexResult<Option<ArrayRef>> {
    if child_idx != 1 {
        return Ok(None);
    }
    let Some(needles) = child.as_opt::<Dict>() else {
        return Ok(None);
    };
    let Some(parent) = parent.as_opt::<ScalarFn>() else {
        return Ok(None);
    };
    let Some(options) = parent.scalar_fn().as_opt::<ListContains>() else {
        return Ok(None);
    };
    let list = parent.get_child(0);
    let Some(set) = PreparedSet::set_of(list) else {
        return Ok(None);
    };
    // Non-SQL empty membership answers false even for null codes; a dictionary would mask it.
    if set.is_empty() && !options.sql_null_semantics {
        return Ok(Some(
            ConstantArray::new(
                Scalar::bool(false, parent.dtype().nullability()),
                needles.len(),
            )
            .into_array(),
        ));
    }
    let values = needles.values();
    let codes = needles.codes();
    if values.len() > codes.len() {
        return Ok(None);
    }
    // Slicing retains the prepared set's shared allocation instead of preparing it again.
    let values =
        ListContains::try_new_opts(list.slice(0..values.len())?, values.clone(), *options)?
            .into_array()
            .optimize()?;
    // SAFETY: codes are unchanged and each original dictionary value has one result.
    let result = unsafe {
        DictArray::new_unchecked(codes.clone(), values)
            .set_all_values_referenced(needles.has_all_values_referenced())
    }
    .into_array();
    if result.dtype() == parent.dtype() {
        Ok(Some(result))
    } else {
        result.cast(parent.dtype().clone()).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use vortex::VortexSessionDefault;
    use vortex::array::ExecutionStep;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::BoolArray;
    use vortex::array::arrays::PrimitiveArray;
    use vortex::array::arrays::bool::BoolArrayExt;
    use vortex::dtype::Nullability;
    use vortex::dtype::PType;
    use vortex::functions::list_contains::ListContainsOptions;
    use vortex::mask::Mask;

    use super::*;

    #[test]
    fn filtered_membership_step_requests_needles_without_running_the_filter() {
        let session = VortexSession::default();
        register(&session);
        let mut ctx = session.create_execution_ctx();
        let needles = PrimitiveArray::from_iter(0i32..32)
            .into_array()
            .filter(Mask::from_indices(32, (0..32).step_by(2)))
            .unwrap();
        let set = Scalar::list(
            DType::Primitive(PType::I32, Nullability::NonNullable),
            vec![Scalar::from(2i32), Scalar::from(8i32)],
            Nullability::NonNullable,
        );
        let parent = ListContains::try_new_opts(
            ConstantArray::new(set, needles.len()).into_array(),
            needles.clone(),
            ListContainsOptions {
                sql_null_semantics: true,
                ..Default::default()
            },
        )
        .unwrap()
        .into_array()
        .optimize()
        .unwrap();
        let deferred = execute_filtered(&needles, &parent, 1, &mut ctx)
            .unwrap()
            .unwrap();
        let (_, step) = ScalarFn::execute(deferred.clone().downcast::<ScalarFn>(), &mut ctx)
            .unwrap()
            .into_parts();
        assert!(matches!(step, ExecutionStep::ExecuteSlot(1, _)));
        let result = deferred.execute::<BoolArray>(&mut ctx).unwrap();
        for row in 0..16 {
            assert_eq!(result.to_bit_buffer().value(row), row == 1 || row == 4);
        }
    }
}
