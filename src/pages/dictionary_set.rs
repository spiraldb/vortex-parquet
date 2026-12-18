// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Expose dictionaries to Vortex's membership rules after filtering a page.

use vortex::array::ArrayRef;
use vortex::array::ExecutionCtx;
use vortex::array::IntoArray;
use vortex::array::VTable;
use vortex::array::arrays::Dict;
use vortex::array::arrays::Filter;
use vortex::array::arrays::ScalarFn;
use vortex::array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex::array::optimizer::kernels::ArrayKernelsExt;
use vortex::error::VortexResult;
use vortex::functions::list_contains::InList;
use vortex::functions::list_contains::ListContains;
use vortex::functions::list_contains::MembershipOptions;
use vortex::functions::list_contains::PreparedSet;
use vortex::scalar_fn::ScalarFnVTable;
use vortex::session::VortexSession;

pub(super) fn register(session: &VortexSession) {
    let kernels = session.kernels();
    for membership in [ListContains.id(), InList.id()] {
        if !kernels.has_execute_parent(membership, Filter.id()) {
            kernels.register_execute_parent(membership, Filter.id(), &[execute_filtered]);
        }
    }
}

fn execute_filtered(
    child: &ArrayRef,
    parent: &ArrayRef,
    child_idx: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<ArrayRef>> {
    let Some(parent) = parent.as_opt::<ScalarFn>() else {
        return Ok(None);
    };
    let function = parent.scalar_fn();
    let (list, options) = match child_idx {
        0 if let Some(&mode) = function.as_opt::<InList>() => {
            (parent.get_child(1), MembershipOptions::in_list(mode))
        }
        1 if let Some(&mode) = function.as_opt::<ListContains>() => {
            (parent.get_child(0), MembershipOptions::list_contains(mode))
        }
        _ => return Ok(None),
    };
    if PreparedSet::set_of(list).is_none() {
        return Ok(None);
    }
    // Selected page filters can produce dictionaries. Stop there so membership can probe
    // dictionary values before the default set lookup canonicalizes the selected strings.
    // Keep any canonical fallback in the new parent too, avoiding a second filter execution.
    let needles = child.clone().execute_until::<Dict>(ctx)?;
    Ok(Some(
        options.try_new_array(list.clone(), needles)?.into_array(),
    ))
}
