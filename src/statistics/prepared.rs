// SPDX-License-Identifier: Apache-2.0

//! Scan-reader ownership of prepared proofs; the session holds only weak lookup entries.
//!
//! As with other scan preparation, rewrite registration is fixed for the lifetime of the scan.
//! Dynamic source generations are deliberately not captured here: the shared proof contains the
//! existing generation/scope-aware dynamic nodes, while every page binds fresh statistics.

use std::any::Any;
use std::hash::DefaultHasher;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::Weak;

use parking_lot::Mutex;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::expr::BoundExpression;
use vortex::expr::ExactBoundExpr;
use vortex::expr::ExactKey;
use vortex::expr::stats::rewrite::BoundExpressionPruneExt;
use vortex::session::SessionExt;
use vortex::session::SessionVar;
use vortex::session::VortexSession;
use vortex::utils::aliases::hash_map::HashMap;

#[derive(Debug)]
pub(crate) struct PreparedProof {
    expr: BoundExpression,
    predicate: OnceLock<Option<BoundExpression>>,
    initialize: Mutex<()>,
}

impl PreparedProof {
    pub(crate) fn new(expr: BoundExpression) -> Self {
        Self {
            expr,
            predicate: OnceLock::new(),
            initialize: Mutex::new(()),
        }
    }

    pub(crate) fn get(&self, session: &VortexSession) -> VortexResult<Option<&BoundExpression>> {
        if let Some(predicate) = self.predicate.get() {
            return Ok(predicate.as_ref());
        }
        // Only the first successful preparation takes this lock. No cache-map lock is held
        // during rewriting; all later page evaluations read the immutable OnceLock directly.
        let _guard = self.initialize.lock();
        if self.predicate.get().is_none() {
            let predicate = self.expr.falsify(session)?;
            drop(self.predicate.set(predicate));
        }
        Ok(self
            .predicate
            .get()
            .vortex_expect("proof initialized")
            .as_ref())
    }
}

#[derive(Debug, Default)]
struct SharedProofs(Mutex<HashMap<u64, Vec<Weak<PreparedProof>>>>);

impl SessionVar for SharedProofs {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Keeps prepared proofs alive for a query reader or an active evaluation.
///
/// The session's lookup holds neither a proof nor its predicate strongly, avoiding a
/// session -> proof -> session cycle.
#[derive(Debug)]
pub(crate) struct ReaderProofs(Option<Mutex<HashMap<ExactBoundExpr, Arc<PreparedProof>>>>);

#[cfg(test)]
impl Default for ReaderProofs {
    fn default() -> Self {
        Self::new(true)
    }
}

impl ReaderProofs {
    pub(crate) fn new(retain: bool) -> Self {
        Self(retain.then(Mutex::default))
    }

    pub(crate) fn get(
        &self,
        expr: &BoundExpression,
        session: &VortexSession,
    ) -> Arc<PreparedProof> {
        let Some(local) = &self.0 else {
            return SharedProofs::get(expr, session);
        };
        let mut local = local.lock();
        if let Some(proof) = local.get(expr as &dyn ExactKey) {
            return Arc::clone(proof);
        }
        let proof = SharedProofs::get(expr, session);
        local.insert(ExactBoundExpr(expr.clone()), Arc::clone(&proof));
        proof
    }
}

impl SharedProofs {
    fn get(expr: &BoundExpression, session: &VortexSession) -> Arc<PreparedProof> {
        // Structural identity includes bound logical types and dynamic-source identity. It also
        // matches equivalent trees bound independently for different files. The hash only chooses
        // a bucket: compare the full expression after upgrading a weak proof, so collisions are safe.
        let mut hasher = DefaultHasher::new();
        expr.hash(&mut hasher);
        let key = hasher.finish();
        let shared = session.get::<SharedProofs>();
        let mut entries = shared.0.lock();
        let proof = entries.get(&key).and_then(|bucket| {
            bucket
                .iter()
                .find_map(|weak| weak.upgrade().filter(|proof| proof.expr == *expr))
        });
        if let Some(proof) = proof {
            return proof;
        }
        entries.retain(|_, bucket| {
            bucket.retain(|weak| weak.strong_count() != 0);
            !bucket.is_empty()
        });
        let proof = Arc::new(PreparedProof::new(expr.clone()));
        entries.entry(key).or_default().push(Arc::downgrade(&proof));
        proof
    }
}
