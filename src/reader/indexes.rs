// SPDX-License-Identifier: Apache-2.0

//! One reader-owned offset-index load, shared by logical pruning and physical selection.

use std::any::Any;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::Weak;

use parking_lot::Mutex;
use vortex::session::SessionExt;
use vortex::session::SessionVar;
use vortex::session::VortexSession;
use vortex::utils::aliases::hash_map::HashMap;

use super::SharedIndexedDecode;
use crate::cache::ChunkKey;

type Load = OnceLock<SharedIndexedDecode>;

#[derive(Debug, Default)]
struct Lookup {
    entries: HashMap<ChunkKey, Weak<Load>>,
    insertions: usize,
}

#[derive(Debug, Default)]
struct OffsetLoads(Mutex<Lookup>);

impl SessionVar for OffsetLoads {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Session lookup is weak: neither pending loads nor their file/session handles are retained here.
pub(super) fn shared(session: &VortexSession, key: ChunkKey) -> Arc<Load> {
    let cache = session.get::<OffsetLoads>();
    let mut lookup = cache.0.lock();
    if let Some(load) = lookup.entries.get(&key).and_then(Weak::upgrade) {
        return load;
    }
    lookup.insertions += 1;
    // A reader is created per column/RG: sweeping all live entries on every miss would
    // turn reader construction itself into quadratic work.
    if lookup.insertions == 256 {
        lookup.entries.retain(|_, load| load.strong_count() != 0);
        lookup.insertions = 0;
    }
    let load = Arc::new(OnceLock::new());
    lookup.entries.insert(key, Arc::downgrade(&load));
    load
}

#[cfg(test)]
mod tests {
    use vortex::VortexSessionDefault;

    use super::*;
    use crate::cache::DecodeUnit;
    use crate::cache::FileId;

    #[test]
    fn shared_lookup_is_exact_and_does_not_retain_reader_owners() {
        let session = VortexSession::default();
        let file = FileId::next();
        let first = shared(&session, (file, 0, DecodeUnit::Column(0)));
        let same = shared(&session, (file, 0, DecodeUnit::Column(0)));
        let other = shared(&session, (file, 1, DecodeUnit::Column(0)));
        assert!(Arc::ptr_eq(&first, &same));
        assert!(!Arc::ptr_eq(&first, &other));
        let weak = Arc::downgrade(&first);
        drop(first);
        drop(same);
        assert!(weak.upgrade().is_none());
    }
}
