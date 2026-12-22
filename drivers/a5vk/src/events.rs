//! Vulkan event object state for the synchronous queue path. Host and GPU
//! event operations share the synchronization mutex and condition variable.

use ash::vk;
use std::collections::hash_map::Entry;
use std::collections::HashMap;

#[derive(Default)]
pub(crate) struct EventSet {
    states: HashMap<u64, bool>,
}

impl EventSet {
    pub(crate) fn insert(&mut self, id: u64) -> Result<(), vk::Result> {
        if id == 0 {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        match self.states.entry(id) {
            Entry::Vacant(entry) => {
                entry.insert(false);
                Ok(())
            }
            Entry::Occupied(_) => Err(vk::Result::ERROR_UNKNOWN),
        }
    }

    pub(crate) fn remove(&mut self, id: u64) {
        self.states.remove(&id);
    }

    pub(crate) fn set(&mut self, id: u64, value: bool) -> Result<(), vk::Result> {
        *self.states.get_mut(&id).ok_or(vk::Result::ERROR_UNKNOWN)? = value;
        Ok(())
    }

    pub(crate) fn is_set(&self, id: u64) -> Option<bool> {
        self.states.get(&id).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_starts_reset_and_set_reset_are_idempotent() {
        let mut events = EventSet::default();
        events.insert(1).unwrap();
        assert_eq!(events.is_set(1), Some(false));
        events.set(1, true).unwrap();
        events.set(1, true).unwrap();
        assert_eq!(events.is_set(1), Some(true));
        events.set(1, false).unwrap();
        events.set(1, false).unwrap();
        assert_eq!(events.is_set(1), Some(false));
    }

    #[test]
    fn rejects_invalid_event_handles() {
        let mut events = EventSet::default();
        assert!(events.insert(0).is_err());
        events.insert(1).unwrap();
        assert!(events.insert(1).is_err());
        events.remove(1);
        assert_eq!(events.is_set(1), None);
        assert!(events.set(1, true).is_err());
    }
}
