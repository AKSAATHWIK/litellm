use std::{collections::HashSet, fmt, hash::Hash};

use parking_lot::Mutex;

/// The keys seen so far, to act on each one only the first time, like warning once per key.
pub struct FirstSeen<K>(Mutex<HashSet<K>>);

impl<K: Eq + Hash> FirstSeen<K> {
    /// Whether `key` is new, remembering it either way.
    pub fn first(&self, key: K) -> bool {
        self.0.lock().insert(key)
    }
}

impl<K> Default for FirstSeen<K> {
    fn default() -> Self {
        Self(Mutex::new(HashSet::new()))
    }
}

impl<K: fmt::Debug> fmt::Debug for FirstSeen<K> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("FirstSeen")
            .field(&*self.0.lock())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_key_is_first_only_once() {
        let seen = FirstSeen::default();
        assert_eq!(
            [
                seen.first("a"),
                seen.first("a"),
                seen.first("b"),
                seen.first("a")
            ],
            [true, false, true, false]
        );
    }
}
