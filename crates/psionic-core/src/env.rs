//! `PSIONIC_*` environment configuration lookups.

use std::env::VarError;

/// Say on stderr that a legacy name was used; does nothing when legacy names are disabled.
pub use crate::legacy::warn_avm_deprecated;

/// Read `PSIONIC_<name>` (plus optional legacy alias when enabled).
pub fn var(name: &str) -> Result<String, VarError> {
    #[cfg(any(test, feature = "test-env"))]
    if let Some(value) = overrides::get(name) {
        return value.ok_or(VarError::NotPresent);
    }
    match std::env::var(format!("PSIONIC_{name}")) {
        Err(VarError::NotPresent) => crate::legacy::env_fallback(name),
        found => found,
    }
}

/// Per-thread overrides: `std::env::set_var` is `unsafe` in edition 2024 and races across test threads.
#[cfg(any(test, feature = "test-env"))]
pub mod overrides {
    use std::cell::RefCell;
    use std::collections::HashMap;

    thread_local! {
        static VALUES: RefCell<HashMap<String, Option<String>>> = RefCell::new(HashMap::new());
    }

    pub(super) fn get(name: &str) -> Option<Option<String>> {
        VALUES.with_borrow(|values| values.get(name).cloned())
    }

    /// Restores the previous value on drop.
    pub struct Guard {
        name: String,
        previous: Option<Option<String>>,
    }

    /// Override `name` (without prefix) on this thread; `None` means unset.
    #[must_use]
    pub fn set(name: &str, value: Option<&str>) -> Guard {
        let previous = VALUES
            .with_borrow_mut(|values| values.insert(name.to_string(), value.map(str::to_string)));
        Guard {
            name: name.to_string(),
            previous,
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            VALUES.with_borrow_mut(|values| match self.previous.take() {
                Some(previous) => values.insert(std::mem::take(&mut self.name), previous),
                None => values.remove(&self.name),
            });
        }
    }
}
