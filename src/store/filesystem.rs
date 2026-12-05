use std::sync::Arc;

use pyo3::{PyErr, exceptions::PyRuntimeError};
use zarrs::storage::{
    ReadableWritableListableStorage, storage_adapter::atomic_write::AtomicWriteStorageAdapter,
};
use zarrs_filesystem::{FilesystemStore, FilesystemStoreOptions};

use crate::utils::PyErrExt;

#[derive(Debug, Clone)]
pub struct FilesystemStoreConfig {
    pub root: String,
    opts: FilesystemStoreOptions,
    pub atomic_writes: bool,
}

impl FilesystemStoreConfig {
    pub fn new(root: String) -> Self {
        Self {
            root,
            opts: FilesystemStoreOptions::default(),
            atomic_writes: false,
        }
    }

    pub fn direct_io(&mut self, flag: bool) {
        self.opts.direct_io(flag);
    }

    pub fn file_handle_cache_size(&mut self, size: usize) {
        self.opts.file_handle_cache_size(size);
    }
}

impl TryInto<ReadableWritableListableStorage> for &FilesystemStoreConfig {
    type Error = PyErr;

    fn try_into(self) -> Result<ReadableWritableListableStorage, Self::Error> {
        let store = Arc::new(
            FilesystemStore::new_with_options(self.root.clone(), self.opts.clone())
                .map_py_err::<PyRuntimeError>()?,
        );
        if self.atomic_writes {
            Ok(Arc::new(AtomicWriteStorageAdapter::new(store)))
        } else {
            Ok(store)
        }
    }
}
