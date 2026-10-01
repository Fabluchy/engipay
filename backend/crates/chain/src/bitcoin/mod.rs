//! Bitcoin chain integration.
//!
//! This module hosts the Bitcoin watcher and the persistence layer used to
//! track the last scanned block height so the watcher can resume after a
//! process restart, plus the block-reorganisation handling that keeps a
//! deposit from being credited off a block that no longer exists.

pub mod confirmations;
pub mod cursor;
pub mod reorg;
pub mod utxo;

pub use confirmations::{REQUIRED_CONFIRMATIONS, is_bitcoin_confirmed};
pub use cursor::{BITCOIN_CHAIN, CursorError, get_last_scanned_height, set_last_scanned_height};
pub use reorg::{
    BlockHash, DEFAULT_ESPLORA_URL, EsploraClient, ObservedBlock, REORG_WATCH_DEPTH, Reorg,
    ReorgError, ReorgKind, ReorgOutcome, ReorgTracker, TrackedTransaction, TxStatus,
    detect_mempool_evictions, detect_reorg, verify_recent_blocks, watched_heights,
};
pub use utxo::{
    ConfirmedTransaction, DetectedUtxo, ScriptPubKey, TxOutput, Txid, UtxoWatchError, UtxoWatcher,
};
