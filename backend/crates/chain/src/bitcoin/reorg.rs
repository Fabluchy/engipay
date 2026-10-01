//! Bitcoin block reorganisations and mempool evictions.
//!
//! Bitcoin has no finality guarantee. A block can be replaced at any time, and a
//! transaction that was confirmed a minute ago can be unconfirmed again. A
//! deposit watcher therefore cannot treat "seen in a block" as permanent.
//!
//! This module is the decision layer for that problem. Everything that decides
//! *what happened* is pure and takes block headers as arguments, so it is
//! tested against mock headers with no network, no clock and no database:
//!
//! * [`BlockHash`] / [`ObservedBlock`] — a block height and the hash recorded
//!   for it.
//! * [`detect_reorg`] — compares our recorded tip against the canonical chain
//!   reported by Esplora and reports which blocks were orphaned.
//! * [`ReorgTracker`] — the per-transaction status machine. Applying a reorg
//!   marks every transaction confirmed in an orphaned block as unconfirmed, so
//!   it can never be credited off a block that no longer exists.
//! * [`detect_mempool_evictions`] — transactions we believed were waiting in
//!   the mempool that are no longer there.
//!
//! The thin network layer sits on top: [`EsploraClient`] fetches the canonical
//! hashes for the last [`REORG_WATCH_DEPTH`] blocks, and
//! [`verify_recent_blocks`] wires it to [`detect_reorg`].
//!
//! No floating point is used: heights are `u64` and hashes are 32 raw bytes.

use std::collections::BTreeMap;

use super::utxo::Txid;

// ─── Constants ──────────────────────────────────────────────────────────────

/// How many recent blocks are re-checked on every poll.
///
/// Bitcoin blocks arrive roughly every ten minutes and reorgs are rare, so a
/// shallow window is enough to catch them cheaply while still covering the
/// common one- and two-block reorg.
pub const REORG_WATCH_DEPTH: usize = 6;

/// Default Esplora endpoint used when `BITCOIN_ESPLORA_URL` is not set.
pub const DEFAULT_ESPLORA_URL: &str = "https://blockstream.info/api";

// ─── Errors ──────────────────────────────────────────────────────────────────

/// Errors produced while verifying Bitcoin block hashes or parsing Esplora
/// responses.
#[derive(Debug, thiserror::Error)]
pub enum ReorgError {
    #[error("block hash must be 64 hexadecimal characters, got {0:?}")]
    InvalidBlockHash(String),
    #[error("transaction id must be 64 hexadecimal characters, got {0:?}")]
    InvalidTxid(String),
    #[error("blocks must be listed in strictly ascending height order")]
    UnsortedBlocks,
    #[error("no canonical block hashes were available to compare against")]
    NoCanonicalBlocks,
    #[error("esplora request to {path} failed: {source}")]
    Transport {
        path: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("esplora returned an unusable body for {path}: {detail}")]
    Body { path: String, detail: String },
}

// ─── Block identity (pure) ───────────────────────────────────────────────────

/// A 32-byte Bitcoin block hash, stored in the display order Esplora returns.
///
/// Keeping the bytes in display order makes [`BlockHash::parse`] and
/// [`BlockHash::to_hex`] exact inverses, so equality between a recorded hash
/// and a freshly fetched one is meaningful.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockHash([u8; 32]);

impl BlockHash {
    /// Wraps raw hash bytes.
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Returns the raw 32 bytes.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Parses a 64-character hexadecimal block hash.
    ///
    /// Rejects anything that is not exactly 64 hex characters, so a truncated
    /// or malformed response can never be mistaken for a real hash.
    pub fn parse(input: &str) -> Result<Self, ReorgError> {
        let bytes =
            decode_hex_32(input).map_err(|()| ReorgError::InvalidBlockHash(input.to_owned()))?;
        Ok(Self(bytes))
    }

    /// Renders the hash as 64 lowercase hexadecimal characters.
    pub fn to_hex(&self) -> String {
        encode_hex(&self.0)
    }
}

/// A block header as the watcher records it: a height and the hash that was
/// canonical at the time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObservedBlock {
    /// Height of the block on the chain we were following.
    pub height: u64,
    /// Hash recorded for that height.
    pub hash: BlockHash,
}

impl ObservedBlock {
    /// Pairs a height with its block hash.
    pub fn new(height: u64, hash: BlockHash) -> Self {
        Self { height, hash }
    }
}

// ─── Reorg detection (pure) ──────────────────────────────────────────────────

/// How deep a detected reorg reaches relative to the watch window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReorgKind {
    /// The common ancestor is inside the watch window, so the fork point is
    /// known exactly.
    Shallow,
    /// No shared block was found anywhere in the watch window. The fork point
    /// is older than we track, so every block we hold is treated as orphaned
    /// and the caller must resynchronise rather than patch individual blocks.
    Deepest,
}

/// A detected chain split.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reorg {
    /// Lowest height known to have changed. With [`ReorgKind::Shallow`] this is
    /// the common ancestor's height plus one.
    pub fork_height: u64,
    /// How deep the split reaches.
    pub kind: ReorgKind,
    /// Our blocks that no longer exist on the canonical chain, ascending by
    /// height. Never empty.
    pub orphaned: Vec<ObservedBlock>,
    /// The last block both chains agree on, or `None` when the split reaches
    /// past [`REORG_WATCH_DEPTH`].
    pub common_ancestor: Option<BlockHash>,
}

/// Compares our recorded blocks against the canonical blocks and reports the
/// split, if any.
///
/// Both slices must be ordered by strictly ascending height, which is how the
/// watcher stores them. Accepting anything else would make the "closest common
/// ancestor" walk meaningless, so it is rejected with
/// [`ReorgError::UnsortedBlocks`] rather than guessed at.
///
/// Only the newest [`REORG_WATCH_DEPTH`] blocks are examined. `Ok(None)` means
/// the two chains agree across the whole window and nothing needs to change.
pub fn detect_reorg(
    observed: &[ObservedBlock],
    canonical: &[ObservedBlock],
) -> Result<Option<Reorg>, ReorgError> {
    ensure_ascending(observed)?;
    ensure_ascending(canonical)?;

    if observed.is_empty() {
        return Ok(None);
    }
    let Some(tip) = canonical.last() else {
        return Err(ReorgError::NoCanonicalBlocks);
    };

    // A stored tip ahead of Esplora means our node is behind, not that the
    // chain forked. Drop those heights and judge only what both chains cover.
    let covered: Vec<ObservedBlock> = observed
        .iter()
        .copied()
        .filter(|block| block.height <= tip.height)
        .collect();
    let skip = covered.len().saturating_sub(REORG_WATCH_DEPTH);
    let window = &covered[skip..];
    if window.is_empty() {
        return Ok(None);
    }

    let mut orphaned: Vec<ObservedBlock> = Vec::new();
    let mut fork_height: Option<u64> = None;
    let mut common_ancestor: Option<BlockHash> = None;

    // Walk from the oldest examined block towards the tip, keeping the deepest
    // block the two chains agree on. Each new match moves the fork point up and
    // discards the blocks we had provisionally orphaned below it, so what is
    // left is exactly the blocks above the common ancestor.
    for block in window {
        let agrees = canonical
            .iter()
            .find(|other| other.height == block.height)
            .is_some_and(|other| other.hash == block.hash);

        if agrees {
            fork_height = Some(block.height.saturating_add(1));
            common_ancestor = Some(block.hash);
            orphaned.clear();
        } else {
            orphaned.push(*block);
        }
    }

    match fork_height {
        // The chains agree all the way to the tip: nothing to do.
        Some(_) if orphaned.is_empty() => Ok(None),
        Some(fork) => Ok(Some(Reorg {
            fork_height: fork,
            kind: ReorgKind::Shallow,
            orphaned,
            common_ancestor,
        })),
        // Nothing matched anywhere in the window, so the fork point is older
        // than we track and every block we hold is suspect.
        None => {
            let Some(lowest) = window.first() else {
                return Ok(None);
            };
            Ok(Some(Reorg {
                fork_height: lowest.height,
                kind: ReorgKind::Deepest,
                orphaned,
                common_ancestor: None,
            }))
        }
    }
}

/// Returns the heights of the newest `depth` recorded blocks, ascending.
///
/// A `depth` of zero yields an empty list, so a caller that disables the watch
/// window performs no Esplora requests at all.
pub fn watched_heights(observed: &[ObservedBlock], depth: usize) -> Vec<u64> {
    let skip = observed.len().saturating_sub(depth);
    observed[skip..].iter().map(|block| block.height).collect()
}

fn ensure_ascending(blocks: &[ObservedBlock]) -> Result<(), ReorgError> {
    let mut previous: Option<u64> = None;
    for block in blocks {
        match previous {
            Some(previous) if block.height <= previous => {
                return Err(ReorgError::UnsortedBlocks);
            }
            _ => previous = Some(block.height),
        }
    }
    Ok(())
}

// ─── Transaction status (pure) ───────────────────────────────────────────────

/// Where a tracked transaction currently stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxStatus {
    /// Seen in the mempool and not yet mined.
    Mempool,
    /// Included in a block at this height.
    Confirmed { block_height: u64 },
    /// Was confirmed in a block that a reorg removed. Unconfirmed again: the
    /// transaction may be re-mined on the new chain, or may never confirm.
    Unconfirmed { orphaned_from: u64 },
    /// Was in the mempool and has since disappeared without ever confirming.
    Evicted,
}

impl TxStatus {
    /// Confirmations against the given tip, counted the same way as
    /// [`super::confirmations::is_bitcoin_confirmed`].
    ///
    /// A reorged or evicted transaction has zero, which is what stops it from
    /// being credited.
    pub fn confirmations(&self, tip: u64) -> u64 {
        match self {
            Self::Confirmed { block_height } => tip
                .checked_sub(*block_height)
                .map_or(0, |behind| behind.saturating_add(1)),
            Self::Mempool | Self::Unconfirmed { .. } | Self::Evicted => 0,
        }
    }
}

/// A transaction the watcher is tracking alongside its current status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackedTransaction {
    /// The transaction being tracked.
    pub txid: Txid,
    /// Where it currently stands.
    pub status: TxStatus,
}

/// The result of applying a reorg to the tracked set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReorgOutcome {
    /// Transactions that were confirmed in an orphaned block and are now
    /// unconfirmed.
    pub unconfirmed: Vec<Txid>,
    /// Transactions that were confirmed in a block the reorg did not touch.
    /// Left untouched, so a transaction that has already been re-mined higher
    /// up the new chain keeps its confirmations.
    pub untouched: Vec<Txid>,
    /// `true` when the split reaches past the watch window, in which case the
    /// caller should resynchronise instead of patching individual entries.
    pub requires_resync: bool,
}

/// Tracks Bitcoin transaction status, and applies reorgs and mempool evictions
/// to it.
///
/// Transactions are held in a [`BTreeMap`] keyed by [`Txid`], so every listing
/// this type produces is in a stable order and can be compared in tests.
#[derive(Debug, Clone, Default)]
pub struct ReorgTracker {
    transactions: BTreeMap<Txid, TrackedTransaction>,
}

impl ReorgTracker {
    /// Creates an empty tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts tracking a transaction we have just seen in the mempool.
    pub fn observe_mempool(&mut self, txid: Txid) {
        let entry = TrackedTransaction {
            txid,
            status: TxStatus::Mempool,
        };
        self.transactions.insert(txid, entry);
    }

    /// Records that a transaction was included in a block at `block_height`.
    ///
    /// A later confirmation replaces an earlier one, so watching the same
    /// transaction across several blocks keeps the most recent height.
    pub fn observe_confirmation(&mut self, txid: Txid, block_height: u64) {
        let entry = TrackedTransaction {
            txid,
            status: TxStatus::Confirmed { block_height },
        };
        self.transactions.insert(txid, entry);
    }

    /// Returns the current status of a tracked transaction.
    pub fn status(&self, txid: &Txid) -> Option<TxStatus> {
        self.transactions.get(txid).map(|entry| entry.status)
    }

    /// Returns the number of tracked transactions.
    pub fn len(&self) -> usize {
        self.transactions.len()
    }

    /// Returns `true` when nothing is being tracked.
    pub fn is_empty(&self) -> bool {
        self.transactions.is_empty()
    }

    /// Every transaction we believe is waiting in the mempool, in txid order.
    pub fn pending_mempool(&self) -> Vec<Txid> {
        self.transactions
            .values()
            .filter(|entry| entry.status == TxStatus::Mempool)
            .map(|entry| entry.txid)
            .collect()
    }

    /// Marks every transaction confirmed in an orphaned block as unconfirmed.
    ///
    /// Only transactions whose inclusion height appears in `reorg.orphaned` are
    /// downgraded, so a transaction that has since been confirmed in a block
    /// above the split keeps its confirmations.
    pub fn apply_reorg(&mut self, reorg: &Reorg) -> ReorgOutcome {
        let mut outcome = ReorgOutcome {
            requires_resync: reorg.kind == ReorgKind::Deepest,
            ..ReorgOutcome::default()
        };

        for entry in self.transactions.values_mut() {
            let TxStatus::Confirmed { block_height } = entry.status else {
                continue;
            };
            if !reorg
                .orphaned
                .iter()
                .any(|block| block.height == block_height)
            {
                outcome.untouched.push(entry.txid);
                continue;
            }
            entry.status = TxStatus::Unconfirmed {
                orphaned_from: block_height,
            };
            outcome.unconfirmed.push(entry.txid);
        }

        outcome
    }

    /// Reconciles the tracked set against a freshly fetched mempool listing.
    ///
    /// Only transactions still in [`TxStatus::Mempool`] can be evicted: one that
    /// has confirmed by now is left alone. Applying this twice with the same
    /// mempool listing is a no-op.
    pub fn apply_mempool_evictions(&mut self, mempool: &[Txid]) -> Vec<Txid> {
        let evicted = detect_mempool_evictions(&self.pending_mempool(), mempool);
        for txid in &evicted {
            if let Some(entry) = self.transactions.get_mut(txid) {
                entry.status = TxStatus::Evicted;
            }
        }
        evicted
    }
}

/// Returns the pending transactions that are no longer in the mempool.
///
/// A transaction leaves the mempool for one of two reasons: it was mined, or it
/// was evicted (fee too low, double spend, conflicting transaction). Only the
/// caller knows which, so this function reports the difference and
/// [`ReorgTracker::apply_mempool_evictions`] decides what to do with it.
pub fn detect_mempool_evictions(pending: &[Txid], mempool: &[Txid]) -> Vec<Txid> {
    let mut evicted: Vec<Txid> = pending
        .iter()
        .copied()
        .filter(|txid| !mempool.contains(txid))
        .collect();
    evicted.sort();
    evicted
}

// ─── Esplora transport ───────────────────────────────────────────────────────

/// Minimal Esplora client covering the endpoints the reorg check needs.
///
/// Esplora is used rather than a full node RPC because it serves block hashes
/// by height directly, which is exactly what verifying the tip requires.
#[derive(Debug, Clone)]
pub struct EsploraClient {
    http: reqwest::Client,
    base_url: String,
}

impl EsploraClient {
    /// Builds a client against an explicit base URL. Trailing slashes are
    /// trimmed so path concatenation stays predictable.
    pub fn new(http: reqwest::Client, base_url: &str) -> Self {
        Self {
            http,
            base_url: base_url.trim_end_matches('/').to_owned(),
        }
    }

    /// Builds a client from `BITCOIN_ESPLORA_URL`, falling back to
    /// [`DEFAULT_ESPLORA_URL`].
    pub fn from_env() -> Result<Self, ReorgError> {
        let base_url = std::env::var("BITCOIN_ESPLORA_URL")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_ESPLORA_URL.to_owned());

        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(5))
            .user_agent(concat!("engipay-chain/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|source| ReorgError::Transport {
                path: "client".to_owned(),
                source,
            })?;

        Ok(Self::new(http, &base_url))
    }

    /// The Esplora base URL this client talks to.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Fetches the canonical hash Esplora holds at `height`.
    pub async fn block_hash_at_height(&self, height: u64) -> Result<BlockHash, ReorgError> {
        let path = format!("/block-height/{height}");
        let body = self.get_text(&path).await?;
        BlockHash::parse(strip_json_quotes(body.trim()))
    }

    /// Fetches the canonical hash for every requested height, ascending.
    ///
    /// Heights are requested one at a time and in the order given: the watch
    /// window is six blocks, so a burst of parallel requests is a poor trade
    /// against an endpoint that rate-limits.
    pub async fn canonical_blocks(
        &self,
        heights: &[u64],
    ) -> Result<Vec<ObservedBlock>, ReorgError> {
        let mut blocks = Vec::with_capacity(heights.len());
        for height in heights {
            let hash = self.block_hash_at_height(*height).await?;
            blocks.push(ObservedBlock::new(*height, hash));
        }
        Ok(blocks)
    }

    /// Fetches the current chain tip height.
    pub async fn tip_height(&self) -> Result<u64, ReorgError> {
        const PATH: &str = "/blocks/tip/height";
        let body = self.get_text(PATH).await?;
        let trimmed = body.trim();
        trimmed.parse::<u64>().map_err(|_| ReorgError::Body {
            path: PATH.to_owned(),
            detail: trimmed.to_owned(),
        })
    }

    /// Fetches the transaction ids currently in the mempool.
    pub async fn mempool_txids(&self) -> Result<Vec<Txid>, ReorgError> {
        const PATH: &str = "/mem-pool/txids";
        let body = self.get_text(PATH).await?;
        let raw: Vec<String> = serde_json::from_str(&body).map_err(|source| ReorgError::Body {
            path: PATH.to_owned(),
            detail: source.to_string(),
        })?;

        raw.iter()
            .map(|value| {
                let bytes =
                    decode_hex_32(value).map_err(|()| ReorgError::InvalidTxid(value.clone()))?;
                Ok(Txid::from_bytes(bytes))
            })
            .collect()
    }

    async fn get_text(&self, path: &str) -> Result<String, ReorgError> {
        let url = format!("{}{path}", self.base_url);
        let response = self
            .http
            .get(&url)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|source| ReorgError::Transport {
                path: path.to_owned(),
                source,
            })?;

        response
            .text()
            .await
            .map_err(|source| ReorgError::Transport {
                path: path.to_owned(),
                source,
            })
    }
}

/// Fetches the canonical hashes for the newest [`REORG_WATCH_DEPTH`] recorded
/// blocks and reports any split.
///
/// This is the entry point the watcher calls on each poll. An empty `observed`
/// list is not an error: there is nothing to verify yet.
pub async fn verify_recent_blocks(
    client: &EsploraClient,
    observed: &[ObservedBlock],
) -> Result<Option<Reorg>, ReorgError> {
    let heights = watched_heights(observed, REORG_WATCH_DEPTH);
    if heights.is_empty() {
        return Ok(None);
    }
    let canonical = client.canonical_blocks(&heights).await?;
    detect_reorg(observed, &canonical)
}

// ─── Hex helpers ─────────────────────────────────────────────────────────────

fn strip_json_quotes(value: &str) -> &str {
    value
        .strip_prefix('"')
        .and_then(|inner| inner.strip_suffix('"'))
        .unwrap_or(value)
}

/// Decodes exactly 64 hexadecimal characters into 32 bytes.
///
/// Written out rather than pulled from a crate so the chain service gains no
/// new dependency for what is a four-line loop.
fn decode_hex_32(input: &str) -> Result<[u8; 32], ()> {
    let bytes = input.as_bytes();
    if bytes.len() != 64 {
        return Err(());
    }
    let mut out = [0u8; 32];
    for (index, chunk) in bytes.chunks(2).enumerate() {
        let high = hex_nibble(chunk[0]).ok_or(())?;
        let low = hex_nibble(chunk[1]).ok_or(())?;
        out[index] = (high << 4) | low;
    }
    Ok(out)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte.wrapping_sub(b'0')),
        b'a'..=b'f' => Some(byte.wrapping_sub(b'a').wrapping_add(10)),
        b'A'..=b'F' => Some(byte.wrapping_sub(b'A').wrapping_add(10)),
        _ => None,
    }
}

fn encode_hex(bytes: &[u8; 32]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── Mock block headers ───────────────────────────────────────────────────

    /// A block hash whose every byte is `marker`, so a fork shows up as a change
    /// of marker without needing real header data.
    fn header(marker: u8, height: u64) -> ObservedBlock {
        ObservedBlock::new(height, BlockHash::from_bytes([marker; 32]))
    }

    /// A linear chain of `len` blocks ending at `tip`, all carrying `marker`.
    fn chain(marker: u8, tip: u64, len: u64) -> Vec<ObservedBlock> {
        let start = tip.saturating_sub(len.saturating_sub(1));
        (start..=tip).map(|height| header(marker, height)).collect()
    }

    /// A chain of `len` blocks ending at `tip`, where the last `changed_from`
    /// heights carry `new_marker` and the rest carry `old_marker`.
    fn forked_chain(
        old_marker: u8,
        new_marker: u8,
        tip: u64,
        len: u64,
        changed_from: u64,
    ) -> Vec<ObservedBlock> {
        (tip.saturating_sub(len.saturating_sub(1))..=tip)
            .map(|height| {
                let marker = if height >= changed_from {
                    new_marker
                } else {
                    old_marker
                };
                header(marker, height)
            })
            .collect()
    }

    fn txid(marker: u8) -> Txid {
        Txid::from_bytes([marker; 32])
    }

    // ── Hash encoding ────────────────────────────────────────────────────────

    #[test]
    fn block_hash_hex_round_trips() {
        let mut bytes = [0u8; 32];
        bytes[0] = 0xde;
        bytes[31] = 0xad;
        let hash = BlockHash::from_bytes(bytes);

        let hex = hash.to_hex();

        assert_eq!(hex.len(), 64);
        assert!(hex.starts_with("de"));
        assert!(hex.ends_with("ad"));
        assert_eq!(hex, hex.to_lowercase());
        assert_eq!(BlockHash::parse(&hex).expect("valid hex"), hash);
    }

    #[test]
    fn block_hash_parsing_rejects_wrong_length() {
        assert!(BlockHash::parse("").is_err());
        assert!(BlockHash::parse("abcd").is_err());
        assert!(BlockHash::parse(&"a".repeat(63)).is_err());
        assert!(BlockHash::parse(&"a".repeat(65)).is_err());
    }

    #[test]
    fn block_hash_parsing_rejects_non_hex_characters() {
        assert!(BlockHash::parse(&"z".repeat(64)).is_err());
        let almost = format!("{}zz", "a".repeat(62));
        assert!(BlockHash::parse(&almost).is_err());
    }

    #[test]
    fn block_hash_accepts_uppercase_hex() {
        let lower = "ab".repeat(32);
        let upper = lower.to_uppercase();
        let from_lower = BlockHash::parse(&lower).expect("valid hex");
        let from_upper = BlockHash::parse(&upper).expect("valid hex");
        assert_eq!(from_lower, from_upper);
    }

    // ── detect_reorg on mock headers ─────────────────────────────────────────

    #[test]
    fn matching_tips_are_not_a_reorg() {
        let observed = chain(0xAA, 105, 6);
        let canonical = chain(0xAA, 105, 6);
        let result = detect_reorg(&observed, &canonical).expect("ordered input");
        assert_eq!(result, None);
    }

    #[test]
    fn single_block_reorg_at_the_tip_is_detected() {
        // Both chains agree up to 104; we recorded 0xAA at 105, Esplora says
        // 0xBB. One block was replaced.
        let observed = chain(0xAA, 105, 6);
        let canonical = forked_chain(0xAA, 0xBB, 105, 6, 105);

        let reorg = detect_reorg(&observed, &canonical)
            .expect("ordered input")
            .expect("a reorg was expected");

        assert_eq!(reorg.kind, ReorgKind::Shallow);
        assert_eq!(reorg.fork_height, 105);
        assert_eq!(reorg.orphaned, vec![header(0xAA, 105)]);
        let ancestor = reorg.common_ancestor.expect("common ancestor");
        assert_eq!(ancestor, header(0xAA, 104).hash);
    }

    #[test]
    fn two_block_reorg_lists_both_orphans() {
        // Blocks 104 and 105 were both replaced.
        let observed = chain(0xAA, 105, 6);
        let canonical = forked_chain(0xAA, 0xBB, 105, 6, 104);

        let reorg = detect_reorg(&observed, &canonical)
            .expect("ordered input")
            .expect("a reorg was expected");

        assert_eq!(reorg.kind, ReorgKind::Shallow);
        assert_eq!(reorg.fork_height, 104);
        assert_eq!(reorg.orphaned, vec![header(0xAA, 104), header(0xAA, 105)]);
    }

    #[test]
    fn a_split_touching_the_oldest_watched_block_forces_a_resync() {
        // The whole six-block window changed, so the fork point is older than
        // anything we verify. Reporting it as Deepest is the safe answer: the
        // caller resynchronises rather than trusting a guessed fork point.
        let observed = chain(0xAA, 105, 6);
        let canonical = forked_chain(0xAA, 0xBB, 105, 6, 100);

        let reorg = detect_reorg(&observed, &canonical)
            .expect("ordered input")
            .expect("a reorg was expected");

        assert_eq!(reorg.kind, ReorgKind::Deepest);
        assert_eq!(reorg.fork_height, 100);
        assert_eq!(reorg.common_ancestor, None);
        assert_eq!(reorg.orphaned.len(), REORG_WATCH_DEPTH);
    }

    #[test]
    fn reorg_deeper_than_the_watch_window_is_reported_as_deepest() {
        // Nothing we hold matches: the split is older than six blocks, so the
        // fork point is unknown and the caller must resynchronise.
        let observed = chain(0xAA, 105, 6);
        let canonical = chain(0xBB, 105, 6);

        let reorg = detect_reorg(&observed, &canonical)
            .expect("ordered input")
            .expect("a reorg was expected");

        assert_eq!(reorg.kind, ReorgKind::Deepest);
        assert_eq!(reorg.fork_height, 100);
        assert_eq!(reorg.common_ancestor, None);
        assert_eq!(reorg.orphaned.len(), REORG_WATCH_DEPTH);
    }

    #[test]
    fn only_the_newest_six_blocks_are_examined() {
        // A stale block below the window must not raise a reorg: it is no
        // longer tracked, so we cannot say anything about it.
        let mut observed = chain(0xAA, 105, 6);
        observed.insert(0, header(0xCC, 99));
        let mut canonical = chain(0xAA, 105, 6);
        canonical.insert(0, header(0xDD, 99));

        let result = detect_reorg(&observed, &canonical).expect("ordered input");
        assert_eq!(result, None);
    }

    #[test]
    fn a_lagging_node_is_not_a_reorg() {
        // Esplora is behind our stored tip. We cannot judge heights it has not
        // reached, so this must not be reported as a split.
        let observed = chain(0xAA, 105, 6);
        let canonical = chain(0xAA, 103, 6);

        let result = detect_reorg(&observed, &canonical).expect("ordered input");
        assert_eq!(result, None);
    }

    #[test]
    fn a_short_canonical_chain_still_finds_the_common_ancestor() {
        // Esplora trails us but disagrees on the tip it does report.
        let observed = chain(0xAA, 105, 6);
        let canonical = forked_chain(0xAA, 0xBB, 103, 6, 103);

        let reorg = detect_reorg(&observed, &canonical)
            .expect("ordered input")
            .expect("a reorg was expected");

        // Only height 103 is covered by both chains, so only it is orphaned.
        // Heights 104 and 105 are above Esplora's tip and are left alone.
        assert_eq!(reorg.kind, ReorgKind::Shallow);
        assert_eq!(reorg.fork_height, 103);
        assert_eq!(reorg.orphaned, vec![header(0xAA, 103)]);
    }

    #[test]
    fn empty_observed_blocks_are_not_a_reorg() {
        let result = detect_reorg(&[], &chain(0xAA, 105, 6)).expect("ordered input");
        assert_eq!(result, None);
    }

    #[test]
    fn empty_canonical_blocks_are_rejected() {
        let observed = chain(0xAA, 105, 6);
        let result = detect_reorg(&observed, &[]);
        assert!(matches!(result, Err(ReorgError::NoCanonicalBlocks)));
    }

    #[test]
    fn unsorted_blocks_are_rejected() {
        let unsorted = vec![header(0xAA, 105), header(0xAA, 104)];
        let canonical = chain(0xAA, 105, 6);

        let observed_result = detect_reorg(&unsorted, &canonical);
        assert!(matches!(observed_result, Err(ReorgError::UnsortedBlocks)));

        let canonical_result = detect_reorg(&canonical, &unsorted);
        assert!(matches!(canonical_result, Err(ReorgError::UnsortedBlocks)));
    }

    #[test]
    fn duplicate_heights_are_rejected() {
        let duplicated = vec![header(0xAA, 105), header(0xAA, 105)];
        let result = detect_reorg(&duplicated, &chain(0xAA, 105, 6));
        assert!(matches!(result, Err(ReorgError::UnsortedBlocks)));
    }

    #[test]
    fn watched_heights_returns_the_newest_six() {
        let observed = chain(0xAA, 105, 6);
        let heights = watched_heights(&observed, REORG_WATCH_DEPTH);
        assert_eq!(heights, vec![100, 101, 102, 103, 104, 105]);
    }

    #[test]
    fn watched_heights_handles_short_and_empty_history() {
        let observed = chain(0xAA, 105, 2);
        // A depth larger than the history returns everything.
        assert_eq!(watched_heights(&observed, 50), vec![104, 105]);
        // A depth of zero disables the check entirely.
        assert!(watched_heights(&observed, 0).is_empty());
        assert!(watched_heights(&[], REORG_WATCH_DEPTH).is_empty());
    }

    // ── Applying a reorg to tracked transactions ─────────────────────────────

    #[test]
    fn a_reorg_marks_orphaned_transactions_unconfirmed() {
        let mut tracker = ReorgTracker::new();
        tracker.observe_confirmation(txid(0x01), 104);
        tracker.observe_confirmation(txid(0x02), 105);

        let observed = chain(0xAA, 105, 6);
        let canonical = forked_chain(0xAA, 0xBB, 105, 6, 104);
        let reorg = detect_reorg(&observed, &canonical)
            .expect("ordered input")
            .expect("a reorg was expected");

        let outcome = tracker.apply_reorg(&reorg);

        assert_eq!(outcome.unconfirmed, vec![txid(0x01), txid(0x02)]);
        assert!(outcome.untouched.is_empty());
        assert!(!outcome.requires_resync);

        let first = tracker.status(&txid(0x01)).expect("tracked");
        assert_eq!(first, TxStatus::Unconfirmed { orphaned_from: 104 });
        let second = tracker.status(&txid(0x02)).expect("tracked");
        assert_eq!(second, TxStatus::Unconfirmed { orphaned_from: 105 });
    }

    #[test]
    fn a_reorged_transaction_has_zero_confirmations() {
        let mut tracker = ReorgTracker::new();
        let deposit = txid(0x01);
        tracker.observe_confirmation(deposit, 105);

        let confirmed = tracker.status(&deposit).expect("tracked");
        assert_eq!(confirmed.confirmations(105), 1);

        let observed = chain(0xAA, 105, 6);
        let canonical = forked_chain(0xAA, 0xBB, 105, 6, 105);
        let reorg = detect_reorg(&observed, &canonical)
            .expect("ordered input")
            .expect("a reorg was expected");

        tracker.apply_reorg(&reorg);

        let unconfirmed = tracker.status(&deposit).expect("tracked");
        assert_eq!(unconfirmed.confirmations(105), 0);
    }

    #[test]
    fn a_reorg_leaves_transactions_below_the_split_alone() {
        // Only block 105 was orphaned. A deposit confirmed at 104 sits below
        // the fork height, so its confirmations stand.
        let mut tracker = ReorgTracker::new();
        tracker.observe_confirmation(txid(0x01), 104);
        tracker.observe_confirmation(txid(0x02), 105);

        let observed = chain(0xAA, 105, 6);
        let canonical = forked_chain(0xAA, 0xBB, 105, 6, 105);
        let reorg = detect_reorg(&observed, &canonical)
            .expect("ordered input")
            .expect("a reorg was expected");

        let outcome = tracker.apply_reorg(&reorg);

        assert_eq!(outcome.unconfirmed, vec![txid(0x02)]);
        assert_eq!(outcome.untouched, vec![txid(0x01)]);
        let untouched = tracker.status(&txid(0x01)).expect("tracked");
        assert_eq!(untouched, TxStatus::Confirmed { block_height: 104 });
    }

    #[test]
    fn a_transaction_reconfirmed_after_the_reorg_keeps_its_confirmations() {
        let mut tracker = ReorgTracker::new();
        let deposit = txid(0x01);
        tracker.observe_confirmation(deposit, 105);

        let observed = chain(0xAA, 105, 6);
        let canonical = forked_chain(0xAA, 0xBB, 105, 6, 105);
        let reorg = detect_reorg(&observed, &canonical)
            .expect("ordered input")
            .expect("a reorg was expected");

        // The deposit was re-mined in the replacement block at 105 before the
        // watcher noticed the reorg. Applying it must not undo that.
        tracker.apply_reorg(&reorg);
        tracker.observe_confirmation(deposit, 105);

        let status = tracker.status(&deposit).expect("tracked");
        assert_eq!(status, TxStatus::Confirmed { block_height: 105 });
        assert_eq!(status.confirmations(105), 1);
    }

    #[test]
    fn a_deep_reorg_flags_that_a_resync_is_required() {
        let mut tracker = ReorgTracker::new();
        tracker.observe_confirmation(txid(0x01), 103);

        let observed = chain(0xAA, 105, 6);
        let canonical = chain(0xBB, 105, 6);
        let reorg = detect_reorg(&observed, &canonical)
            .expect("ordered input")
            .expect("a reorg was expected");

        let outcome = tracker.apply_reorg(&reorg);

        assert!(outcome.requires_resync);
        let status = tracker.status(&txid(0x01)).expect("tracked");
        assert_eq!(status, TxStatus::Unconfirmed { orphaned_from: 103 });
    }

    #[test]
    fn mempool_transactions_survive_a_reorg_unchanged() {
        let mut tracker = ReorgTracker::new();
        let waiting = txid(0x01);
        tracker.observe_mempool(waiting);

        let observed = chain(0xAA, 105, 6);
        let canonical = forked_chain(0xAA, 0xBB, 105, 6, 105);
        let reorg = detect_reorg(&observed, &canonical)
            .expect("ordered input")
            .expect("a reorg was expected");

        let outcome = tracker.apply_reorg(&reorg);

        assert!(outcome.unconfirmed.is_empty());
        assert_eq!(tracker.status(&waiting), Some(TxStatus::Mempool));
    }

    // ── Mempool evictions ────────────────────────────────────────────────────

    #[test]
    fn mempool_evictions_are_detected() {
        let pending = vec![txid(0x01), txid(0x02), txid(0x03)];
        let mempool = vec![txid(0x02)];
        assert_eq!(
            detect_mempool_evictions(&pending, &mempool),
            vec![txid(0x01), txid(0x03)]
        );
    }

    #[test]
    fn a_full_mempool_has_no_evictions() {
        let pending = vec![txid(0x01), txid(0x02)];
        assert!(detect_mempool_evictions(&pending, &pending).is_empty());
        assert!(detect_mempool_evictions(&[], &pending).is_empty());
    }

    #[test]
    fn applying_evictions_marks_transactions_evicted() {
        let mut tracker = ReorgTracker::new();
        tracker.observe_mempool(txid(0x01));
        tracker.observe_mempool(txid(0x02));

        let evicted = tracker.apply_mempool_evictions(&[txid(0x02)]);

        assert_eq!(evicted, vec![txid(0x01)]);
        assert_eq!(tracker.status(&txid(0x01)), Some(TxStatus::Evicted));
        assert_eq!(tracker.status(&txid(0x02)), Some(TxStatus::Mempool));
        let status = tracker.status(&txid(0x01)).expect("tracked");
        assert_eq!(status.confirmations(200), 0);
    }

    #[test]
    fn applying_evictions_twice_is_a_no_op() {
        let mut tracker = ReorgTracker::new();
        tracker.observe_mempool(txid(0x01));

        assert_eq!(tracker.apply_mempool_evictions(&[]), vec![txid(0x01)]);
        // The transaction is no longer pending, so a second pass finds nothing.
        assert!(tracker.apply_mempool_evictions(&[]).is_empty());
        assert_eq!(tracker.status(&txid(0x01)), Some(TxStatus::Evicted));
    }

    #[test]
    fn a_confirmed_transaction_is_never_reported_as_evicted() {
        let mut tracker = ReorgTracker::new();
        let mined = txid(0x01);
        tracker.observe_mempool(mined);
        tracker.observe_confirmation(mined, 105);

        // It left the mempool because it was mined, not because it was
        // dropped, so it must not be marked evicted.
        assert!(tracker.apply_mempool_evictions(&[]).is_empty());
        assert_eq!(
            tracker.status(&mined),
            Some(TxStatus::Confirmed { block_height: 105 })
        );
    }

    #[test]
    fn an_empty_tracker_is_inert() {
        let tracker = ReorgTracker::new();
        assert!(tracker.is_empty());
        assert_eq!(tracker.len(), 0);
        assert!(tracker.pending_mempool().is_empty());
        assert_eq!(tracker.status(&txid(0x01)), None);
    }

    #[test]
    fn confirmations_are_never_negative_for_a_future_block() {
        let status = TxStatus::Confirmed { block_height: 200 };
        assert_eq!(status.confirmations(100), 0);
    }

    // ── Esplora transport ────────────────────────────────────────────────────

    fn client_for(server: &wiremock::MockServer) -> EsploraClient {
        let base = format!("{}/api", server.uri());
        EsploraClient::new(reqwest::Client::new(), &base)
    }

    #[tokio::test]
    async fn verify_recent_blocks_fetches_the_last_six_hashes() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        let agreed = "a".repeat(64);
        for height in 100..=105u64 {
            Mock::given(method("GET"))
                .and(path(format!("/api/block-height/{height}")))
                .respond_with(ResponseTemplate::new(200).set_body_string(format!("\"{agreed}\"")))
                .mount(&server)
                .await;
        }

        let observed = chain(0xAA, 105, 6);
        let reorg = verify_recent_blocks(&client_for(&server), &observed)
            .await
            .expect("verification succeeded");

        assert_eq!(reorg, None);
    }

    #[tokio::test]
    async fn verify_recent_blocks_reports_a_reorg_against_a_mock_node() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        // Blocks 100..=104 agree; 105 has been replaced.
        let agreed = "a".repeat(64);
        let replaced = "b".repeat(64);
        for height in 100..=104u64 {
            Mock::given(method("GET"))
                .and(path(format!("/api/block-height/{height}")))
                .respond_with(ResponseTemplate::new(200).set_body_string(format!("\"{agreed}\"")))
                .mount(&server)
                .await;
        }
        Mock::given(method("GET"))
            .and(path("/api/block-height/105"))
            .respond_with(ResponseTemplate::new(200).set_body_string(format!("\"{replaced}\"")))
            .mount(&server)
            .await;

        let observed = chain(0xAA, 105, 6);
        let reorg = verify_recent_blocks(&client_for(&server), &observed)
            .await
            .expect("verification succeeded")
            .expect("a reorg was expected");

        assert_eq!(reorg.kind, ReorgKind::Shallow);
        assert_eq!(reorg.fork_height, 105);
    }

    #[tokio::test]
    async fn verify_recent_blocks_does_nothing_without_recorded_blocks() {
        use wiremock::MockServer;

        let server = MockServer::start().await;
        let reorg = verify_recent_blocks(&client_for(&server), &[])
            .await
            .expect("verification succeeded");

        assert_eq!(reorg, None);
    }

    #[tokio::test]
    async fn a_malformed_esplora_hash_is_an_error() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/block-height/105"))
            .respond_with(ResponseTemplate::new(200).set_body_string("\"not-a-hash\""))
            .mount(&server)
            .await;

        let observed = chain(0xAA, 105, 1);
        let result = verify_recent_blocks(&client_for(&server), &observed).await;

        assert!(
            matches!(result, Err(ReorgError::InvalidBlockHash(_))),
            "expected InvalidBlockHash, got {result:?}"
        );
    }

    #[tokio::test]
    async fn an_esplora_http_error_is_an_error_not_a_reorg() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/block-height/105"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;

        let observed = chain(0xAA, 105, 1);
        let result = verify_recent_blocks(&client_for(&server), &observed).await;

        assert!(
            matches!(result, Err(ReorgError::Transport { .. })),
            "expected Transport, got {result:?}"
        );
    }

    #[tokio::test]
    async fn mempool_txids_are_parsed_from_the_node_listing() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/mem-pool/txids"))
            .respond_with(ResponseTemplate::new(200).set_body_string(format!(
                "[\"{}\",\"{}\"]",
                "1".repeat(64),
                "2".repeat(64)
            )))
            .mount(&server)
            .await;

        let mempool = client_for(&server)
            .mempool_txids()
            .await
            .expect("mempool listing parsed");

        assert_eq!(mempool.len(), 2);
        assert_eq!(mempool[0], Txid::from_bytes([0x11; 32]));
        assert_eq!(mempool[1], Txid::from_bytes([0x22; 32]));
    }

    #[tokio::test]
    async fn a_malformed_mempool_listing_is_an_error() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/mem-pool/txids"))
            .respond_with(ResponseTemplate::new(200).set_body_string("[\"short\"]"))
            .mount(&server)
            .await;

        let result = client_for(&server).mempool_txids().await;

        assert!(
            matches!(result, Err(ReorgError::InvalidTxid(_))),
            "expected InvalidTxid, got {result:?}"
        );
    }

    #[tokio::test]
    async fn tip_height_is_read_from_the_node() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/blocks/tip/height"))
            .respond_with(ResponseTemplate::new(200).set_body_string("874321"))
            .mount(&server)
            .await;

        let tip = client_for(&server).tip_height().await.expect("tip read");

        assert_eq!(tip, 874_321);
    }

    #[test]
    fn a_trailing_slash_in_the_base_url_is_trimmed() {
        let http = reqwest::Client::new();
        let client = EsploraClient::new(http, "https://example.test/api/");
        assert_eq!(client.base_url(), "https://example.test/api");
    }
}
