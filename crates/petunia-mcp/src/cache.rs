// SPDX-License-Identifier: MIT OR Apache-2.0

use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::broadcast;

const MAX_CACHE_ENTRIES: usize = 2048;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ReadCacheKey {
    pub user_email: String,
    pub pack_id: String,
    pub canonical_tool_id: String,
    pub args_sha256: String,
    pub schema_hash: String,
}

#[derive(Debug, Clone)]
pub struct CachedReadValue {
    pub output: Value,
}

struct CacheEntry {
    value: CachedReadValue,
    expires_at: Instant,
}

enum Slot {
    Ready(CacheEntry),
    InFlight(broadcast::Sender<Result<CachedReadValue, String>>),
}

/// Principal-scoped TTL read cache with concurrent in-flight coalescing (`SPEC.md` §7.2).
///
/// Only declared `EffectClass::Read` tools with `ttl > 0` may use this cache.
/// Errors, 401/403/409 responses, and mutating tools are NEVER cached.
#[derive(Clone, Default)]
pub struct ReadCache {
    inner: Arc<Mutex<HashMap<ReadCacheKey, Slot>>>,
}

pub enum CacheLookup {
    Hit(CachedReadValue),
    Follower(broadcast::Receiver<Result<CachedReadValue, String>>),
    Leader(InFlightGuard),
}

pub struct InFlightGuard {
    cache: ReadCache,
    key: ReadCacheKey,
    tx: broadcast::Sender<Result<CachedReadValue, String>>,
    completed: bool,
}

impl InFlightGuard {
    /// Stores a successful read result in the cache and wakes all coalesced waiters.
    pub fn finish_ok(mut self, value: CachedReadValue, ttl: Duration) {
        self.completed = true;
        {
            let mut map = self.cache.inner.lock().unwrap();
            if map.len() >= MAX_CACHE_ENTRIES {
                let now = Instant::now();
                map.retain(|_, slot| match slot {
                    Slot::Ready(e) => e.expires_at > now,
                    Slot::InFlight(_) => true,
                });
                if map.len() >= MAX_CACHE_ENTRIES
                    && let Some(evict_k) = map
                        .iter()
                        .find_map(|(k, s)| matches!(s, Slot::Ready(_)).then(|| k.clone()))
                {
                    map.remove(&evict_k);
                }
            }
            map.insert(
                self.key.clone(),
                Slot::Ready(CacheEntry {
                    value: value.clone(),
                    expires_at: Instant::now() + ttl,
                }),
            );
        }
        let _ = self.tx.send(Ok(value));
    }

    /// Removes the in-flight slot without caching and notifies waiters of the error.
    pub fn finish_err(mut self, err_msg: String) {
        self.completed = true;
        {
            let mut map = self.cache.inner.lock().unwrap();
            if matches!(map.get(&self.key), Some(Slot::InFlight(_))) {
                map.remove(&self.key);
            }
        }
        let _ = self.tx.send(Err(err_msg));
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if !self.completed {
            let mut map = self.cache.inner.lock().unwrap();
            if matches!(map.get(&self.key), Some(Slot::InFlight(_))) {
                map.remove(&self.key);
            }
            let _ = self.tx.send(Err("in-flight cached read aborted".to_string()));
        }
    }
}

impl ReadCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn lookup_or_begin(&self, key: ReadCacheKey) -> CacheLookup {
        let mut map = self.inner.lock().unwrap();
        let now = Instant::now();
        if let Some(slot) = map.get(&key) {
            match slot {
                Slot::Ready(entry) if entry.expires_at > now => {
                    return CacheLookup::Hit(entry.value.clone());
                }
                Slot::InFlight(tx) => {
                    return CacheLookup::Follower(tx.subscribe());
                }
                Slot::Ready(_) => {
                    map.remove(&key);
                }
            }
        }

        let (tx, _rx) = broadcast::channel(1);
        map.insert(key.clone(), Slot::InFlight(tx.clone()));
        CacheLookup::Leader(InFlightGuard {
            cache: self.clone(),
            key,
            tx,
            completed: false,
        })
    }

    pub fn clear_for_pack(&self, pack_id: &str) {
        let mut map = self.inner.lock().unwrap();
        map.retain(|k, s| k.pack_id != pack_id || matches!(s, Slot::InFlight(_)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn coalesces_concurrent_reads_and_isolates_principals() {
        let cache = ReadCache::new();
        let key_alice = ReadCacheKey {
            user_email: "alice@example.com".into(),
            pack_id: "erp".into(),
            canonical_tool_id: "erp::get_job".into(),
            args_sha256: "abc".into(),
            schema_hash: "s1".into(),
        };
        let key_bob = ReadCacheKey {
            user_email: "bob@example.com".into(),
            ..key_alice.clone()
        };

        let leader = match cache.lookup_or_begin(key_alice.clone()) {
            CacheLookup::Leader(g) => g,
            _ => panic!("expected leader"),
        };
        let mut follower = match cache.lookup_or_begin(key_alice.clone()) {
            CacheLookup::Follower(rx) => rx,
            _ => panic!("expected follower"),
        };
        // Different principal must NEVER hit Alice's slot!
        assert!(matches!(
            cache.lookup_or_begin(key_bob),
            CacheLookup::Leader(_)
        ));

        leader.finish_ok(
            CachedReadValue {
                output: json!({"job": 42}),
            },
            Duration::from_secs(30),
        );
        let got = follower.recv().await.unwrap().unwrap();
        assert_eq!(got.output, json!({"job": 42}));

        assert!(matches!(
            cache.lookup_or_begin(key_alice),
            CacheLookup::Hit(v) if v.output == json!({"job": 42})
        ));
    }
}
