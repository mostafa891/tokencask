use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::{Mutex, MutexGuard};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PySequence, PyString};
use quick_cache::sync::Cache;

/// Per-key token bucket state.
/// Analogous to a C++ struct holding a `double` and `std::chrono::steady_clock::time_point`.
struct Bucket {
    tokens: f64,
    // Monotonic clock (like `std::chrono::steady_clock`): never goes backward on NTP sync.
    last_refill: Instant,
}

/// Thread-safe, bounded in-memory Token Bucket engine backed by Rust.
///
/// Uses `quick_cache` (S3-FIFO O(1) eviction) storing `Arc<Mutex<Bucket>>`
/// (like `shared_ptr<Mutex<Bucket>>` in C++) so keys never contend with each other
/// and cache eviction never holds a per-bucket lock (deadlock-free).
#[pyclass]
pub struct RustMemoryEngine {
    cache: Cache<String, Arc<Mutex<Bucket>>>,
}

fn validate_key(key: &str) -> PyResult<()> {
    if key.is_empty() {
        return Err(PyValueError::new_err("key must not be empty"));
    }
    Ok(())
}

fn validate_rate_params(capacity: f64, refill_rate: f64) -> PyResult<()> {
    if !capacity.is_finite() || capacity <= 0.0 {
        return Err(PyValueError::new_err("capacity must be > 0"));
    }
    if !refill_rate.is_finite() || refill_rate <= 0.0 {
        return Err(PyValueError::new_err("refill_rate must be > 0"));
    }
    Ok(())
}

fn validate_non_negative(value: f64, name: &str) -> PyResult<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(PyValueError::new_err(format!("{name} must be >= 0")));
    }
    Ok(())
}

/// Returns indices sorted lexicographically by key and rejects duplicate keys.
/// Acquiring per-bucket mutexes in this canonical order prevents AB/BA deadlocks.
fn canonical_order_and_check_dups<'a>(
    keys: impl Iterator<Item = &'a str>,
    len: usize,
) -> PyResult<Vec<usize>> {
    let key_vec: Vec<&'a str> = keys.collect();
    let mut order: Vec<usize> = (0..len).collect();
    order.sort_by(|&i, &j| key_vec[i].cmp(key_vec[j]));
    for pair in order.windows(2) {
        if key_vec[pair[0]] == key_vec[pair[1]] {
            return Err(PyValueError::new_err(
                "duplicate key in multi-limit operation",
            ));
        }
    }
    Ok(order)
}

/// Computes refilled tokens at `now` without mutating `bucket`.
#[inline]
fn compute_refilled(bucket: &Bucket, now: Instant, capacity: f64, refill_rate: f64) -> f64 {
    let elapsed = now.saturating_duration_since(bucket.last_refill).as_secs_f64();
    (bucket.tokens + elapsed * refill_rate).min(capacity)
}

impl RustMemoryEngine {
    /// Looks up an existing bucket or inserts a full one on cache miss.
    fn get_or_create_bucket(&self, key: &str, capacity: f64) -> Arc<Mutex<Bucket>> {
        self.cache
            .get_or_insert_with(key, || {
                Ok::<_, Infallible>(Arc::new(Mutex::new(Bucket {
                    tokens: capacity,
                    last_refill: Instant::now(),
                })))
            })
            .expect("infallible bucket initialization")
    }
}

#[pymethods]
impl RustMemoryEngine {
    #[new]
    #[pyo3(signature = (max_keys=100_000))]
    fn new(max_keys: usize) -> PyResult<Self> {
        if max_keys == 0 {
            return Err(PyValueError::new_err("max_keys must be > 0"));
        }
        Ok(Self {
            cache: Cache::new(max_keys),
        })
    }

    /// Checks availability and consumes `cost` tokens if sufficient.
    ///
    /// Returns `(allowed, remaining, retry_after, reset_after)`.
    /// When `cost == 0.0`, performs a non-mutating dry-run peek.
    fn check_and_consume(
        &self,
        key: &str,
        capacity: f64,
        refill_rate: f64,
        cost: f64,
    ) -> PyResult<(bool, f64, f64, f64)> {
        validate_key(key)?;
        validate_rate_params(capacity, refill_rate)?;
        validate_non_negative(cost, "cost")?;

        if cost > capacity {
            return Err(PyValueError::new_err("cost exceeds bucket capacity"));
        }

        // Dry-run peek: never inserts or mutates stored state.
        if cost == 0.0 {
            return Ok(match self.cache.get(key) {
                None => (true, capacity, 0.0, 0.0),
                Some(entry) => {
                    // RAII lock guard: capture `now` inside the critical section.
                    let bucket = entry.lock();
                    let now = Instant::now();
                    let current = compute_refilled(&bucket, now, capacity, refill_rate);
                    let reset_after = ((capacity - current) / refill_rate).max(0.0);
                    (true, current, 0.0, reset_after)
                }
            });
        }

        let entry = self.get_or_create_bucket(key, capacity);
        let mut bucket = entry.lock();
        let now = Instant::now();
        let current = compute_refilled(&bucket, now, capacity, refill_rate);

        if current >= cost {
            let remaining = current - cost;
            bucket.tokens = remaining;
            bucket.last_refill = bucket.last_refill.max(now);
            let reset_after = ((capacity - remaining) / refill_rate).max(0.0);
            Ok((true, remaining, 0.0, reset_after))
        } else {
            // Rejected: do NOT mutate bucket state.
            let retry_after = (cost - current) / refill_rate;
            let reset_after = ((capacity - current) / refill_rate).max(0.0);
            Ok((false, current, retry_after, reset_after))
        }
    }

    /// Unconditionally deducts `cost` tokens (allowing temporary negative debt),
    /// optionally clamped by `max_debt` for post-request LLM usage tracking.
    ///
    /// Returns `(allowed, remaining, retry_after, reset_after)`.
    #[pyo3(signature = (key, capacity, refill_rate, cost, max_debt=None))]
    fn force_consume(
        &self,
        key: &str,
        capacity: f64,
        refill_rate: f64,
        cost: f64,
        max_debt: Option<f64>,
    ) -> PyResult<(bool, f64, f64, f64)> {
        validate_key(key)?;
        validate_rate_params(capacity, refill_rate)?;
        validate_non_negative(cost, "cost")?;
        if let Some(limit) = max_debt {
            validate_non_negative(limit, "max_debt")?;
        }

        if cost == 0.0 {
            return Ok(match self.cache.get(key) {
                None => (true, capacity, 0.0, 0.0),
                Some(entry) => {
                    let bucket = entry.lock();
                    let now = Instant::now();
                    let current = compute_refilled(&bucket, now, capacity, refill_rate);
                    let reset_after = ((capacity - current) / refill_rate).max(0.0);
                    (true, current, 0.0, reset_after)
                }
            });
        }

        let entry = self.get_or_create_bucket(key, capacity);
        let mut bucket = entry.lock();
        let now = Instant::now();
        let current = compute_refilled(&bucket, now, capacity, refill_rate);

        // Prevent `-inf` overflow when unbounded debt is used with huge costs.
        let mut remaining = (current - cost).max(f64::MIN / 2.0);
        if let Some(debt_limit) = max_debt {
            remaining = remaining.max(-debt_limit);
        }
        // Normalize IEEE 754 `-0.0` to `+0.0`.
        if remaining == 0.0 {
            remaining = 0.0;
        }

        bucket.tokens = remaining;
        bucket.last_refill = bucket.last_refill.max(now);
        let reset_after = ((capacity - remaining) / refill_rate).max(0.0);
        Ok((true, remaining, 0.0, reset_after))
    }

    /// Refunds `amount` tokens back into the bucket, capped at `capacity`.
    ///
    /// Returns `(allowed, remaining, retry_after, reset_after)`.
    fn refund(
        &self,
        key: &str,
        capacity: f64,
        refill_rate: f64,
        amount: f64,
    ) -> PyResult<(bool, f64, f64, f64)> {
        validate_key(key)?;
        validate_rate_params(capacity, refill_rate)?;
        validate_non_negative(amount, "amount")?;

        let Some(entry) = self.cache.get(key) else {
            return Ok((true, capacity, 0.0, 0.0));
        };

        let mut bucket = entry.lock();
        let now = Instant::now();
        let current = compute_refilled(&bucket, now, capacity, refill_rate);

        if amount == 0.0 {
            let reset_after = ((capacity - current) / refill_rate).max(0.0);
            return Ok((true, current, 0.0, reset_after));
        }

        let remaining = (current + amount).min(capacity);
        bucket.tokens = remaining;
        bucket.last_refill = bucket.last_refill.max(now);
        let reset_after = ((capacity - remaining) / refill_rate).max(0.0);
        Ok((true, remaining, 0.0, reset_after))
    }

    /// Atomically checks and consumes multiple buckets using all-or-nothing semantics.
    ///
    /// Locks are acquired in canonical lexicographical key order (similar to `std::scoped_lock`
    /// in C++) so concurrent callers with opposite rule orders can never deadlock.
    /// Uses a zero-allocation stack fast path for the common 2-rule case (e.g., RPM + TPM).
    fn check_and_consume_multi(
        &self,
        items: &Bound<'_, PySequence>,
    ) -> PyResult<Vec<(bool, f64, f64, f64)>> {
        let n = items.len()?;
        if n == 0 {
            return Ok(Vec::new());
        }

        if n == 2 {
            let (k0_obj, c0, r0, cost0): (Bound<'_, PyString>, f64, f64, f64) =
                items.get_item(0)?.extract()?;
            let (k1_obj, c1, r1, cost1): (Bound<'_, PyString>, f64, f64, f64) =
                items.get_item(1)?.extract()?;
            let k0_cow = k0_obj.to_cow()?;
            let k1_cow = k1_obj.to_cow()?;
            let k0: &str = k0_cow.as_ref();
            let k1: &str = k1_cow.as_ref();

            validate_key(k0)?;
            validate_rate_params(c0, r0)?;
            validate_non_negative(cost0, "cost")?;
            if cost0 > c0 {
                return Err(PyValueError::new_err("cost exceeds bucket capacity"));
            }
            validate_key(k1)?;
            validate_rate_params(c1, r1)?;
            validate_non_negative(cost1, "cost")?;
            if cost1 > c1 {
                return Err(PyValueError::new_err("cost exceeds bucket capacity"));
            }
            if k0 == k1 {
                return Err(PyValueError::new_err(
                    "duplicate key in multi-limit operation",
                ));
            }

            let swapped = k0 > k1;
            let (ka, ca, ra, costa, kb, cb, rb, costb) = if swapped {
                (k1, c1, r1, cost1, k0, c0, r0, cost0)
            } else {
                (k0, c0, r0, cost0, k1, c1, r1, cost1)
            };

            let mut created_a = false;
            let ea = if costa > 0.0 {
                Some(
                    self.cache
                        .get_or_insert_with(ka, || {
                            created_a = true;
                            Ok::<_, Infallible>(Arc::new(Mutex::new(Bucket {
                                tokens: ca,
                                last_refill: Instant::now(),
                            })))
                        })
                        .expect("infallible bucket initialization"),
                )
            } else {
                self.cache.get(ka)
            };

            let mut created_b = false;
            let eb = if costb > 0.0 {
                Some(
                    self.cache
                        .get_or_insert_with(kb, || {
                            created_b = true;
                            Ok::<_, Infallible>(Arc::new(Mutex::new(Bucket {
                                tokens: cb,
                                last_refill: Instant::now(),
                            })))
                        })
                        .expect("infallible bucket initialization"),
                )
            } else {
                self.cache.get(kb)
            };

            let mut ga = ea.as_ref().map(|arc| arc.lock());
            let mut gb = eb.as_ref().map(|arc| arc.lock());
            let now = Instant::now();

            let cur_a = match ga.as_ref() {
                Some(b) => compute_refilled(b, now, ca, ra),
                None => ca,
            };
            let cur_b = match gb.as_ref() {
                Some(b) => compute_refilled(b, now, cb, rb),
                None => cb,
            };

            let all_allowed =
                (costa == 0.0 || cur_a >= costa) && (costb == 0.0 || cur_b >= costb);

            let res_a = if all_allowed {
                if costa > 0.0 {
                    let mut remaining = cur_a - costa;
                    if remaining == 0.0 {
                        remaining = 0.0;
                    }
                    if let Some(b) = ga.as_mut() {
                        b.tokens = remaining;
                        b.last_refill = b.last_refill.max(now);
                    }
                    (true, remaining, 0.0, ((ca - remaining) / ra).max(0.0))
                } else {
                    (true, cur_a, 0.0, ((ca - cur_a) / ra).max(0.0))
                }
            } else {
                let ok = costa == 0.0 || cur_a >= costa;
                let retry = if ok { 0.0 } else { (costa - cur_a) / ra };
                (ok, cur_a, retry, ((ca - cur_a) / ra).max(0.0))
            };

            let res_b = if all_allowed {
                if costb > 0.0 {
                    let mut remaining = cur_b - costb;
                    if remaining == 0.0 {
                        remaining = 0.0;
                    }
                    if let Some(b) = gb.as_mut() {
                        b.tokens = remaining;
                        b.last_refill = b.last_refill.max(now);
                    }
                    (true, remaining, 0.0, ((cb - remaining) / rb).max(0.0))
                } else {
                    (true, cur_b, 0.0, ((cb - cur_b) / rb).max(0.0))
                }
            } else {
                let ok = costb == 0.0 || cur_b >= costb;
                let retry = if ok { 0.0 } else { (costb - cur_b) / rb };
                (ok, cur_b, retry, ((cb - cur_b) / rb).max(0.0))
            };

            // Release both bucket locks before touching cache shard locks during rollback.
            drop(gb);
            drop(ga);
            if !all_allowed {
                if created_a {
                    if let Some(ref arc) = ea {
                        self.cache.remove_if(ka, |v| {
                            Arc::ptr_eq(v, arc) && Arc::strong_count(v) == 2
                        });
                    }
                }
                if created_b {
                    if let Some(ref arc) = eb {
                        self.cache.remove_if(kb, |v| {
                            Arc::ptr_eq(v, arc) && Arc::strong_count(v) == 2
                        });
                    }
                }
            }

            return Ok(if swapped {
                vec![res_b, res_a]
            } else {
                vec![res_a, res_b]
            });
        }

        let mut raw_items: Vec<(Bound<'_, PyString>, f64, f64, f64)> = Vec::with_capacity(n);
        for idx in 0..n {
            raw_items.push(items.get_item(idx)?.extract()?);
        }
        let mut cow_keys: Vec<std::borrow::Cow<'_, str>> = Vec::with_capacity(n);
        for (key_obj, capacity, refill_rate, cost) in &raw_items {
            let key_cow = key_obj.to_cow()?;
            validate_key(key_cow.as_ref())?;
            validate_rate_params(*capacity, *refill_rate)?;
            validate_non_negative(*cost, "cost")?;
            if *cost > *capacity {
                return Err(PyValueError::new_err("cost exceeds bucket capacity"));
            }
            cow_keys.push(key_cow);
        }

        let order = canonical_order_and_check_dups(cow_keys.iter().map(|c| c.as_ref()), n)?;

        let mut was_newly_created = vec![false; n];
        let entries: Vec<Option<Arc<Mutex<Bucket>>>> = order
            .iter()
            .enumerate()
            .map(|(pos, &orig)| {
                let (_, capacity, _, cost) = &raw_items[orig];
                let key = cow_keys[orig].as_ref();
                if *cost > 0.0 {
                    let mut created = false;
                    let arc = self
                        .cache
                        .get_or_insert_with(key, || {
                            created = true;
                            Ok::<_, Infallible>(Arc::new(Mutex::new(Bucket {
                                tokens: *capacity,
                                last_refill: Instant::now(),
                            })))
                        })
                        .expect("infallible bucket initialization");
                    was_newly_created[pos] = created;
                    Some(arc)
                } else {
                    self.cache.get(key)
                }
            })
            .collect();

        let mut guards: Vec<Option<MutexGuard<'_, Bucket>>> = entries
            .iter()
            .map(|opt| opt.as_ref().map(|arc| arc.lock()))
            .collect();
        let now = Instant::now();

        let currents: Vec<f64> = order
            .iter()
            .enumerate()
            .map(|(pos, &orig)| {
                let (_, capacity, refill_rate, _) = &raw_items[orig];
                match guards[pos].as_ref() {
                    Some(bucket) => compute_refilled(bucket, now, *capacity, *refill_rate),
                    None => *capacity,
                }
            })
            .collect();

        let all_allowed = (0..order.len()).all(|pos| {
            let cost = raw_items[order[pos]].3;
            cost == 0.0 || currents[pos] >= cost
        });
        let mut results = vec![(false, 0.0, 0.0, 0.0); n];

        for (pos, &orig) in order.iter().enumerate() {
            let (_, capacity, refill_rate, cost) = &raw_items[orig];
            let current = currents[pos];
            if all_allowed {
                if *cost > 0.0 {
                    let mut remaining = current - *cost;
                    if remaining == 0.0 {
                        remaining = 0.0;
                    }
                    if let Some(bucket) = guards[pos].as_mut() {
                        bucket.tokens = remaining;
                        bucket.last_refill = bucket.last_refill.max(now);
                    }
                    let reset_after = ((*capacity - remaining) / *refill_rate).max(0.0);
                    results[orig] = (true, remaining, 0.0, reset_after);
                } else {
                    let reset_after = ((*capacity - current) / *refill_rate).max(0.0);
                    results[orig] = (true, current, 0.0, reset_after);
                }
            } else {
                // Rejected: zero mutations on ANY bucket; cost == 0.0 peeks stay allowed.
                let item_allowed = *cost == 0.0 || current >= *cost;
                let retry_after = if item_allowed {
                    0.0
                } else {
                    (*cost - current) / *refill_rate
                };
                let reset_after = ((*capacity - current) / *refill_rate).max(0.0);
                results[orig] = (item_allowed, current, retry_after, reset_after);
            }
        }

        // Release all bucket locks before touching cache shard locks during reject rollback.
        drop(guards);
        if !all_allowed {
            for (pos, &orig) in order.iter().enumerate() {
                if was_newly_created[pos] {
                    if let Some(ref arc) = entries[pos] {
                        self.cache.remove_if(cow_keys[orig].as_ref(), |v| {
                            Arc::ptr_eq(v, arc) && Arc::strong_count(v) == 2
                        });
                    }
                }
            }
        }

        Ok(results)
    }

    /// Atomically force-consumes multiple buckets in canonical lock order.
    fn force_consume_multi(
        &self,
        items: Vec<(String, f64, f64, f64, Option<f64>)>,
    ) -> PyResult<Vec<(bool, f64, f64, f64)>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        for (key, capacity, refill_rate, cost, max_debt) in &items {
            validate_key(key)?;
            validate_rate_params(*capacity, *refill_rate)?;
            validate_non_negative(*cost, "cost")?;
            if let Some(limit) = max_debt {
                validate_non_negative(*limit, "max_debt")?;
            }
        }

        let order = canonical_order_and_check_dups(
            items.iter().map(|it| it.0.as_str()),
            items.len(),
        )?;

        let entries: Vec<Option<Arc<Mutex<Bucket>>>> = order
            .iter()
            .map(|&orig| {
                let (key, capacity, _, cost, _) = &items[orig];
                if *cost > 0.0 {
                    Some(self.get_or_create_bucket(key, *capacity))
                } else {
                    self.cache.get(key)
                }
            })
            .collect();

        let mut guards: Vec<Option<MutexGuard<'_, Bucket>>> = entries
            .iter()
            .map(|opt| opt.as_ref().map(|arc| arc.lock()))
            .collect();
        let now = Instant::now();

        let mut results = vec![(false, 0.0, 0.0, 0.0); items.len()];
        for (pos, &orig) in order.iter().enumerate() {
            let (_, capacity, refill_rate, cost, max_debt) = &items[orig];
            if *cost == 0.0 {
                let current = match guards[pos].as_ref() {
                    Some(bucket) => compute_refilled(bucket, now, *capacity, *refill_rate),
                    None => *capacity,
                };
                let reset_after = ((*capacity - current) / *refill_rate).max(0.0);
                results[orig] = (true, current, 0.0, reset_after);
                continue;
            }

            let bucket = guards[pos].as_mut().expect("non-zero consume allocates bucket");
            let current = compute_refilled(bucket, now, *capacity, *refill_rate);
            let mut remaining = (current - *cost).max(f64::MIN / 2.0);
            if let Some(debt_limit) = *max_debt {
                remaining = remaining.max(-debt_limit);
            }
            if remaining == 0.0 {
                remaining = 0.0;
            }
            bucket.tokens = remaining;
            bucket.last_refill = bucket.last_refill.max(now);
            let reset_after = ((*capacity - remaining) / *refill_rate).max(0.0);
            results[orig] = (true, remaining, 0.0, reset_after);
        }

        Ok(results)
    }

    /// Atomically refunds multiple existing buckets in canonical lock order without inserting unseen keys.
    fn refund_multi(
        &self,
        items: Vec<(String, f64, f64, f64)>,
    ) -> PyResult<Vec<(bool, f64, f64, f64)>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        for (key, capacity, refill_rate, amount) in &items {
            validate_key(key)?;
            validate_rate_params(*capacity, *refill_rate)?;
            validate_non_negative(*amount, "amount")?;
        }

        let order = canonical_order_and_check_dups(
            items.iter().map(|it| it.0.as_str()),
            items.len(),
        )?;

        let entries: Vec<Option<Arc<Mutex<Bucket>>>> = order
            .iter()
            .map(|&orig| self.cache.get(items[orig].0.as_str()))
            .collect();

        let mut guards: Vec<Option<MutexGuard<'_, Bucket>>> = entries
            .iter()
            .map(|opt| opt.as_ref().map(|arc| arc.lock()))
            .collect();
        let now = Instant::now();

        let mut results = vec![(false, 0.0, 0.0, 0.0); items.len()];
        for (pos, &orig) in order.iter().enumerate() {
            let (_, capacity, refill_rate, amount) = &items[orig];
            let Some(bucket) = guards[pos].as_mut() else {
                results[orig] = (true, *capacity, 0.0, 0.0);
                continue;
            };
            let current = compute_refilled(bucket, now, *capacity, *refill_rate);
            if *amount == 0.0 {
                let reset_after = ((*capacity - current) / *refill_rate).max(0.0);
                results[orig] = (true, current, 0.0, reset_after);
                continue;
            }
            let mut remaining = (current + *amount).min(*capacity);
            if remaining == 0.0 {
                remaining = 0.0;
            }
            bucket.tokens = remaining;
            bucket.last_refill = bucket.last_refill.max(now);
            let reset_after = ((*capacity - remaining) / *refill_rate).max(0.0);
            results[orig] = (true, remaining, 0.0, reset_after);
        }

        Ok(results)
    }

    /// Number of keys currently stored in the in-memory cache.
    fn len(&self) -> usize {
        self.cache.len()
    }

    /// Removes all keys from the in-memory cache without holding the GIL.
    fn clear(&self, py: Python<'_>) {
        py.allow_threads(|| self.cache.clear());
    }
}

const MAX_REJECTION_TTL_SECS: f64 = 86_400.0;

#[derive(Clone, Copy)]
struct RejectionEntry {
    seq: u64,
    blocked_until: Instant,
    recorded_at: Instant,
    min_rejected_cost: f64,
    limit: f64,
    remaining_at_reject: f64,
    refill_rate: f64,
    retry_after_at_record: f64,
    reset_after_at_record: f64,
}

/// Bounded, thread-safe local negative cache for recently rejected rate-limit keys.
///
/// Stores copyable value entries (`#[derive(Clone, Copy)]`, like a plain C++ struct)
/// inside `quick_cache::sync::Cache` to short-circuit floods without hitting Redis/PostgreSQL.
/// Uses an `AtomicU64` invalidation epoch with Dekker double-checking to prevent in-flight
/// `allow()` calls from recording stale rejections after a concurrent `refund()` or `clear()`.
#[pyclass]
pub struct RustRejectionCache {
    cache: Cache<String, RejectionEntry>,
    max_ttl: f64,
    epoch: AtomicU64,
    insert_seq: AtomicU64,
}

#[pymethods]
impl RustRejectionCache {
    #[new]
    #[pyo3(signature = (max_keys=10_000, max_ttl=5.0))]
    fn new(max_keys: usize, max_ttl: f64) -> PyResult<Self> {
        if max_keys == 0 {
            return Err(PyValueError::new_err("max_keys must be > 0"));
        }
        if !max_ttl.is_finite() || max_ttl <= 0.0 || max_ttl > MAX_REJECTION_TTL_SECS {
            return Err(PyValueError::new_err("max_ttl must be in (0, 86400]"));
        }
        Ok(Self {
            cache: Cache::new(max_keys),
            max_ttl,
            epoch: AtomicU64::new(0),
            insert_seq: AtomicU64::new(0),
        })
    }

    /// Returns the current invalidation epoch for ABA-safe in-flight rejection recording.
    fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Returns `Some((remaining, retry_after, reset_after))` when `key` is still blocked
    /// for `cost`, or `None` on cache miss, expiry, or lower cost than previously rejected.
    fn check(&self, key: &str, cost: f64) -> PyResult<Option<(f64, f64, f64)>> {
        validate_key(key)?;
        validate_non_negative(cost, "cost")?;

        if cost == 0.0 {
            return Ok(None);
        }

        let Some(entry) = self.cache.get(key) else {
            return Ok(None);
        };

        let now = Instant::now();
        if now >= entry.blocked_until {
            self.cache.remove_if(key, |v| now >= v.blocked_until);
            return Ok(None);
        }

        // Cost-aware bypass: a smaller request might still succeed on the real backend.
        if cost < entry.min_rejected_cost {
            return Ok(None);
        }

        let elapsed = now.saturating_duration_since(entry.recorded_at).as_secs_f64();
        let base_retry = (entry.retry_after_at_record - elapsed).max(0.0);
        let retry_after = base_retry + ((cost - entry.min_rejected_cost) / entry.refill_rate);
        if !retry_after.is_finite() || retry_after <= 0.0 {
            return Ok(None);
        }

        let mut remaining = (entry.remaining_at_reject + elapsed * entry.refill_rate).min(entry.limit);
        if remaining == 0.0 {
            remaining = 0.0;
        }
        let reset_after = (entry.reset_after_at_record - elapsed).max(0.0);
        Ok(Some((remaining, retry_after, reset_after)))
    }

    /// Records a rejected check for `key` with TTL capped at `max_ttl`.
    /// When `expected_epoch` is supplied, skips insertion (or rolls it back) if any
    /// `invalidate()` or `clear()` bumped the epoch while the backend call was in flight.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (key, cost, limit, remaining, refill_rate, retry_after, reset_after, expected_epoch=None))]
    fn record(
        &self,
        key: &str,
        cost: f64,
        limit: f64,
        remaining: f64,
        refill_rate: f64,
        retry_after: f64,
        reset_after: f64,
        expected_epoch: Option<u64>,
    ) -> PyResult<bool> {
        validate_key(key)?;
        validate_rate_params(limit, refill_rate)?;
        validate_non_negative(cost, "cost")?;
        if !remaining.is_finite() {
            return Err(PyValueError::new_err("remaining must be finite"));
        }
        validate_non_negative(retry_after, "retry_after")?;
        validate_non_negative(reset_after, "reset_after")?;

        if cost == 0.0 || retry_after == 0.0 {
            return Ok(false);
        }

        if let Some(exp) = expected_epoch {
            if self.epoch.load(Ordering::SeqCst) != exp {
                return Ok(false);
            }
        }

        let effective_ttl = retry_after.min(self.max_ttl);
        let ttl_dur = Duration::from_secs_f64(effective_ttl);
        if ttl_dur.is_zero() {
            return Ok(false);
        }

        let now = Instant::now();
        let Some(blocked_until) = now.checked_add(ttl_dur) else {
            return Ok(false);
        };

        let normalized_remaining = if remaining == 0.0 { 0.0 } else { remaining };
        let seq = self.insert_seq.fetch_add(1, Ordering::Relaxed);
        self.cache.insert(
            key.to_owned(),
            RejectionEntry {
                seq,
                blocked_until,
                recorded_at: now,
                min_rejected_cost: cost,
                limit,
                remaining_at_reject: normalized_remaining,
                refill_rate,
                retry_after_at_record: retry_after,
                reset_after_at_record: reset_after,
            },
        );

        // Dekker double-check: if invalidate()/clear() ran concurrently during insert, rollback.
        if let Some(exp) = expected_epoch {
            if self.epoch.load(Ordering::SeqCst) != exp {
                self.cache.remove_if(key, |v| v.seq == seq);
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Removes `key` from the rejection cache immediately (e.g., after a refund).
    fn invalidate(&self, key: &str) -> PyResult<bool> {
        validate_key(key)?;
        self.epoch.fetch_add(1, Ordering::SeqCst);
        Ok(self.cache.remove(key).is_some())
    }

    /// Number of keys currently stored in the rejection cache.
    fn len(&self) -> usize {
        self.cache.len()
    }

    /// Removes all keys from the rejection cache without holding the GIL.
    fn clear(&self, py: Python<'_>) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        py.allow_threads(|| self.cache.clear());
    }
}

#[pymodule]
fn _tokencask(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustMemoryEngine>()?;
    m.add_class::<RustRejectionCache>()?;
    Ok(())
}
