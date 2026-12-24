use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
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

    /// Number of keys currently stored in the in-memory cache.
    fn len(&self) -> usize {
        self.cache.len()
    }

    /// Removes all keys from the in-memory cache without holding the GIL.
    fn clear(&self, py: Python<'_>) {
        py.allow_threads(|| self.cache.clear());
    }
}

#[pymodule]
fn _tokencask(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustMemoryEngine>()?;
    Ok(())
}
