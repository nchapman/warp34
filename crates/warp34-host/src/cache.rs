//! Descriptor-driven `KvPool` (`docs/contracts/cache-layout.md`) and transactional
//! `StateBundlePool` / `StateTx` (`docs/contracts/state-transaction.md`).

#[cfg(feature = "cuda")]
use crate::cuda::{DeviceBuffer, Result};
mod checkpoint_pool;
mod host_kv_swap;
pub use checkpoint_pool::*;
pub use host_kv_swap::*;
use warp34_kernels::ffi::{
    WARP34_KV_FORMAT_BF16, WARP34_KV_FORMAT_FP8_E4M3, WARP34_KV_FORMAT_FP16, WARP34_KV_FORMAT_Q8_0,
    WARP34_KV_FORMAT_TQ4, WARP34_KV_TRANSFORM_IDENTITY, WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
};
#[cfg(feature = "cuda")]
use warp34_kernels::ffi::{WARP34_KV_NAMESPACE_TARGET_FULL_ATTN, Warp34KvLayerLayout};

/// Policy governing KV cache storage precision and transforms across layers.
///
/// # Examples
///
/// ```
/// use warp34_host::cache::KvFormatPolicy;
///
/// let policy = KvFormatPolicy::Tq4;
/// let bytes = policy.bytes_per_token(16, 8, 256);
/// assert!(bytes > 0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormatPolicy {
    Fp16,
    Bf16,
    /// Plain 8-bit (`Q8_0` `272 B`/row for both `K` and `V`, `34,816 B/token`, `1.88x` compression on 27B).
    Q8_0,
    /// Native `sm_89+` hardware `FP8 E4M3` (`block_fp8_e4m3_256` `264 B`/row for both `K` and `V`,
    /// `33,792 B/token`, `1.94x` compression on 27B; rejected on `< sm_89`).
    Fp8,
    /// Tail-anchored TurboQuant 4-bit (default): the last 4 (`N - 4..=N - 1`) full-attention
    /// layers use unrotated 8-bit (`FP8 E4M3` `264 B`/row on `sm_89+`, `Q8_0` `272 B`/row on
    /// `sm_86`); all preceding full-attention layers use WHT-256 rotated 4-bit `TQ4` (`132 B`/row)
    /// with per-128 post-WHT RMS normalization and least-squares scales (`21,120`–`21,376 B/token`,
    /// `3.07`–`3.10x` compression on 27B — fits full `262k` context on 24 GB cards while matching
    /// `FP16` oracle accuracy).
    Tq4,
    /// Uniform all-layer TurboQuant 4-bit (`132 B`/row on every full-attention layer,
    /// `16,896 B/token`, `3.88x` compression on 27B).
    Tq4All,
}

impl KvFormatPolicy {
    pub fn resolve_layer(
        self,
        full_attn_layer_ordinal: usize,
        num_full_attn_layers: usize,
    ) -> (i32, i32, i32, i32) {
        self.resolve_layer_with_fp8(full_attn_layer_ordinal, num_full_attn_layers, false)
    }

    pub fn resolve_layer_with_fp8(
        self,
        full_attn_layer_ordinal: usize,
        num_full_attn_layers: usize,
        supports_fp8_kv: bool,
    ) -> (i32, i32, i32, i32) {
        match self {
            Self::Fp16 => (
                WARP34_KV_FORMAT_FP16,
                WARP34_KV_FORMAT_FP16,
                WARP34_KV_TRANSFORM_IDENTITY,
                WARP34_KV_TRANSFORM_IDENTITY,
            ),
            Self::Bf16 => (
                WARP34_KV_FORMAT_BF16,
                WARP34_KV_FORMAT_BF16,
                WARP34_KV_TRANSFORM_IDENTITY,
                WARP34_KV_TRANSFORM_IDENTITY,
            ),
            Self::Q8_0 => (
                WARP34_KV_FORMAT_Q8_0,
                WARP34_KV_FORMAT_Q8_0,
                WARP34_KV_TRANSFORM_IDENTITY,
                WARP34_KV_TRANSFORM_IDENTITY,
            ),
            Self::Fp8 => (
                WARP34_KV_FORMAT_FP8_E4M3,
                WARP34_KV_FORMAT_FP8_E4M3,
                WARP34_KV_TRANSFORM_IDENTITY,
                WARP34_KV_TRANSFORM_IDENTITY,
            ),
            Self::Tq4 => {
                let is_boundary = full_attn_layer_ordinal >= num_full_attn_layers.saturating_sub(4);
                if is_boundary {
                    let boundary_fmt = if supports_fp8_kv {
                        WARP34_KV_FORMAT_FP8_E4M3
                    } else {
                        WARP34_KV_FORMAT_Q8_0
                    };
                    (
                        boundary_fmt,
                        boundary_fmt,
                        WARP34_KV_TRANSFORM_IDENTITY,
                        WARP34_KV_TRANSFORM_IDENTITY,
                    )
                } else {
                    (
                        WARP34_KV_FORMAT_TQ4,
                        WARP34_KV_FORMAT_TQ4,
                        WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
                        WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
                    )
                }
            }
            Self::Tq4All => (
                WARP34_KV_FORMAT_TQ4,
                WARP34_KV_FORMAT_TQ4,
                WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
                WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
            ),
        }
    }

    pub fn bytes_per_token(
        self,
        num_full_attn_layers: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> usize {
        self.bytes_per_token_with_fp8(num_full_attn_layers, kv_heads, head_dim, false)
    }

    pub fn bytes_per_token_with_fp8(
        self,
        num_full_attn_layers: usize,
        kv_heads: usize,
        head_dim: usize,
        supports_fp8_kv: bool,
    ) -> usize {
        (0..num_full_attn_layers)
            .map(|ord| {
                let (k_fmt, v_fmt, _, _) =
                    self.resolve_layer_with_fp8(ord, num_full_attn_layers, supports_fp8_kv);
                kv_heads
                    * (kv_format_row_bytes(k_fmt, head_dim) + kv_format_row_bytes(v_fmt, head_dim))
            })
            .sum()
    }
}

/// Returns the row bytes for a single attention head in the specified format.
///
/// # Examples
///
/// ```
/// use warp34_host::cache::kv_format_row_bytes;
/// use warp34_kernels::ffi::WARP34_KV_FORMAT_FP16;
///
/// assert_eq!(kv_format_row_bytes(WARP34_KV_FORMAT_FP16, 256), 512);
/// ```
#[inline]
pub fn kv_format_row_bytes(format: i32, head_dim: usize) -> usize {
    match format {
        WARP34_KV_FORMAT_FP16 | WARP34_KV_FORMAT_BF16 => head_dim * 2,
        WARP34_KV_FORMAT_TQ4 => 66 * (head_dim / 128),
        WARP34_KV_FORMAT_Q8_0 => 68 * (head_dim / 64),
        WARP34_KV_FORMAT_FP8_E4M3 => head_dim + 4 * (head_dim / 128),
        _ => head_dim * 2,
    }
}

#[cfg(feature = "cuda")]
pub struct KvLayerBuffer {
    pub k_buf: DeviceBuffer,
    pub v_buf: DeviceBuffer,
    pub layout: Warp34KvLayerLayout,
    /// Optional QSA indexer raw key cache `[num_pages * block_size, indexer_head_dim]` in `FP16`.
    pub qsa_raw_k_buf: Option<DeviceBuffer>,
    /// Physical bytes per page in `qsa_raw_k_buf` (`0` when unallocated), invariant across `truncate_pages`.
    pub qsa_raw_k_page_stride: usize,
    /// Optional QSA indexer 4:1 compressed key cache `[num_pages * (block_size / compress_ratio), indexer_head_dim]` in `FP16`.
    pub qsa_comp_k_buf: Option<DeviceBuffer>,
    /// Physical bytes per page in `qsa_comp_k_buf` (`0` when unallocated), invariant across `truncate_pages`.
    pub qsa_comp_k_page_stride: usize,
}

/// Ascending physical-order free-page bitmap (`O(1)` amortized scan via `next_word`).
///
/// Always allocates the lowest free `page_id` so batch eviction from `MambaRadixCache`
/// coalesces freed leaf pages into monotonically increasing GDDR6X runs rather than
/// LIFO-reversed scattered leaf order.
#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Debug)]
pub(crate) struct PageBitmap {
    num_pages: usize,
    words: Vec<u64>,
    free_count: usize,
    next_word: usize,
}

#[cfg(any(feature = "cuda", test))]
impl PageBitmap {
    pub(crate) fn new(num_pages: usize) -> Self {
        let mut bm = Self {
            num_pages,
            words: vec![0u64; num_pages.div_ceil(64)],
            free_count: 0,
            next_word: 0,
        };
        bm.reset();
        bm
    }

    pub(crate) fn free_count(&self) -> usize {
        self.free_count
    }

    pub(crate) fn reset(&mut self) {
        let full_words = self.num_pages / 64;
        let rem = self.num_pages % 64;
        for w in &mut self.words[..full_words] {
            *w = u64::MAX;
        }
        if rem > 0 {
            self.words[full_words] = (1u64 << rem) - 1;
        }
        self.free_count = self.num_pages;
        self.next_word = 0;
    }

    pub(crate) fn alloc(&mut self) -> Option<i32> {
        if self.free_count == 0 {
            return None;
        }
        let n = self.words.len();
        for pass in 0..2 {
            let range = if pass == 0 {
                self.next_word..n
            } else {
                0..self.next_word
            };
            for w in range {
                let word = self.words[w];
                if word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    self.words[w] = word & !(1u64 << bit);
                    self.free_count -= 1;
                    self.next_word = w;
                    return Some((w * 64 + bit) as i32);
                }
            }
        }
        None
    }

    /// Counts free pages with index strictly `< limit`.
    pub(crate) fn free_count_below(&self, limit: usize) -> usize {
        let cap = limit.min(self.num_pages);
        if cap == 0 || self.free_count == 0 {
            return 0;
        }
        let full_words = cap / 64;
        let rem = cap % 64;
        let mut count = 0usize;
        for &word in &self.words[..full_words] {
            count += word.count_ones() as usize;
        }
        if rem > 0 {
            let mask = (1u64 << rem) - 1;
            count += (self.words[full_words] & mask).count_ones() as usize;
        }
        count
    }

    /// Allocates the lowest-indexed free page strictly `< limit`, keeping
    /// callers inside already-materialized slab prefixes and deterministic
    /// across TP ranks.
    pub(crate) fn alloc_below(&mut self, limit: usize) -> Option<i32> {
        let cap = limit.min(self.num_pages);
        if cap == 0 || self.free_count == 0 {
            return None;
        }
        let full_words = cap / 64;
        let rem = cap % 64;
        for w in 0..full_words {
            let word = self.words[w];
            if word != 0 {
                let bit = word.trailing_zeros() as usize;
                self.words[w] = word & !(1u64 << bit);
                self.free_count -= 1;
                return Some((w * 64 + bit) as i32);
            }
        }
        if rem > 0 {
            let mask = (1u64 << rem) - 1;
            let masked = self.words[full_words] & mask;
            if masked != 0 {
                let bit = masked.trailing_zeros() as usize;
                self.words[full_words] &= !(1u64 << bit);
                self.free_count -= 1;
                return Some((full_words * 64 + bit) as i32);
            }
        }
        None
    }

    pub(crate) fn free(&mut self, page_id: i32) {
        if page_id < 0 {
            return;
        }
        let idx = page_id as usize;
        if idx >= self.num_pages {
            return;
        }
        let w = idx / 64;
        let mask = 1u64 << (idx % 64);
        if (self.words[w] & mask) == 0 {
            self.words[w] |= mask;
            self.free_count += 1;
            if w < self.next_word {
                self.next_word = w;
            }
        }
    }
}

#[cfg(feature = "cuda")]
const KV_DMA_STAGING_BYTES: usize = 8 * 1024 * 1024;

#[cfg(feature = "cuda")]
pub struct KvPool {
    pub device_id: i32,
    pub num_pages: usize,
    pub block_size: usize,
    pub layers: Vec<KvLayerBuffer>,
    pub host_swap: Option<HostKvSwapPool>,
    dma_staging: std::sync::Mutex<Option<Option<crate::cuda::MappedHostBuffer>>>,
    free_pages: PageBitmap,
}

#[cfg(feature = "cuda")]
impl KvPool {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device_id: i32,
        namespace_id: i32,
        layer_ids: &[usize],
        local_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        num_pages: usize,
        policy: KvFormatPolicy,
    ) -> Result<Self> {
        let dev_props = crate::cuda::CudaDevice { device_id }.props()?;
        let supports_fp8_kv = dev_props.supports_fp8_kv();
        if matches!(policy, KvFormatPolicy::Fp8) && !supports_fp8_kv {
            return Err(crate::cuda::CudaError::with_detail(
                -23,
                "unsupported KV format on GPU architecture",
                format!(
                    "--kv-format fp8 requires sm_89+ hardware FP8 (40-series or newer); GPU {device_id} ({}) is {}",
                    dev_props.name,
                    dev_props.sm_tag()
                ),
            ));
        }
        let num_full = layer_ids.len();
        let mut layers = Vec::with_capacity(num_full);
        for (ord, &layer_id) in layer_ids.iter().enumerate() {
            let (k_format, v_format, k_transform, v_transform) =
                policy.resolve_layer_with_fp8(ord, num_full, supports_fp8_kv);
            let k_tok_bytes = kv_format_row_bytes(k_format, head_dim);
            let v_tok_bytes = kv_format_row_bytes(v_format, head_dim);
            let k_head_stride = block_size * k_tok_bytes;
            let v_head_stride = block_size * v_tok_bytes;
            let k_page_stride = local_kv_heads * k_head_stride;
            let v_page_stride = local_kv_heads * v_head_stride;

            let k_buf = DeviceBuffer::alloc(device_id, num_pages * k_page_stride)?;
            let v_buf = DeviceBuffer::alloc(device_id, num_pages * v_page_stride)?;
            let layout = Warp34KvLayerLayout {
                k_base: k_buf.addr(),
                v_base: v_buf.addr(),
                k_page_stride_bytes: k_page_stride as u64,
                k_head_stride_bytes: k_head_stride as u64,
                k_token_stride_bytes: k_tok_bytes as u64,
                v_page_stride_bytes: v_page_stride as u64,
                v_head_stride_bytes: v_head_stride as u64,
                v_token_stride_bytes: v_tok_bytes as u64,
                namespace_id,
                layer_id: layer_id as i32,
                local_kv_heads: local_kv_heads as i32,
                head_dim: head_dim as i32,
                block_size: block_size as i32,
                k_format,
                v_format,
                k_transform,
                v_transform,
                reserved: 0,
            };
            layers.push(KvLayerBuffer {
                k_buf,
                v_buf,
                layout,
                qsa_raw_k_buf: None,
                qsa_raw_k_page_stride: 0,
                qsa_comp_k_buf: None,
                qsa_comp_k_page_stride: 0,
            });
        }
        let free_pages = PageBitmap::new(num_pages);
        Ok(Self {
            device_id,
            num_pages,
            block_size,
            layers,
            host_swap: None,
            dma_staging: std::sync::Mutex::new(None),
            free_pages,
        })
    }

    /// Immutable physical per-page byte strides `(k, v, qsa_raw_k, qsa_comp_k)` for a layer.
    /// Safe even after `truncate_pages()` reduces logical `self.num_pages` without resizing buffers.
    #[inline]
    pub fn layer_page_strides(layer: &KvLayerBuffer) -> (usize, usize, usize, usize) {
        (
            layer.layout.k_page_stride_bytes as usize,
            layer.layout.v_page_stride_bytes as usize,
            layer.qsa_raw_k_page_stride,
            layer.qsa_comp_k_page_stride,
        )
    }

    /// Total bytes across all full-attention layers for a single 16-token KV page on this rank.
    pub fn page_bundle_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                let (k, v, raw, comp) = Self::layer_page_strides(l);
                k + v + raw + comp
            })
            .sum()
    }

    /// Order-sensitive 64-bit FNV-1a fingerprint of this pool's per-layer KV format, transform,
    /// head/block geometry, and physical page strides (including QSA indexer caches).
    /// Used by DP L2 hydration to reject equal-byte-length but layout-incompatible blobs
    /// (for example `fp16` vs `bf16` or mismatched QSA modes).
    pub fn layout_fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(self.layers.len() as u64);
        for l in &self.layers {
            mix(l.layout.layer_id as u64);
            mix(l.layout.namespace_id as u64);
            mix(l.layout.local_kv_heads as u64);
            mix(l.layout.head_dim as u64);
            mix(l.layout.block_size as u64);
            mix(l.layout.k_format as u64);
            mix(l.layout.v_format as u64);
            mix(l.layout.k_transform as u64);
            mix(l.layout.v_transform as u64);
            mix(l.layout.k_page_stride_bytes);
            mix(l.layout.v_page_stride_bytes);
            mix(l.qsa_raw_k_page_stride as u64);
            mix(l.qsa_comp_k_page_stride as u64);
        }
        h
    }

    /// Enables lazy-allocated L2 Host-RAM virtual memory swap capacity (`max_host_pages` pages).
    pub fn enable_host_swap(&mut self, max_host_pages: usize) {
        self.host_swap = (max_host_pages > 0 && !self.layers.is_empty()).then(|| {
            HostKvSwapPool::new(self.device_id, &self.layers, self.num_pages, max_host_pages)
        });
    }

    /// Allocates QSA indexer raw (`[num_pages * block_size, indexer_head_dim]`) and compressed
    /// (`[num_pages * (block_size / compress_ratio), indexer_head_dim]`) `FP16` key caches per layer.
    pub fn init_qsa_indexer_caches(
        &mut self,
        indexer_head_dim: usize,
        compress_ratio: usize,
    ) -> Result<()> {
        let ratio = compress_ratio.max(1);
        let raw_page_stride = self.block_size * (indexer_head_dim + 8) * 2;
        let comp_page_stride = (self.block_size / ratio) * indexer_head_dim * 2;
        let raw_bytes = self.num_pages * raw_page_stride;
        let comp_bytes = self.num_pages * comp_page_stride;
        for layer in &mut self.layers {
            layer.qsa_raw_k_buf = Some(DeviceBuffer::alloc(self.device_id, raw_bytes)?);
            layer.qsa_raw_k_page_stride = raw_page_stride;
            layer.qsa_comp_k_buf = Some(DeviceBuffer::alloc(self.device_id, comp_bytes)?);
            layer.qsa_comp_k_page_stride = comp_page_stride;
        }
        if let Some(max_host_pages) = self.host_swap.as_ref().map(|h| h.max_pages) {
            self.enable_host_swap(max_host_pages);
        }
        Ok(())
    }

    /// Allocates only the 4:1 compressed QSA indexer key cache per page
    /// (`[num_pages * (block_size / compress_ratio), indexer_head_dim]` `FP16`); raw indexer keys
    /// are staged in `StateBundlePool::qsa_raw_k_state` (one 3-token ring per state slot,
    /// matching vLLM's `CircularBufferManager`), saving ~680 MiB at 262K on Qwen4-35B.
    pub fn init_qsa_comp_cache(
        &mut self,
        indexer_head_dim: usize,
        compress_ratio: usize,
    ) -> Result<()> {
        let ratio = compress_ratio.max(1);
        let comp_page_stride = (self.block_size / ratio) * indexer_head_dim * 2;
        let comp_bytes = self.num_pages * comp_page_stride;
        for layer in &mut self.layers {
            layer.qsa_raw_k_buf = None;
            layer.qsa_raw_k_page_stride = 0;
            layer.qsa_comp_k_buf = Some(DeviceBuffer::alloc(self.device_id, comp_bytes)?);
            layer.qsa_comp_k_page_stride = comp_page_stride;
        }
        if let Some(max_host_pages) = self.host_swap.as_ref().map(|h| h.max_pages) {
            self.enable_host_swap(max_host_pages);
        }
        Ok(())
    }

    pub fn new_target_full_attn(
        device_id: i32,
        layer_ids: &[usize],
        local_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        num_pages: usize,
        policy: KvFormatPolicy,
    ) -> Result<Self> {
        Self::new(
            device_id,
            WARP34_KV_NAMESPACE_TARGET_FULL_ATTN,
            layer_ids,
            local_kv_heads,
            head_dim,
            block_size,
            num_pages,
            policy,
        )
    }

    pub fn free_count(&self) -> usize {
        self.free_pages.free_count()
    }

    pub fn host_free_count(&self) -> usize {
        self.host_swap.as_ref().map_or(0, |h| h.free_count())
    }

    pub fn alloc_page(&mut self) -> Option<i32> {
        self.free_pages.alloc()
    }

    pub fn free_page(&mut self, page_id: i32) {
        if is_host_kv_page(page_id) {
            if let Some(host_swap) = &mut self.host_swap {
                host_swap.free_host_page(page_id);
            }
        } else {
            self.free_pages.free(page_id);
        }
    }

    pub fn reset_all_pages(&mut self) {
        self.free_pages.reset();
        if let Some(host_swap) = &mut self.host_swap {
            host_swap.reset_all_pages();
        }
    }

    /// Swaps `vram_pages` (`0..num_pages`) out to L2 Host RAM on `stream`, releases the
    /// source L1 VRAM pages back to `self.free_pages`, and returns the allocated tagged
    /// `host_page_id`s (`>= HOST_KV_PAGE_BASE`).
    pub fn swap_out_pages_to_host(
        &mut self,
        vram_pages: &[i32],
        stream: &crate::cuda::CudaStream,
    ) -> Result<Vec<i32>> {
        let Some(host_swap) = &mut self.host_swap else {
            return Err(crate::cuda::CudaError::with_detail(
                -2,
                "HostKvSwapPool not enabled on KvPool",
                "enable_host_swap was not called",
            ));
        };
        let host_pages =
            host_swap.swap_out_pages(&self.layers, self.num_pages, vram_pages, stream)?;
        for &vram_pid in vram_pages {
            self.free_pages.free(vram_pid);
        }
        Ok(host_pages)
    }

    /// Swaps `host_pages` (`>= HOST_KV_PAGE_BASE`) from L2 Host RAM into `vram_pages`
    /// (`0..num_pages`) on `stream`, optionally releasing `host_pages` back to the L2 pool.
    pub fn swap_in_pages_from_host(
        &mut self,
        host_pages: &[i32],
        vram_pages: &[i32],
        free_host_after_copy: bool,
        stream: &crate::cuda::CudaStream,
    ) -> Result<()> {
        let Some(host_swap) = &mut self.host_swap else {
            return Err(crate::cuda::CudaError::with_detail(
                -2,
                "HostKvSwapPool not enabled on KvPool",
                "enable_host_swap was not called",
            ));
        };
        host_swap.swap_in_pages(
            &self.layers,
            self.num_pages,
            host_pages,
            vram_pages,
            free_host_after_copy,
            stream,
        )
    }

    /// Copies `vram_pages` (`0..num_pages`) from GPU VRAM into a single contiguous host byte
    /// buffer (layer-major: K, V, optional QSA raw K, optional QSA comp K) on `stream`.
    /// Used by the cross-replica DP L2 prefix pool to publish warm KV pages without mutating
    /// this rank's L1 VRAM ownership.
    pub fn export_pages_to_host_bytes(
        &self,
        vram_pages: &[i32],
        stream: &crate::cuda::CudaStream,
    ) -> Result<Vec<u8>> {
        if vram_pages.is_empty() || self.layers.is_empty() {
            return Ok(Vec::new());
        }
        for &pid in vram_pages {
            if pid < 0 || (pid as usize) >= self.num_pages {
                return Err(crate::cuda::CudaError::with_detail(
                    -2,
                    "invalid VRAM page ID in export_pages_to_host_bytes",
                    format!("pid={pid} not in 0..{}", self.num_pages),
                ));
            }
        }
        let n = vram_pages.len();
        let total_bytes = self.page_bundle_bytes() * n;
        let mut out = vec![0u8; total_bytes];
        crate::cuda::CudaDevice {
            device_id: self.device_id,
        }
        .make_current()?;

        // Coalesce contiguous VRAM page runs to minimize per-page D2H memcpy launches.
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < n {
            let start_pid = vram_pages[i] as usize;
            let mut len = 1usize;
            while i + len < n && vram_pages[i + len] as usize == start_pid + len {
                len += 1;
            }
            runs.push((i, start_pid, len));
            i += len;
        }

        let mut stage_guard = self.dma_staging.lock().unwrap();
        let stage_opt = stage_guard
            .get_or_insert_with(|| crate::cuda::MappedHostBuffer::alloc(KV_DMA_STAGING_BYTES).ok())
            .as_ref();
        let mut stage_used = 0usize;
        let mut pending: Vec<(usize, usize, usize)> = Vec::new();
        let flush_d2h = |stage: &crate::cuda::MappedHostBuffer,
                         pending: &mut Vec<(usize, usize, usize)>,
                         stage_used: &mut usize,
                         out: &mut [u8]|
         -> Result<()> {
            if pending.is_empty() {
                return Ok(());
            }
            stream.synchronize()?;
            for &(stage_off, dst_off, len) in pending.iter() {
                // SAFETY: `stage_off + len <= stage.len_bytes` and `dst_off + len <= out.len()`,
                // and `stream.synchronize()` completed all queued D2H DMA writes into `stage`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (stage.host_ptr as *const u8).add(stage_off),
                        out.as_mut_ptr().add(dst_off),
                        len,
                    );
                }
            }
            pending.clear();
            *stage_used = 0;
            Ok(())
        };

        let mut cursor = 0usize;
        for layer in &self.layers {
            let (k_stride, v_stride, raw_stride, comp_stride) = Self::layer_page_strides(layer);

            let mut copy_buf = |dev_addr: u64, stride: usize, label: &'static str| -> Result<()> {
                if stride == 0 {
                    return Ok(());
                }
                for &(page_idx, vram_start, run_len) in &runs {
                    let bytes = run_len * stride;
                    let dst_off = cursor + page_idx * stride;
                    let src = dev_addr + (vram_start * stride) as u64;
                    if let Some(stage) = stage_opt
                        && stage.len_bytes > 0
                    {
                        let mut off = 0usize;
                        while off < bytes {
                            let take = (bytes - off).min(stage.len_bytes);
                            if stage_used + take > stage.len_bytes {
                                flush_d2h(stage, &mut pending, &mut stage_used, &mut out)?;
                            }
                            crate::cuda::check_rc(
                                // SAFETY: `stage_used + take <= stage.len_bytes` in pinned host
                                // memory; `src + off` is bounds-checked within `0..self.num_pages`.
                                unsafe {
                                    warp34_kernels::ffi::warp34_memcpy_d2h_async(
                                        (stage.host_ptr as *mut u8).add(stage_used).cast(),
                                        (src + off as u64) as *const core::ffi::c_void,
                                        take,
                                        stream.handle,
                                    )
                                },
                                label,
                            )?;
                            pending.push((stage_used, dst_off + off, take));
                            stage_used += take;
                            off += take;
                        }
                    } else {
                        crate::cuda::check_rc(
                            // SAFETY: `out` is sized to `total_bytes` covering every layer and
                            // page; `src` is bounds-checked within `0..self.num_pages`.
                            unsafe {
                                warp34_kernels::ffi::warp34_memcpy_d2h_async(
                                    out.as_mut_ptr().add(dst_off).cast(),
                                    src as *const core::ffi::c_void,
                                    bytes,
                                    stream.handle,
                                )
                            },
                            label,
                        )?;
                    }
                }
                cursor += n * stride;
                Ok(())
            };

            copy_buf(layer.k_buf.addr(), k_stride, "KvPool export K D2H")?;
            copy_buf(layer.v_buf.addr(), v_stride, "KvPool export V D2H")?;
            if let Some(raw) = &layer.qsa_raw_k_buf {
                copy_buf(raw.addr(), raw_stride, "KvPool export QSA raw K D2H")?;
            }
            if let Some(comp) = &layer.qsa_comp_k_buf {
                copy_buf(comp.addr(), comp_stride, "KvPool export QSA comp K D2H")?;
            }
        }
        if let Some(stage) = stage_opt
            && stage.len_bytes > 0
        {
            flush_d2h(stage, &mut pending, &mut stage_used, &mut out)?;
        } else {
            stream.synchronize()?;
        }
        Ok(out)
    }

    /// Copies a host byte buffer produced by [`Self::export_pages_to_host_bytes`] into
    /// freshly allocated `dst_vram_pages` (`0..num_pages`) on `stream`.
    pub fn import_pages_from_host_bytes(
        &self,
        dst_vram_pages: &[i32],
        bytes: &[u8],
        stream: &crate::cuda::CudaStream,
    ) -> Result<()> {
        if dst_vram_pages.is_empty() || self.layers.is_empty() {
            return Ok(());
        }
        for &pid in dst_vram_pages {
            if pid < 0 || (pid as usize) >= self.num_pages {
                return Err(crate::cuda::CudaError::with_detail(
                    -2,
                    "invalid VRAM page ID in import_pages_from_host_bytes",
                    format!("pid={pid} not in 0..{}", self.num_pages),
                ));
            }
        }
        let n = dst_vram_pages.len();
        let expected_bytes = self.page_bundle_bytes() * n;
        if bytes.len() != expected_bytes {
            return Err(crate::cuda::CudaError::with_detail(
                -2,
                "KvPool import byte length mismatch",
                format!("got {} bytes, expected {expected_bytes}", bytes.len()),
            ));
        }

        crate::cuda::CudaDevice {
            device_id: self.device_id,
        }
        .make_current()?;

        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < n {
            let start_pid = dst_vram_pages[i] as usize;
            let mut len = 1usize;
            while i + len < n && dst_vram_pages[i + len] as usize == start_pid + len {
                len += 1;
            }
            runs.push((i, start_pid, len));
            i += len;
        }

        let mut stage_guard = self.dma_staging.lock().unwrap();
        let stage_opt = stage_guard
            .get_or_insert_with(|| crate::cuda::MappedHostBuffer::alloc(KV_DMA_STAGING_BYTES).ok())
            .as_ref();
        let mut stage_used = 0usize;

        let mut cursor = 0usize;
        for layer in &self.layers {
            let (k_stride, v_stride, raw_stride, comp_stride) = Self::layer_page_strides(layer);

            let mut copy_buf = |dev_addr: u64, stride: usize, label: &'static str| -> Result<()> {
                if stride == 0 {
                    return Ok(());
                }
                for &(page_idx, vram_start, run_len) in &runs {
                    let copy_bytes = run_len * stride;
                    let src_off = cursor + page_idx * stride;
                    let dst = dev_addr + (vram_start * stride) as u64;
                    if let Some(stage) = stage_opt
                        && stage.len_bytes > 0
                    {
                        let mut off = 0usize;
                        while off < copy_bytes {
                            let take = (copy_bytes - off).min(stage.len_bytes);
                            if stage_used + take > stage.len_bytes {
                                stream.synchronize()?;
                                stage_used = 0;
                            }
                            // SAFETY: `stage_used + take <= stage.len_bytes` and `src_off + off + take <= bytes.len()`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    bytes.as_ptr().add(src_off + off),
                                    (stage.host_ptr as *mut u8).add(stage_used),
                                    take,
                                );
                            }
                            crate::cuda::check_rc(
                                // SAFETY: `stage` stays untouched until `stream.synchronize()` before
                                // resetting `stage_used` or returning; `dst` is within `0..self.num_pages`.
                                unsafe {
                                    warp34_kernels::ffi::warp34_memcpy_h2d_async(
                                        (dst + off as u64) as *mut core::ffi::c_void,
                                        (stage.host_ptr as *const u8).add(stage_used).cast(),
                                        take,
                                        stream.handle,
                                    )
                                },
                                label,
                            )?;
                            stage_used += take;
                            off += take;
                        }
                    } else {
                        crate::cuda::check_rc(
                            // SAFETY: `bytes.len() == expected_bytes`; `dst` is bounds-checked
                            // within `0..self.num_pages`, and we sync before returning.
                            unsafe {
                                warp34_kernels::ffi::warp34_memcpy_h2d_async(
                                    dst as *mut core::ffi::c_void,
                                    bytes.as_ptr().add(src_off).cast(),
                                    copy_bytes,
                                    stream.handle,
                                )
                            },
                            label,
                        )?;
                    }
                }
                cursor += n * stride;
                Ok(())
            };

            copy_buf(layer.k_buf.addr(), k_stride, "KvPool import K H2D")?;
            copy_buf(layer.v_buf.addr(), v_stride, "KvPool import V H2D")?;
            if let Some(raw) = &layer.qsa_raw_k_buf {
                copy_buf(raw.addr(), raw_stride, "KvPool import QSA raw K H2D")?;
            }
            if let Some(comp) = &layer.qsa_comp_k_buf {
                copy_buf(comp.addr(), comp_stride, "KvPool import QSA comp K H2D")?;
            }
        }
        if stage_opt.is_none_or(|s| s.len_bytes == 0) || stage_used > 0 {
            stream.synchronize()?;
        }
        Ok(())
    }

    /// Clamps logical page capacity downward so `TP=2` ranks operate in lockstep even when
    /// per-GPU free VRAM or rank-0 vision reservation produces slightly different initial budgets.
    pub fn truncate_pages(&mut self, max_pages: usize) {
        if max_pages < self.num_pages {
            self.num_pages = max_pages;
            self.free_pages = PageBitmap::new(max_pages);
            if let Some(max_host_pages) = self.host_swap.as_ref().map(|h| h.max_pages) {
                self.enable_host_swap(max_host_pages);
            }
        }
    }
}

/// Lifecycle states defined in `docs/contracts/state-transaction.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateTxPhase {
    Idle,
    Prefilling,
    Decoding,
    SpecDrafting,
    SpecVerifying,
    RolledBack,
}

/// Transactional GDN state handle with `extra_buffer` ping-pong slot indices.
#[derive(Clone, Debug)]
pub struct StateTx {
    pub phase: StateTxPhase,
    pub committed_slot: i32,
    pub spec_slots: Vec<i32>,
    pub has_initial_state: bool,
    pub kv_seq_len_before: usize,
}

impl StateTx {
    pub fn new(initial_slot: i32) -> Self {
        Self {
            phase: StateTxPhase::Idle,
            committed_slot: initial_slot,
            spec_slots: Vec::new(),
            has_initial_state: false,
            kv_seq_len_before: 0,
        }
    }

    pub fn begin_prefill(&mut self) {
        self.phase = StateTxPhase::Prefilling;
    }

    pub fn commit_prefill(&mut self, new_seq_len: usize) {
        self.has_initial_state = true;
        self.kv_seq_len_before = new_seq_len;
        self.phase = StateTxPhase::Decoding;
    }

    pub fn begin_spec_verify(&mut self, extra_slots: Vec<i32>) {
        assert!(!extra_slots.is_empty());
        self.spec_slots = extra_slots;
        self.phase = StateTxPhase::SpecVerifying;
    }

    /// Returns the `[1 + k]` slot indices (`[committed_slot, spec_slots[0], ...]`)
    /// consumed by `Warp34GdnBatch::spec_state_indices`.
    pub fn verify_slot_schedule(&self) -> Vec<i32> {
        let mut out = Vec::with_capacity(1 + self.spec_slots.len());
        out.push(self.committed_slot);
        out.extend_from_slice(&self.spec_slots);
        out
    }

    /// Commits or rolls back a speculative verification round of `1 + k` tokens where
    /// `accepted_len` in `1..=1 + k` tokens were accepted (`1` = bonus token only, all drafts rejected).
    /// Returns the freed slots to return to the CUDA `StateBundlePool`.
    pub fn resolve_spec_verify(&mut self, accepted_len: usize) -> Vec<i32> {
        assert!(accepted_len >= 1 && accepted_len <= 1 + self.spec_slots.len());
        let schedule = self.verify_slot_schedule();
        let winner_slot = schedule[accepted_len - 1];
        let mut freed = Vec::with_capacity(self.spec_slots.len());
        for &s in &schedule {
            if s != winner_slot {
                freed.push(s);
            }
        }
        self.committed_slot = winner_slot;
        self.spec_slots.clear();
        self.kv_seq_len_before += accepted_len;
        self.phase = if accepted_len == schedule.len() {
            StateTxPhase::Decoding
        } else {
            StateTxPhase::RolledBack
        };
        freed
    }
}

#[cfg(feature = "cuda")]
pub struct GdnLayerStateBuffers {
    pub layer_id: usize,
    /// `[total_slots, conv_dim, kernel_size - 1]` in `FP16`.
    pub conv_state: DeviceBuffer,
    /// `[total_slots, local_v_heads, head_v_dim, head_k_dim]` in `FP32`.
    pub ssm_state: DeviceBuffer,
}

#[cfg(feature = "cuda")]
pub struct StateBundlePool {
    pub device_id: i32,
    pub total_slots: usize,
    pub conv_dim: usize,
    pub conv_tap_count: usize,
    pub local_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub layers: Vec<GdnLayerStateBuffers>,
    /// Optional PLE dilated conv1d state `[total_slots, ple_conv_dim, 9]` in `FP16`.
    pub ple_conv_state: Option<DeviceBuffer>,
    pub ple_conv_dim: usize,
    /// Per-slot 2-token n-gram history `[w_prev2, w_prev1]` (`total_slots` entries).
    pub ple_ngram_context: Vec<[i32; 2]>,
    pub ple_eos_token_id: i32,
    /// Optional per-full-attention-layer QSA raw-key staging rings
    /// `[total_slots, compress_ratio - 1, indexer_head_dim + 8]` in `FP16`.
    pub qsa_raw_k_state: Vec<DeviceBuffer>,
    free_slots: Vec<i32>,
}

#[cfg(feature = "cuda")]
impl StateBundlePool {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device_id: i32,
        layer_ids: &[usize],
        total_slots: usize,
        conv_dim: usize,
        conv_kernel_size: usize,
        local_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
    ) -> Result<Self> {
        let conv_tap_count = conv_kernel_size - 1;
        let conv_bytes_per_slot = conv_dim * conv_tap_count * 2; // FP16
        let ssm_bytes_per_slot = local_v_heads * head_v_dim * head_k_dim * 4; // FP32
        let mut layers = Vec::with_capacity(layer_ids.len());
        for &layer_id in layer_ids {
            let conv_state = DeviceBuffer::alloc(device_id, total_slots * conv_bytes_per_slot)?;
            let ssm_state = DeviceBuffer::alloc(device_id, total_slots * ssm_bytes_per_slot)?;
            layers.push(GdnLayerStateBuffers {
                layer_id,
                conv_state,
                ssm_state,
            });
        }
        let free_slots = (0..total_slots as i32).rev().collect();
        Ok(Self {
            device_id,
            total_slots,
            conv_dim,
            conv_tap_count,
            local_v_heads,
            head_k_dim,
            head_v_dim,
            layers,
            ple_conv_state: None,
            ple_conv_dim: 0,
            ple_ngram_context: Vec::new(),
            ple_eos_token_id: 0,
            qsa_raw_k_state: Vec::new(),
            free_slots,
        })
    }

    /// Allocates PLE dilated conv1d state (`[total_slots, ple_conv_dim, 9]` `FP16`) and
    /// initializes per-slot 2-token n-gram context to `[eos_token_id, eos_token_id]`.
    pub fn init_ple_state(&mut self, ple_conv_dim: usize, eos_token_id: i32) -> Result<()> {
        let span = 9usize; // dilation(3) * (kernel_size(4) - 1)
        let bytes = self.total_slots * ple_conv_dim * span * 2;
        self.ple_conv_state = Some(DeviceBuffer::alloc(self.device_id, bytes)?);
        self.ple_conv_dim = ple_conv_dim;
        self.ple_eos_token_id = eos_token_id;
        self.ple_ngram_context = vec![[eos_token_id, eos_token_id]; self.total_slots];
        Ok(())
    }

    /// Allocates per-full-attention-layer QSA raw-key staging rings
    /// (`[total_slots, compress_ratio - 1, indexer_head_dim + 8]` `FP16`) for target QSA layers.
    pub fn init_qsa_raw_k_state(
        &mut self,
        num_full_attn_layers: usize,
        indexer_head_dim: usize,
        compress_ratio: usize,
    ) -> Result<()> {
        let hist_rows = compress_ratio.saturating_sub(1).max(1);
        let bytes = self.total_slots * hist_rows * (indexer_head_dim + 8) * 2;
        let mut bufs = Vec::with_capacity(num_full_attn_layers);
        for _ in 0..num_full_attn_layers {
            bufs.push(DeviceBuffer::alloc(self.device_id, bytes)?);
        }
        self.qsa_raw_k_state = bufs;
        Ok(())
    }

    /// Bytes per slot in `ple_conv_state` (`0` when PLE conv1d state is unallocated).
    #[inline]
    pub fn ple_conv_slot_bytes(&self) -> usize {
        if self.ple_conv_state.is_some() {
            self.ple_conv_dim * 9 * 2
        } else {
            0
        }
    }

    /// Exports a single slot's PLE dilated conv1d state (`[ple_conv_dim, 9]` `FP16`) to host bytes.
    pub fn export_ple_conv_slot_to_host_bytes(
        &self,
        slot: i32,
        stream: &crate::cuda::CudaStream,
    ) -> Result<Vec<u8>> {
        let Some(buf) = &self.ple_conv_state else {
            return Ok(Vec::new());
        };
        let slot_bytes = self.ple_conv_slot_bytes();
        if slot_bytes == 0 {
            return Ok(Vec::new());
        }
        let idx = usize::try_from(slot).map_err(|_| {
            crate::cuda::CudaError::with_detail(-2, "invalid PLE conv slot", format!("slot={slot}"))
        })?;
        let off = idx.checked_mul(slot_bytes).ok_or_else(|| {
            crate::cuda::CudaError::with_detail(
                -2,
                "PLE conv slot offset overflow",
                format!("slot={slot}"),
            )
        })?;
        if off + slot_bytes > buf.len_bytes {
            return Err(crate::cuda::CudaError::with_detail(
                -2,
                "PLE conv slot out of bounds",
                format!("slot={slot}, total_slots={}", self.total_slots),
            ));
        }
        crate::cuda::CudaDevice {
            device_id: self.device_id,
        }
        .make_current()?;
        let mut out = vec![0u8; slot_bytes];
        crate::cuda::check_rc(
            // SAFETY: `off + slot_bytes <= buf.len_bytes` and `out.len() == slot_bytes`.
            unsafe {
                warp34_kernels::ffi::warp34_memcpy_d2h_async(
                    out.as_mut_ptr().cast(),
                    (buf.addr() + off as u64) as *const core::ffi::c_void,
                    slot_bytes,
                    stream.handle,
                )
            },
            "StateBundlePool export PLE conv state D2H",
        )?;
        stream.synchronize()?;
        Ok(out)
    }

    /// Imports host bytes into a single slot's PLE dilated conv1d state (`[ple_conv_dim, 9]` `FP16`).
    pub fn import_ple_conv_host_bytes_to_slot(
        &self,
        slot: i32,
        bytes: &[u8],
        stream: &crate::cuda::CudaStream,
    ) -> Result<()> {
        let Some(buf) = &self.ple_conv_state else {
            return if bytes.is_empty() {
                Ok(())
            } else {
                Err(crate::cuda::CudaError::with_detail(
                    -2,
                    "unexpected PLE conv bytes for unallocated state",
                    format!("got {} bytes", bytes.len()),
                ))
            };
        };
        let slot_bytes = self.ple_conv_slot_bytes();
        if bytes.len() != slot_bytes {
            return Err(crate::cuda::CudaError::with_detail(
                -2,
                "PLE conv byte length mismatch",
                format!("got {} bytes, expected {slot_bytes}", bytes.len()),
            ));
        }
        if slot_bytes == 0 {
            return Ok(());
        }
        let idx = usize::try_from(slot).map_err(|_| {
            crate::cuda::CudaError::with_detail(-2, "invalid PLE conv slot", format!("slot={slot}"))
        })?;
        let off = idx.checked_mul(slot_bytes).ok_or_else(|| {
            crate::cuda::CudaError::with_detail(
                -2,
                "PLE conv slot offset overflow",
                format!("slot={slot}"),
            )
        })?;
        if off + slot_bytes > buf.len_bytes {
            return Err(crate::cuda::CudaError::with_detail(
                -2,
                "PLE conv slot out of bounds",
                format!("slot={slot}, total_slots={}", self.total_slots),
            ));
        }
        crate::cuda::CudaDevice {
            device_id: self.device_id,
        }
        .make_current()?;
        crate::cuda::check_rc(
            // SAFETY: `off + slot_bytes <= buf.len_bytes` and `bytes.len() == slot_bytes`.
            unsafe {
                warp34_kernels::ffi::warp34_memcpy_h2d_async(
                    (buf.addr() + off as u64) as *mut core::ffi::c_void,
                    bytes.as_ptr().cast(),
                    slot_bytes,
                    stream.handle,
                )
            },
            "StateBundlePool import PLE conv state H2D",
        )?;
        stream.synchronize()?;
        Ok(())
    }

    pub fn free_count(&self) -> usize {
        self.free_slots.len()
    }

    pub fn alloc_slot(&mut self) -> Option<i32> {
        if let Some(slot) = self.free_slots.pop() {
            return Some(slot);
        }
        if self.layers.is_empty()
            && self.ple_conv_state.is_none()
            && self.ple_ngram_context.is_empty()
            && self.qsa_raw_k_state.is_empty()
        {
            let slot = i32::try_from(self.total_slots).ok()?;
            if is_checkpoint_pool_slot(slot) {
                return None;
            }
            self.total_slots += 1;
            return Some(slot);
        }
        None
    }

    pub fn free_slot(&mut self, slot: i32) {
        if slot >= 0 && (slot as usize) < self.total_slots && !self.free_slots.contains(&slot) {
            self.free_slots.push(slot);
        }
    }

    pub fn free_slots(&mut self, slots: &[i32]) {
        for &s in slots {
            self.free_slot(s);
        }
    }

    pub fn reset_all_slots(&mut self) {
        self.free_slots = (0..self.total_slots as i32).rev().collect();
        if !self.ple_ngram_context.is_empty() {
            self.ple_ngram_context
                .fill([self.ple_eos_token_id, self.ple_eos_token_id]);
        }
    }

    /// Clamps logical state-slot capacity downward so `TP=2` ranks operate in lockstep.
    pub fn truncate_slots(&mut self, max_slots: usize) {
        if max_slots < self.total_slots {
            self.total_slots = max_slots;
            self.reset_all_slots();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use warp34_kernels::ffi::{
        WARP34_KV_FORMAT_BF16, WARP34_KV_FORMAT_FP8_E4M3, WARP34_KV_FORMAT_FP16,
        WARP34_KV_FORMAT_Q8_0, WARP34_KV_FORMAT_TQ4, WARP34_KV_TRANSFORM_IDENTITY,
        WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
    };

    #[test]
    fn test_kv_format_row_bytes_dimensions() {
        // Head dim 256 (standard target model)
        assert_eq!(kv_format_row_bytes(WARP34_KV_FORMAT_FP16, 256), 512);
        assert_eq!(kv_format_row_bytes(WARP34_KV_FORMAT_BF16, 256), 512);
        assert_eq!(kv_format_row_bytes(WARP34_KV_FORMAT_TQ4, 256), 132);
        assert_eq!(kv_format_row_bytes(WARP34_KV_FORMAT_Q8_0, 256), 272);
        assert_eq!(kv_format_row_bytes(WARP34_KV_FORMAT_FP8_E4M3, 256), 264);

        // Head dim 128 (proposer draft context)
        assert_eq!(kv_format_row_bytes(WARP34_KV_FORMAT_FP16, 128), 256);
        assert_eq!(kv_format_row_bytes(WARP34_KV_FORMAT_BF16, 128), 256);
        assert_eq!(kv_format_row_bytes(WARP34_KV_FORMAT_TQ4, 128), 66);
        assert_eq!(kv_format_row_bytes(WARP34_KV_FORMAT_Q8_0, 128), 136);
        assert_eq!(kv_format_row_bytes(WARP34_KV_FORMAT_FP8_E4M3, 128), 132);
    }

    #[test]
    fn test_kv_format_policy_resolve_layer_invariants() {
        let num_layers = 16;

        // Fp16 policy: all layers FP16 with Identity
        for layer in 0..num_layers {
            let (k_fmt, v_fmt, k_tf, v_tf) = KvFormatPolicy::Fp16.resolve_layer(layer, num_layers);
            assert_eq!(k_fmt, WARP34_KV_FORMAT_FP16);
            assert_eq!(v_fmt, WARP34_KV_FORMAT_FP16);
            assert_eq!(k_tf, WARP34_KV_TRANSFORM_IDENTITY);
            assert_eq!(v_tf, WARP34_KV_TRANSFORM_IDENTITY);
        }

        // Tq4All policy: all layers TQ4 with Rademacher-WHT256
        for layer in 0..num_layers {
            let (k_fmt, v_fmt, k_tf, v_tf) =
                KvFormatPolicy::Tq4All.resolve_layer(layer, num_layers);
            assert_eq!(k_fmt, WARP34_KV_FORMAT_TQ4);
            assert_eq!(v_fmt, WARP34_KV_FORMAT_TQ4);
            assert_eq!(k_tf, WARP34_KV_TRANSFORM_RADEMACHER_WHT256);
            assert_eq!(v_tf, WARP34_KV_TRANSFORM_RADEMACHER_WHT256);
        }

        // Tq4 tail-anchored policy: last 4 full-attention layers are unrotated Q8_0,
        // preceding layers are rotated TQ4.
        for layer in 0..num_layers {
            let (k_fmt, v_fmt, k_tf, v_tf) = KvFormatPolicy::Tq4.resolve_layer(layer, num_layers);
            let is_boundary = layer >= num_layers - 4;
            if is_boundary {
                assert_eq!(k_fmt, WARP34_KV_FORMAT_Q8_0);
                assert_eq!(v_fmt, WARP34_KV_FORMAT_Q8_0);
                assert_eq!(k_tf, WARP34_KV_TRANSFORM_IDENTITY);
                assert_eq!(v_tf, WARP34_KV_TRANSFORM_IDENTITY);
            } else {
                assert_eq!(k_fmt, WARP34_KV_FORMAT_TQ4);
                assert_eq!(v_fmt, WARP34_KV_FORMAT_TQ4);
                assert_eq!(k_tf, WARP34_KV_TRANSFORM_RADEMACHER_WHT256);
                assert_eq!(v_tf, WARP34_KV_TRANSFORM_RADEMACHER_WHT256);
            }
        }
    }

    #[test]
    fn test_kv_format_policy_fp8_and_sm89_tq4_resolution() {
        let num_layers = 16;
        for layer in 0..num_layers {
            let (k_fp8, v_fp8, kt_fp8, vt_fp8) =
                KvFormatPolicy::Fp8.resolve_layer(layer, num_layers);
            assert_eq!(k_fp8, WARP34_KV_FORMAT_FP8_E4M3);
            assert_eq!(v_fp8, WARP34_KV_FORMAT_FP8_E4M3);
            assert_eq!(kt_fp8, WARP34_KV_TRANSFORM_IDENTITY);
            assert_eq!(vt_fp8, WARP34_KV_TRANSFORM_IDENTITY);

            let (k_sm89, v_sm89, kt_sm89, vt_sm89) =
                KvFormatPolicy::Tq4.resolve_layer_with_fp8(layer, num_layers, true);
            if layer >= num_layers - 4 {
                assert_eq!(k_sm89, WARP34_KV_FORMAT_FP8_E4M3);
                assert_eq!(v_sm89, WARP34_KV_FORMAT_FP8_E4M3);
                assert_eq!(kt_sm89, WARP34_KV_TRANSFORM_IDENTITY);
                assert_eq!(vt_sm89, WARP34_KV_TRANSFORM_IDENTITY);
            } else {
                assert_eq!(k_sm89, WARP34_KV_FORMAT_TQ4);
                assert_eq!(v_sm89, WARP34_KV_FORMAT_TQ4);
                assert_eq!(kt_sm89, WARP34_KV_TRANSFORM_RADEMACHER_WHT256);
                assert_eq!(vt_sm89, WARP34_KV_TRANSFORM_RADEMACHER_WHT256);
            }
        }
    }

    #[test]
    fn test_kv_format_policy_bytes_per_token_calculation() {
        let num_full_attn_layers = 16;
        let kv_heads = 8;
        let head_dim = 256;

        let fp16_bytes =
            KvFormatPolicy::Fp16.bytes_per_token(num_full_attn_layers, kv_heads, head_dim);
        assert_eq!(fp16_bytes, 16 * 8 * (512 + 512)); // 131,072 bytes/tok

        let tq4_all_bytes =
            KvFormatPolicy::Tq4All.bytes_per_token(num_full_attn_layers, kv_heads, head_dim);
        assert_eq!(tq4_all_bytes, 16 * 8 * (132 + 132)); // 33,792 bytes/tok (~3.88x)

        let tq4_boundary_bytes =
            KvFormatPolicy::Tq4.bytes_per_token(num_full_attn_layers, kv_heads, head_dim);
        // 4 boundary layers * 8 * (272 + 272) + 12 interior layers * 8 * (132 + 132)
        let expected_tq4 = 4 * 8 * 544 + 12 * 8 * 264;
        assert_eq!(tq4_boundary_bytes, expected_tq4); // 42,752 bytes/tok (~3.07x)

        let fp8_bytes =
            KvFormatPolicy::Fp8.bytes_per_token(num_full_attn_layers, kv_heads, head_dim);
        assert_eq!(fp8_bytes, 16 * 8 * (264 + 264)); // 67,584 bytes/tok (~1.94x)

        let tq4_sm89_bytes = KvFormatPolicy::Tq4.bytes_per_token_with_fp8(
            num_full_attn_layers,
            kv_heads,
            head_dim,
            true,
        );
        assert_eq!(tq4_sm89_bytes, 4 * 8 * 528 + 12 * 8 * 264); // 42,240 bytes/tok (~3.10x)

        // Degenerate Tq4 (num_full <= 4): every layer resolves to the 8-bit boundary format.
        for num_full in [0usize, 1, 4] {
            let b_sm86 =
                KvFormatPolicy::Tq4.bytes_per_token_with_fp8(num_full, kv_heads, head_dim, false);
            let b_sm89 =
                KvFormatPolicy::Tq4.bytes_per_token_with_fp8(num_full, kv_heads, head_dim, true);
            assert_eq!(b_sm86, num_full * kv_heads * 544);
            assert_eq!(b_sm89, num_full * kv_heads * 528);
            for ord in 0..num_full {
                assert_eq!(
                    KvFormatPolicy::Tq4.resolve_layer_with_fp8(ord, num_full, false),
                    KvFormatPolicy::Q8_0.resolve_layer_with_fp8(ord, num_full, false)
                );
                assert_eq!(
                    KvFormatPolicy::Tq4.resolve_layer_with_fp8(ord, num_full, true),
                    KvFormatPolicy::Fp8.resolve_layer_with_fp8(ord, num_full, true)
                );
            }
        }
    }

    #[test]
    fn test_state_tx_lifecycle_and_rollback() {
        let mut tx = StateTx::new(42);
        assert_eq!(tx.phase, StateTxPhase::Idle);
        assert_eq!(tx.committed_slot, 42);
        assert!(!tx.has_initial_state);

        tx.begin_prefill();
        assert_eq!(tx.phase, StateTxPhase::Prefilling);

        tx.commit_prefill(64);
        assert_eq!(tx.phase, StateTxPhase::Decoding);
        assert!(tx.has_initial_state);
        assert_eq!(tx.kv_seq_len_before, 64);

        // Speculative verify round with 3 draft proposals (total 4 tokens: anchor + 3 drafts)
        tx.begin_spec_verify(vec![101, 102, 103]);
        assert_eq!(tx.phase, StateTxPhase::SpecVerifying);
        assert_eq!(tx.verify_slot_schedule(), vec![42, 101, 102, 103]);

        // Scenario A: Partial accept of 2 tokens (accepted_len = 2 -> winner is slot 101)
        let freed = tx.resolve_spec_verify(2);
        assert_eq!(tx.committed_slot, 101);
        assert_eq!(freed, vec![42, 102, 103]);
        assert_eq!(tx.kv_seq_len_before, 66);
        assert_eq!(tx.phase, StateTxPhase::RolledBack);

        // Scenario B: Full accept
        tx.begin_spec_verify(vec![201, 202]);
        let freed_full = tx.resolve_spec_verify(3); // accepted all 3 (winner is 202)
        assert_eq!(tx.committed_slot, 202);
        assert_eq!(freed_full, vec![101, 201]);
        assert_eq!(tx.kv_seq_len_before, 69);
        assert_eq!(tx.phase, StateTxPhase::Decoding);
    }

    #[test]
    fn test_page_bitmap_ascending_coalescing_and_idempotent_free() {
        let mut bm = PageBitmap::new(130);
        assert_eq!(bm.free_count(), 130);
        for expected in 0..130 {
            assert_eq!(bm.alloc(), Some(expected));
        }
        assert_eq!(bm.alloc(), None);
        assert_eq!(bm.free_count(), 0);

        // Scattered + reverse leaf frees must coalesce into strictly ascending allocations.
        for &p in &[129, 64, 65, 3, 2, 1, 0, 128, 63] {
            bm.free(p);
        }
        // Duplicate and out-of-range frees must be ignored safely.
        bm.free(64);
        bm.free(-1);
        bm.free(130);
        assert_eq!(bm.free_count(), 9);

        let reallocated: Vec<i32> = (0..9).map(|_| bm.alloc().unwrap()).collect();
        assert_eq!(reallocated, vec![0, 1, 2, 3, 63, 64, 65, 128, 129]);
        assert_eq!(bm.alloc(), None);

        bm.reset();
        assert_eq!(bm.free_count(), 130);
        assert_eq!(bm.alloc(), Some(0));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn stateless_state_bundle_pool_mints_unique_slots_when_initial_pool_empty() {
        let mut pool = StateBundlePool::new(0, &[], 0, 0, 4, 0, 0, 0).unwrap();
        assert_eq!(pool.total_slots, 0);
        assert_eq!(pool.alloc_slot(), Some(0));
        assert_eq!(pool.alloc_slot(), Some(1));
        assert_eq!(pool.total_slots, 2);
        pool.free_slot(0);
        assert_eq!(pool.alloc_slot(), Some(0));
        assert_eq!(pool.alloc_slot(), Some(2));
        assert_eq!(pool.total_slots, 3);
    }
}
