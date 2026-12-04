/// Shard the columns of a row-major matrix. For narrow down rows, coalesce
/// reads to avoid one pread per hidden row; for large gate/up stripes read
/// only this rank's contiguous span, directly into its final destination.
fn fill_shard(
    width: usize,
    rank: usize,
    tp: usize,
    dst: &mut [u16],
    mut read: impl FnMut(usize, &mut [u16]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    const COALESCE_WINDOW_ELEMS: usize = 512 * 1024;
    let local = width / tp;
    if tp == 1 {
        return read(0, dst);
    }
    if width >= COALESCE_WINDOW_ELEMS {
        for (i, row) in dst.chunks_exact_mut(local).enumerate() {
            read(i * width + rank * local, row)?;
        }
    } else {
        let rows = (COALESCE_WINDOW_ELEMS / width).min(dst.len() / local);
        let mut buf = Vec::new();
        buf.try_reserve_exact(rows * width)
            .map_err(std::io::Error::other)?;
        buf.resize(rows * width, 0);
        for (i, block) in dst.chunks_mut(rows * local).enumerate() {
            let tmp = &mut buf[..block.len() * tp];
            read(i * rows * width, tmp)?;
            for (out, src) in block.chunks_exact_mut(local).zip(tmp.chunks_exact(width)) {
                out.copy_from_slice(&src[rank * local..(rank + 1) * local]);
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub(super) fn load(
    archive: &super::SafetensorsArchive,
    info: &crate::loader::TensorInfo,
    rows: usize,
    width: usize,
    rank: usize,
    tp: usize,
) -> super::Result<crate::cuda::MappedHostBuffer> {
    use super::{loader_err, loader_err_msg};
    use crate::cuda::MappedHostBuffer;
    let bytes = rows
        .checked_mul(width)
        .and_then(|n| n.checked_mul(2))
        .filter(|&n| n > 0 && isize::try_from(n).is_ok())
        .ok_or_else(|| loader_err("invalid mapped expert size"))?;
    if rank >= tp
        || !width.is_multiple_of(tp)
        || info.len_bytes != bytes as u64
        || !matches!(info.dtype.as_str(), "F16" | "BF16")
    {
        return Err(loader_err_msg(format!(
            "invalid mapped expert tensor {} (dtype {}, {} bytes; expected {bytes} bytes, rank {rank}/{tp})",
            info.name, info.dtype, info.len_bytes
        )));
    }
    let local_bytes = bytes / tp;
    let buf = MappedHostBuffer::alloc(local_bytes).map_err(|e| {
        crate::cuda::CudaError::with_detail(
            e.code,
            "mapped FP16 expert allocation",
            format!(
                "allocating {local_bytes} pinned host bytes for {} rank {rank}/{tp}: {e}",
                info.name
            ),
        )
    })?;
    // SAFETY: alloc returns aligned, initialized memory of local_bytes bytes.
    // No device pointer is published until this exclusive fill succeeds.
    let dst =
        unsafe { std::slice::from_raw_parts_mut(buf.host_ptr.cast::<u16>(), local_bytes / 2) };
    fill_shard(width, rank, tp, dst, |off, dst| {
        archive.read_f16_bits_info_subslice_into(info, off, dst)
    })
    .map_err(|e| loader_err_msg(format!("reading mapped expert {}: {e}", info.name)))?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_tp_layout_matches_gate_up_and_down() {
        for rank in 0..2 {
            // Two experts, I=4, H=3. Flatten gate and up separately, but
            // shard down inside every hidden row, never across hidden rows.
            // Also exercise a direct large gate stripe and a partial last down window.
            for (rows, width) in [(4, 12), (6, 4), (4, 524_288), (1025, 512)] {
                let src: Vec<u16> = (0..rows * width).map(|i| (i ^ (i >> 16)) as u16).collect();
                let want: Vec<_> = src
                    .chunks_exact(width)
                    .flat_map(|r| r[rank * width / 2..(rank + 1) * width / 2].iter().copied())
                    .collect();
                let mut got = vec![0; want.len()];
                fill_shard(width, rank, 2, &mut got, |off, dst| {
                    dst.copy_from_slice(&src[off..off + dst.len()]);
                    Ok(())
                })
                .unwrap();
                assert_eq!(got, want);
            }
        }
    }
    #[cfg(feature = "cuda")]
    #[test]
    fn mapped_bf16_experts_execute_both_dense_kernels() {
        use crate::cuda::{CudaDevice, CudaStream, MappedHostBuffer, f32_to_f16};
        use crate::loader::SafetensorsArchive;
        use std::io::Write;
        use warp34_kernels::ffi;

        let _device = CudaDevice::set_current(0).unwrap();
        let stream = CudaStream::new(0).unwrap();
        let ex = stream.exec(0, 0);
        let mut file = tempfile::NamedTempFile::new().unwrap();
        let header = br#"{"gu":{"dtype":"BF16","shape":[1,4,1],"data_offsets":[0,8]},"dn":{"dtype":"BF16","shape":[1,1,2],"data_offsets":[8,12]}}"#;
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header).unwrap();
        for x in [32f32, 32., 2., 3., 1., 4.] {
            file.write_all(&((x.to_bits() >> 16) as u16).to_le_bytes())
                .unwrap();
        }
        let archive = SafetensorsArchive::open(file.path()).unwrap();
        for (rank, expected) in [64., 384.].into_iter().enumerate() {
            let gu = load(&archive, archive.tensor_info("gu").unwrap(), 2, 2, rank, 2).unwrap();
            let dn = load(&archive, archive.tensor_info("dn").unwrap(), 1, 2, rank, 2).unwrap();
            let [x, id, prob, interm, out] =
                std::array::from_fn(|_| MappedHostBuffer::alloc(4).unwrap());
            // SAFETY: all single-element scalar inputs and outputs have distinct,
            // aligned four-byte allocations. The selected expert is zero (id is
            // zero-initialized); weights have one local intermediate, H=1. Sync
            // before inspecting the result or releasing any mapped allocation.
            unsafe {
                x.host_ptr.cast::<u16>().write(f32_to_f16(1.));
                prob.host_ptr.cast::<f32>().write(1.);
                assert_eq!(
                    ffi::warp34_moe_f16_gate_up_silu(
                        &ex,
                        x.dev_ptr,
                        gu.dev_ptr,
                        id.dev_ptr.cast(),
                        interm.dev_ptr,
                        1,
                        1,
                        1,
                        1,
                        1
                    ),
                    0
                );
                assert_eq!(
                    ffi::warp34_moe_f16_down_accum(
                        &ex,
                        interm.dev_ptr,
                        dn.dev_ptr,
                        id.dev_ptr.cast(),
                        prob.dev_ptr.cast(),
                        std::ptr::null(),
                        std::ptr::null(),
                        out.dev_ptr,
                        1,
                        1,
                        1,
                        1,
                        1
                    ),
                    0
                );
                stream.synchronize().unwrap();
                assert_eq!(out.host_ptr.cast::<u16>().read(), f32_to_f16(expected));
            }
        }
    }
}
