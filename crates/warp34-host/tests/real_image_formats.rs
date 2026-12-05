//! Real-image format coverage for the gate suite: a photographic corpus (derived from the
//! COCO oracle fixture) exercising decode paths synthetic solid-color fixtures never hit —
//! EXIF orientation, alpha, grayscale, 16-bit PNG, and progressive JPEG. Goldens are
//! `ImageOps.exif_transpose(Image.open(path)).convert("RGB").tobytes()` under Pillow 13.0.0
//! (matching vLLM's `multimodal/image.py` exif_transpose), hashed with sha256.

use sha2::{Digest, Sha256};
use warp34_host::vision::{ImagePayload, decode_image_bytes_to_rgb, image_payload_dimensions};

struct Golden {
    name: &'static str,
    bytes: &'static [u8],
    /// Display (height, width) after EXIF transpose.
    dims: (usize, usize),
    rgb_sha256: &'static str,
}

const CORPUS: &[Golden] = &[
    Golden {
        name: "exif6.jpg",
        bytes: include_bytes!("../../../tools/oracle/fixtures/vision_formats/exif6.jpg"),
        // Stored 320x240 with EXIF orientation 6; display swaps the axes.
        dims: (320, 240),
        rgb_sha256: "7e20f72dae1346f442c88f423b74d80d0761be5b6ec4f9910aac8882208c902f",
    },
    Golden {
        name: "alpha.png",
        bytes: include_bytes!("../../../tools/oracle/fixtures/vision_formats/alpha.png"),
        dims: (240, 320),
        rgb_sha256: "6c74a60f085d6bb030ba65828a669302cfeab451d365e84481444a78193b4435",
    },
    Golden {
        name: "gray.png",
        bytes: include_bytes!("../../../tools/oracle/fixtures/vision_formats/gray.png"),
        dims: (240, 320),
        rgb_sha256: "a5c993cb30496b5bcb12f0cdbdce276f0f7d41773e0e5601e2b0ac3b5e3c2ff4",
    },
    Golden {
        name: "png16.png",
        bytes: include_bytes!("../../../tools/oracle/fixtures/vision_formats/png16.png"),
        dims: (240, 320),
        rgb_sha256: "61b3dd34a18b9f0325ceebf132c55052d7614568e716e757096f3b4f63ef3a4a",
    },
    Golden {
        name: "rgb16.png",
        bytes: include_bytes!("../../../tools/oracle/fixtures/vision_formats/rgb16.png"),
        dims: (240, 320),
        // High-byte reduction of v*257 recovers the source 8-bit pixels (same RGB as alpha.png).
        rgb_sha256: "6c74a60f085d6bb030ba65828a669302cfeab451d365e84481444a78193b4435",
    },
    Golden {
        name: "progressive.jpg",
        bytes: include_bytes!("../../../tools/oracle/fixtures/vision_formats/progressive.jpg"),
        dims: (240, 320),
        rgb_sha256: "11b39a17dfbd4d2fb2a5c3d879afe9e43b3d6abf0d80d110e24da5379b5308d1",
    },
];

#[test]
fn real_image_corpus_matches_pillow_exif_transpose_goldens() {
    for g in CORPUS {
        let (rgb, h, w) = decode_image_bytes_to_rgb(g.bytes, None, true)
            .unwrap_or_else(|e| panic!("{}: {e}", g.name));
        assert_eq!((h, w), g.dims, "{}: display dims", g.name);
        assert_eq!(rgb.len(), h * w * 3, "{}", g.name);
        assert_eq!(
            format!("{:x}", Sha256::digest(&rgb)),
            g.rgb_sha256,
            "{}: decoded RGB vs Pillow golden",
            g.name
        );
    }
}

#[test]
fn header_sniff_agrees_with_decode_on_real_corpus() {
    // Reservation and vision-token math run off the sniffed geometry before any decode;
    // it must match what the decoder produces, including EXIF axis swaps.
    for g in CORPUS {
        let payload = ImagePayload::Encoded {
            bytes: g.bytes.to_vec(),
            mime_hint: None,
        };
        let sniffed =
            image_payload_dimensions(&payload).unwrap_or_else(|e| panic!("{}: {e}", g.name));
        assert_eq!(sniffed, g.dims, "{}: sniff vs display dims", g.name);
    }
}

#[test]
fn exif_orientation_swaps_stored_axes() {
    let g = &CORPUS[0]; // exif6.jpg
    // The raw SOF geometry is 240 rows x 320 cols; EXIF orientation 6 must swap it.
    let stored = image::ImageReader::new(std::io::Cursor::new(g.bytes))
        .with_guessed_format()
        .unwrap()
        .into_dimensions()
        .unwrap();
    assert_eq!(stored, (320, 240), "stored (w, h)");
    let (_, h, w) = decode_image_bytes_to_rgb(g.bytes, None, true).unwrap();
    assert_eq!((h, w), (320, 240), "display (h, w) after transpose");
}
