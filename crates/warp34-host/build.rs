use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let dist_dir = manifest_dir.join("../../dashboard/dist");
    println!("cargo:rerun-if-changed={}", dist_dir.display());
    let embed_dir = if dist_dir.is_dir() {
        dist_dir
    } else {
        let fallback = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("dashboard_dist");
        std::fs::create_dir_all(&fallback)
            .expect("create empty fallback dashboard_dist dir in OUT_DIR");
        println!(
            "cargo:warning=dashboard/dist not found; embedding empty dashboard (run `mise run dashboard-build` for the UI)"
        );
        fallback
    };
    println!(
        "cargo:rustc-env=WARP34_DASHBOARD_DIST={}",
        embed_dir.display()
    );
}
