// build.rs — Compile HIP kernel for onda-research.
//
// On success: sets cfg(hip_available), links libharmsynth.a + amdhip64.
// On failure: falls through silently; hip_synth.rs uses Rayon CPU fallback.

fn main() {
    let out_dir = std::env::var("OUT_DIR").unwrap();
    let rocm = std::env::var("ROCM_PATH").unwrap_or("/opt/rocm".to_string());
    let hipcc = format!("{rocm}/bin/hipcc");
    let src = "src/hip/harmonic_synth.hip";

    println!("cargo:rerun-if-changed={src}");
    println!("cargo:rerun-if-changed=build.rs");

    let obj = format!("{out_dir}/harmonic_synth.o");
    let lib = format!("{out_dir}/libharmsynth.a");

    // Compile kernel to object file.
    // gfx1031 = RX 6750 XT (RDNA2, Wave32, 40 CUs).
    let compile_ok = std::process::Command::new(&hipcc)
        .args([
            "--offload-arch=gfx1031",
            "-O3",
            "-ffast-math",
            "-fPIC",
            "-std=c++17",
            "-c",
            src,
            "-o",
            &obj,
        ])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if !compile_ok {
        println!("cargo:warning=HIP kernel compilation failed → CPU synthesis fallback");
        return;
    }

    // Bundle into a static archive so cargo can link it.
    let ar_ok = std::process::Command::new("ar")
        .args(["rcs", &lib, &obj])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if !ar_ok {
        println!("cargo:warning=ar failed → CPU synthesis fallback");
        return;
    }

    println!("cargo:rustc-link-search=native={out_dir}");
    println!("cargo:rustc-link-lib=static=harmsynth");
    println!("cargo:rustc-link-search=native={rocm}/lib");
    println!("cargo:rustc-link-lib=amdhip64");
    // HIP device code uses libstdc++ internally.
    println!("cargo:rustc-link-lib=stdc++");
    // Enable the GPU code path.
    println!("cargo:rustc-cfg=hip_available");
    println!("cargo:warning=HIP kernel compiled for gfx1031 ✓");
}
