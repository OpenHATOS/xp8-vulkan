use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=XP8_SYSROOT");
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("aarch64") {
        return;
    }
    let home = env::var("HOME").unwrap_or_default();
    let sysroot = env::var("XP8_SYSROOT").unwrap_or(format!("{home}/devtmp/xp8800/sysroot"));
    println!("cargo:rustc-link-search=native={sysroot}/usr/lib");
}
