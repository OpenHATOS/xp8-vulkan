use std::env;

fn main() {
    let home = env::var("HOME").unwrap_or_default();
    let sysroot = env::var("XP8_SYSROOT").unwrap_or(format!("{home}/devtmp/xp8800/sysroot"));
    println!("cargo:rustc-link-search=native={sysroot}/usr/lib");
    println!("cargo:rerun-if-env-changed=XP8_SYSROOT");
}
