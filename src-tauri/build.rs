// Required by tauri::generate_context!() in main.rs. Not compiled on the build host (no MSVC linker).
fn main() {
    tauri_build::build()
}
