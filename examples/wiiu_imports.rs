//! Describes a title and lists its imports: wiiu_imports TITLE [KEYFILE]
use aruangcx::wiiu::{WiiU, title_info};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let title = std::path::PathBuf::from(args.next().ok_or("title")?);
    let keys = args.next().map(std::fs::read).transpose()?;
    let keys = keys.unwrap_or_default();
    let info = title_info(&title, &keys)?;
    eprintln!(
        "{:016x} {:?} region {} icon {} bytes",
        info.title_id,
        info.name,
        info.region,
        info.icon.len()
    );
    let app = WiiU::open_with_keys(&title, &keys)?;
    for (m, n) in app.import_names() {
        println!("{m} {n}");
    }
    Ok(())
}
