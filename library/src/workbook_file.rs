//! Where a workbook that is new here is saved (C4 §2): under its display name.

use std::path::{Path, PathBuf};

use idl_rs::session::filename::unique_file_base;

/// `workbooks/<name>.idl1wb` for a workbook displayed as `name`, with a
/// `-2`/`-3`… suffix when another workbook has that file.
pub fn free_workbook_path(data_root: &Path, name: &str) -> PathBuf {
    let dir = data_root.join("workbooks");
    let path = |stem: &str| dir.join(format!("{stem}.idl1wb"));
    path(&unique_file_base(&file_stem(name), |stem| path(stem).exists()))
}

/// `name` as a file name: every character but letters, digits, space, `-`, `_`
/// and `.` becomes `_`, and dots and spaces are trimmed off the ends, where
/// Windows refuses them. `"workbook"` when nothing is left or when it is a
/// device name Windows reserves.
fn file_stem(name: &str) -> String {
    const RESERVED: [&str; 22] = [
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5",
        "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    let cleaned: String = name.chars().map(|c| if c.is_alphanumeric() || " -_.".contains(c) { c } else { '_' }).collect();
    let stem = cleaned.trim_matches(|c: char| c == '.' || c.is_whitespace());
    if stem.is_empty() || RESERVED.iter().any(|r| stem.eq_ignore_ascii_case(r)) {
        "workbook".to_string()
    } else {
        stem.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_stem_a_name_windows_reserves_or_that_cleans_to_nothing_is_workbook() {
        // Arrange
        let names = ["CON", "con", "Lpt3", " .. ", "CONTAINER", "Fork tuning", "a/b: c."];

        // Act
        let stems = names.map(file_stem);

        // Assert
        assert_eq!(stems, ["workbook", "workbook", "workbook", "workbook", "CONTAINER", "Fork tuning", "a_b_ c"]);
    }
}
