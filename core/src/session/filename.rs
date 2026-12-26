//! File names that must not collide in a folder.

/// Returns the first of `base`, `<base>-2`, `<base>-3`, … for which
/// `is_taken` reports `false`.
pub fn unique_file_base(base: &str, mut is_taken: impl FnMut(&str) -> bool) -> String {
    if !is_taken(base) {
        return base.to_string();
    }
    let mut n = 2u32;
    loop {
        let candidate = format!("{base}-{n}");
        if !is_taken(&candidate) {
            return candidate;
        }
        n += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unique_file_base_returns_the_base_when_untaken() {
        // Act
        let s = unique_file_base("fork-tuning", |_| false);

        // Assert
        assert_eq!(s, "fork-tuning");
    }

    #[test]
    fn unique_file_base_appends_suffix_until_untaken() {
        // Arrange
        let taken = ["a", "a-2", "a-3"];

        // Act
        let s = unique_file_base("a", |c| taken.contains(&c));

        // Assert
        assert_eq!(s, "a-4");
    }
}
