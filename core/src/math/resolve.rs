//! The `[Name]` references of an expression.

/// Extract the `[Name]` channel references in `expr`, in order of appearance.
///
/// Total: an unbalanced or nested bracket yields no match for that fragment
/// (evaluating the expression reports it), and an empty `[]` is skipped.
pub fn channel_refs(expr: &str) -> Vec<String> {
    let mut refs = Vec::new();
    let mut rest = expr;
    while let Some(open) = rest.find('[') {
        rest = &rest[open + 1..];
        match rest.find(']') {
            Some(close) => {
                let name = &rest[..close];
                // `[^\[\]]+`: non-empty, no nested '['.
                if !name.is_empty() && !name.contains('[') {
                    refs.push(name.to_string());
                }
                rest = &rest[close + 1..];
            }
            None => break, // unterminated '[' — nothing more to extract
        }
    }
    refs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_single_reference() {
        // Act + Assert
        assert_eq!(channel_refs("differentiate([ForkTravel])"), vec!["ForkTravel"]);
    }

    #[test]
    fn extracts_multiple_references_in_order() {
        // Act + Assert
        assert_eq!(channel_refs("[A] + [B] * [A]"), vec!["A", "B", "A"]);
    }

    #[test]
    fn ignores_empty_and_unterminated_brackets() {
        // Act + Assert — `[]` skipped; trailing `[C` has no closer.
        assert_eq!(channel_refs("[] + 1 + [C"), Vec::<String>::new());
    }

    #[test]
    fn no_references_returns_empty() {
        // Act + Assert
        assert_eq!(channel_refs("sqrt(2) + 3"), Vec::<String>::new());
    }
}
