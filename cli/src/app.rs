//! The same commands inside the app, for the agent in its chat: a phone has no
//! terminal and no second program to start.
//!
//! [`run_in`] takes the words that would follow `idl-rs` and returns what would
//! have been printed. It differs from a terminal in two ways: every path stays
//! inside the library, and the rows in [`NOT_IN_APP`] do not exist.

use std::path::{Component, Path, PathBuf};

use clap::builder::{StringValueParser, TypedValueParser, ValueParser};
use clap::Command as ClapCommand;

use crate::table::{find, CommandRow};
use crate::verbs::{augment_with, error_envelope, pretty, run, success_envelope, Ctx};

/// What the app does not offer the agent, and why. `"*"` is every verb.
const NOT_IN_APP: &[(&str, &str, &str)] = &[
    ("library", "*", "works on the whole library, which the app's own jobs do"),
    ("catalog", "rebuild", "replaces the index the app has open"),
    ("docs", "*", "generates files for the repository"),
    ("session", "import", "the app imports files itself"),
    ("session", "synth", "makes a log file, for tests"),
    ("session", "set-bikes", "needs a file of rides and bikes; `set-meta` does one ride"),
    ("bike", "calibrate", "can delete a calibration"),
];

/// Where a command that writes may be pointed: everything else it changes, it
/// finds by id.
const WRITABLE: &str = "workbooks";

/// What a command printed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppOutput {
    /// Whether it did what was asked. Asking for help counts.
    pub ok: bool,
    pub text: String,
}

/// Whether the app offers `row`.
fn in_app(row: &CommandRow) -> bool {
    !NOT_IN_APP.iter().any(|(noun, verb, _)| row.noun == *noun && (*verb == "*" || row.verb == *verb))
}

/// `path` inside `root`. A relative path is taken from `root`; one that leaves
/// it is an error naming the path.
pub fn resolve_in(root: &Path, path: &str) -> Result<PathBuf, String> {
    let given = Path::new(path);
    let joined = root.join(given);
    let climbs = given.components().any(|c| matches!(c, Component::ParentDir));
    if climbs || !joined.starts_with(root) {
        return Err(format!("{path} is outside the library"));
    }
    Ok(joined)
}

/// Reads a path of `row` as one inside `root`, and under [`WRITABLE`] if `row` writes.
fn paths_in(root: &Path, row: &CommandRow) -> ValueParser {
    let (root, writer) = (root.to_path_buf(), row.writer);
    StringValueParser::new()
        .try_map(move |text| {
            let path = resolve_in(&root, &text)?;
            if writer && !path.starts_with(root.join(WRITABLE)) {
                return Err(format!("{text} is not in {WRITABLE}/"));
            }
            Ok(path)
        })
        .into()
}

/// Runs `idl-rs <args>` on the library at `root`. Never prints and never exits.
pub fn run_in(root: &Path, args: &[String]) -> AppOutput {
    let tree = augment_with(ClapCommand::new("idl-rs").subcommand_required(true), in_app, |row| paths_in(root, row));
    let matches = match tree.try_get_matches_from(std::iter::once("idl-rs").chain(args.iter().map(String::as_str))) {
        Ok(matches) => matches,
        Err(e) => return AppOutput { ok: !e.use_stderr(), text: e.to_string() },
    };
    let command = matches.subcommand().and_then(|(noun, m)| m.subcommand().and_then(|(verb, m)| Some((find(noun, verb)?, m))));
    let Some((row, m)) = command else {
        return AppOutput { ok: false, text: "a command is a noun and a verb, e.g. `session list`".to_string() };
    };
    let ctx = Ctx::in_library(m, root);
    match run(row, &ctx, m) {
        Ok(out) if ctx.json => AppOutput { ok: true, text: pretty(&success_envelope(row, &out.data)) },
        Ok(out) => AppOutput { ok: true, text: out.text },
        Err(error) if ctx.json => AppOutput { ok: false, text: pretty(&error_envelope(row, error)) },
        Err(error) => AppOutput { ok: false, text: format!("error: {} {}: {}", row.noun, row.verb, error.message) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::COMMANDS;

    fn library() -> PathBuf {
        let root = std::env::temp_dir().join(format!("idl-cli-app-{}", idl_library::bikelog::new_id(0)));
        std::fs::create_dir_all(root.join("workbooks")).unwrap();
        root
    }

    fn run_words(root: &Path, line: &str) -> AppOutput {
        run_in(root, &line.split(' ').map(str::to_string).collect::<Vec<_>>())
    }

    #[test]
    fn run_in_a_workbook_command_reads_a_path_from_the_library() {
        // Arrange
        let root = library();

        // Act
        let made = run_words(&root, "workbook new workbooks/a.idl1wb");
        let checked = run_words(&root, "workbook check workbooks/a.idl1wb --json");

        // Assert
        assert!(made.ok, "{}", made.text);
        assert!(root.join("workbooks/a.idl1wb").is_file());
        assert!(checked.ok && checked.text.contains("\"command\": \"workbook check\""), "{}", checked.text);
    }

    #[test]
    fn run_in_a_path_outside_the_library_is_refused() {
        // Arrange
        let root = library();

        // Act / Assert
        for path in ["../secret", "/etc/hostname", "workbooks/../../secret"] {
            let out = run_words(&root, &format!("workbook check {path}"));
            assert!(!out.ok && out.text.contains("outside the library"), "{path}: {}", out.text);
        }
    }

    #[test]
    fn run_in_a_writer_pointed_at_a_session_is_refused() {
        // Arrange
        let root = library();
        run_words(&root, "workbook new workbooks/a.idl1wb");

        // Act
        let out = run_words(&root, "workbook export workbooks/a.idl1wb --out sessions/s1/data.parquet");

        // Assert
        assert!(!out.ok && out.text.contains("not in workbooks/"), "{}", out.text);
    }

    #[test]
    fn run_in_every_command_kept_out_of_the_app_is_unknown_there() {
        // Arrange
        let root = library();

        // Act / Assert — every entry still names a row, and none of them runs.
        for (noun, verb, _) in NOT_IN_APP {
            let rows: Vec<_> = COMMANDS.iter().filter(|r| r.noun == *noun && (*verb == "*" || r.verb == *verb)).collect();
            assert!(!rows.is_empty(), "{noun} {verb} names no command");
            for row in rows {
                let out = run_words(&root, &format!("{} {} --help", row.noun, row.verb));
                assert!(!out.ok, "{} {} runs in the app", row.noun, row.verb);
            }
        }
    }

    #[test]
    fn run_in_a_failed_command_says_why_and_help_is_not_a_failure() {
        // Arrange
        let root = library();

        // Act
        let missing = run_words(&root, "workbook check workbooks/none.idl1wb");
        let help = run_words(&root, "workbook --help");

        // Assert
        assert!(!missing.ok && missing.text.starts_with("error: workbook check"), "{}", missing.text);
        assert!(help.ok && help.text.contains("eval"), "{}", help.text);
    }

    #[test]
    fn run_in_another_data_directory_is_not_reachable() {
        // Arrange
        let root = library();

        // Act
        let out = run_words(&root, "bike list --data-dir /tmp");

        // Assert
        assert!(!out.ok, "{}", out.text);
    }
}
