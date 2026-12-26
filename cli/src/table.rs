//! The command table itself (ruling R230), the CLI's own contract: the row shape, the closed noun
//! and verb vocabularies, and [`COMMANDS`].
//!
//! # Why the vocabularies are two lists, not one
//!
//! R230 closes the verb vocabulary and says "a new verb needs a ruling".
//! [`VERBS`] is that closed list verbatim. [`VERBS_RULED`] holds the verbs a
//! *later* ruling added, each with the ruling that added it — R229 rules in
//! `set-start`, `set-meta`, `cells`, `data`, `detect` and `laps` by writing
//! them out, R222 shipped `docs workbook`, R230 item 2 itself writes
//! `docs cli`, and R197's `library` verbs keep their names. A verb in
//! neither list fails [`tests`]' enumeration, which is the check R230 asks
//! for; adding one means editing [`VERBS_RULED`] and naming the ruling,
//! which is deliberate rather than accidental.
//!
//! # Legacy verbs
//!
//! The verbs that predate R230 (`idl-rs info`, `idl-rs fft`, …) are not in
//! the table: they are noun-less and R230's grammar has no place for them.
//! The CLI declares them by hand. A row that *is* in the table but
//! superseded carries [`Status::Deprecated`] and is skipped by the
//! vocabulary test.
//!
//! # Uniform behaviour
//!
//! R230 item 3's uniform flags are not repeated on every row. A row declares
//! what it *is* — [`CommandRow::data_dir`] for a command that works against
//! a data directory, [`CommandRow::writer`] for one that writes — and
//! [`CommandRow::all_flags`] materialises `--json`, `--data-dir` and
//! `--dry-run` from those. Uniformity is then a property of the table, not a
//! thing each row has to remember.

use std::fmt;

pub use idl_rs::commands::workbook_ops::WORKBOOK_TEMPLATES;
pub use idl_rs::commands::JSON_SCHEMA_VERSION;

/// What a positional argument or a flag's value is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueKind {
    /// A filesystem path.
    Path,
    /// A free string (an id, a name, a comment).
    Text,
    /// A signed integer. Milliseconds where the name says so.
    Integer,
    /// One of [`Flag::choices`] / [`Arg::choices`].
    Choice,
}

impl ValueKind {
    /// The wire name used in the JSON export and the Markdown table.
    pub fn as_str(self) -> &'static str {
        match self {
            ValueKind::Path => "path",
            ValueKind::Text => "text",
            ValueKind::Integer => "integer",
            ValueKind::Choice => "choice",
        }
    }
}

/// One positional argument, in command-line order.
#[derive(Debug, Clone, Copy)]
pub struct Arg {
    /// Lower-kebab, as the help prints it.
    pub name: &'static str,
    pub kind: ValueKind,
    /// `false` makes this and every later argument optional.
    pub required: bool,
    /// The argument may be given more than once, accumulating. Only ever
    /// true on the last argument — clap cannot place a positional after a
    /// variadic one, and [`tests`] asserts it.
    pub repeatable: bool,
    /// The closed value set when `kind` is [`ValueKind::Choice`]; empty otherwise.
    pub choices: &'static [&'static str],
    /// One line, sentence case, no trailing full stop.
    pub help: &'static str,
}

/// One long flag. Short forms are not in the table: R230's uniform surface
/// is long flags only, so a flag means the same thing on every command.
#[derive(Debug, Clone, Copy)]
pub struct Flag {
    /// Without the leading `--`.
    pub long: &'static str,
    /// `None` for a boolean switch.
    pub kind: Option<ValueKind>,
    /// The flag may be given more than once, accumulating.
    pub repeatable: bool,
    /// The closed value set when `kind` is `Some(ValueKind::Choice)`; empty otherwise.
    pub choices: &'static [&'static str],
    /// Printed in the help, and used by the CLI as clap's default.
    pub default: Option<&'static str>,
    /// One line, sentence case, no trailing full stop.
    pub help: &'static str,
}

impl Flag {
    /// A boolean switch.
    const fn switch(long: &'static str, help: &'static str) -> Flag {
        Flag { long, kind: None, repeatable: false, choices: &[], default: None, help }
    }

    /// A flag taking one value of `kind`.
    const fn value(long: &'static str, kind: ValueKind, help: &'static str) -> Flag {
        Flag { long, kind: Some(kind), repeatable: false, choices: &[], default: None, help }
    }
}

/// How often a command is reached for. The same three values as the app's
/// `commandTiers.ts` (`CommandTier`), so a row that appears in both tables
/// can be compared field for field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Core,
    Occasional,
    Rare,
}

impl Tier {
    /// The wire name, matching the TypeScript union's members exactly.
    pub fn as_str(self) -> &'static str {
        match self {
            Tier::Core => "core",
            Tier::Occasional => "occasional",
            Tier::Rare => "rare",
        }
    }
}

/// Whether a row is the current spelling or a superseded one kept for one
/// release (R230: breaking changes only at a major version).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Current,
    Deprecated,
}

impl Status {
    /// The wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Current => "current",
            Status::Deprecated => "deprecated",
        }
    }
}

/// One command: everything the CLI, the generated reference and (later) an
/// agent tool schema need to know about it.
#[derive(Debug, Clone, Copy)]
pub struct CommandRow {
    /// A member of [`NOUNS`].
    pub noun: &'static str,
    /// A member of [`VERBS`] or [`VERBS_RULED`].
    pub verb: &'static str,
    /// Positional arguments, in order.
    pub args: &'static [Arg],
    /// Command-specific flags. The uniform ones come from [`CommandRow::all_flags`].
    pub flags: &'static [Flag],
    /// The `idl_rs` path of the function that does the work, for the
    /// reference and for reviewers checking "no CLI-only logic".
    pub core_fn: &'static str,
    /// The name of the JSON shape `--json` emits, or `None` when the command
    /// writes an artifact rather than a payload. Where a C3 DTO exists the
    /// name is that DTO's.
    pub json_shape: Option<&'static str>,
    /// One line, sentence case, no trailing full stop.
    pub help: &'static str,
    pub tier: Tier,
    pub status: Status,
    /// The command works against a data directory, so it takes `--data-dir`
    /// and honours `IDL1_DATA_DIR` (R230 item 3).
    pub data_dir: bool,
    /// The command writes. Every writer takes `--dry-run` (R230 item 3).
    pub writer: bool,
}

impl CommandRow {
    /// The shared id, `noun.verbInCamelCase` — the spelling the app's
    /// `commandTiers.ts` uses, so the two tables can be compared on the ids
    /// they have in common (`workbook.new`, `library.rebuild`).
    pub fn id(&self) -> String {
        format!("{}.{}", self.noun, camel_case(self.verb))
    }

    /// How the command is typed, e.g. `session set-start <id> <utc-ms>`.
    pub fn usage(&self) -> String {
        let mut out = format!("{} {}", self.noun, self.verb);
        for arg in self.args {
            if arg.required {
                out.push_str(&format!(" <{}>", arg.name));
            } else {
                out.push_str(&format!(" [{}]", arg.name));
            }
        }
        out
    }

    /// This row's own flags followed by R230 item 3's uniform ones, in the
    /// order the help prints them. Never contains a duplicate `long`: a row
    /// that declares `--json` itself would shadow the uniform one, so the
    /// uniform flag is skipped and [`tests`] asserts no row does that.
    pub fn all_flags(&self) -> Vec<Flag> {
        let mut flags: Vec<Flag> = self.flags.to_vec();
        if self.data_dir {
            flags.push(DATA_DIR_FLAG);
        }
        if self.writer {
            flags.push(DRY_RUN_FLAG);
        }
        flags.push(JSON_FLAG);
        flags
    }
}

impl fmt::Display for CommandRow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.usage())
    }
}

/// `--json`, on every command (R230 item 3).
pub const JSON_FLAG: Flag = Flag::switch(
    "json",
    "Emit the result as JSON on stdout (schema_version 1); errors become typed JSON on stderr",
);

/// `--data-dir`, on every command that works against a data directory. Falls
/// back to `IDL1_DATA_DIR` (R230 item 3).
pub const DATA_DIR_FLAG: Flag = Flag::value(
    "data-dir",
    ValueKind::Path,
    "Data directory root (contract C4 §1's <data>); defaults to $IDL1_DATA_DIR",
);

/// `--dry-run`, on every writer (R230 item 3).
pub const DRY_RUN_FLAG: Flag =
    Flag::switch("dry-run", "Report what would change and write nothing");

/// The environment variable [`DATA_DIR_FLAG`] falls back to.
pub const DATA_DIR_ENV: &str = "IDL1_DATA_DIR";

/// R230's closed noun vocabulary.
pub const NOUNS: &[&str] =
    &["session", "workbook", "track", "bike", "sim", "catalog", "library", "device", "docs"];

/// R230's closed verb vocabulary, verbatim.
pub const VERBS: &[&str] = &[
    "list", "show", "new", "check", "eval", "set", "import", "export", "scan", "fold-in", "index",
    "rebuild", "verify", "delete",
];

/// Verbs a ruling later than R230's list added, each with that ruling. R230
/// says "a new verb needs a ruling"; this is where the rulings are recorded.
pub const VERBS_RULED: &[(&str, &str)] = &[
    ("set-start", "R229"),
    ("set-meta", "R229"),
    ("cells", "R229"),
    ("data", "R229"),
    ("detect", "R229"),
    ("laps", "R229"),
    ("stale", "R197"),
    ("workbook", "R222"),
    ("cli", "R230 item 2"),
    ("synth", "R187"),
    // Not `R192`: that ruling adopted the calibration *design*, and said
    // nothing about the CLI vocabulary. The verb was granted by the M6.3
    // task brief and numbered R238 after the fact, so that the app's copy of
    // this table (which accepts only numbered rulings) agrees with core.
    ("calibrate", "R238"),
    // The bike log's `bike note` (Isaac, 2026-10-16): the analysis agent
    // adds setup changes through the engine's merge, not by hand-editing
    // `bikes/<id>.json`. The same ruling added the noun `bike`.
    ("note", "R251"),
    // The physics estimator's run over a session (Isaac, 2026-11-18, in the
    // `ml/` port; numbered here as the next after R251).
    ("estimate-physics", "R252"),
    // `bike copy` (Isaac, 2026-11-20, whole-bike sim spec §12): a variant
    // or a new bike from another's numbers, with a fresh uid, so an agent
    // making test setups never hand-copies a bike file.
    ("copy", "R253"),
    // The feedback loop: simulate a setup change, write down what it should
    // do, and assign bikes to old rides in bulk.
    ("kinematics", "R254"),
    ("run", "R254"),
    ("sag", "R254"),
    ("predict", "R254"),
    ("set-bikes", "R254"),
];

/// Whether `verb` is in either vocabulary (the table's own vocabulary tests).
#[cfg(test)]
fn verb_is_known(verb: &str) -> bool {
    VERBS.contains(&verb) || VERBS_RULED.iter().any(|(v, _)| *v == verb)
}

/// Whether `noun` is in [`NOUNS`].
#[cfg(test)]
fn noun_is_known(noun: &str) -> bool {
    NOUNS.contains(&noun)
}

/// `set-start` → `setStart`, `fold-in` → `foldIn`, `new` → `new`.
fn camel_case(verb: &str) -> String {
    let mut out = String::with_capacity(verb.len());
    let mut upper_next = false;
    for ch in verb.chars() {
        if ch == '-' {
            upper_next = true;
        } else if upper_next {
            out.extend(ch.to_uppercase());
            upper_next = false;
        } else {
            out.push(ch);
        }
    }
    out
}

/// Look one row up by `noun` and `verb`.
pub fn find(noun: &str, verb: &str) -> Option<&'static CommandRow> {
    COMMANDS.iter().find(|r| r.noun == noun && r.verb == verb)
}

/// Every noun that has at least one row, in [`NOUNS`] order.
pub fn nouns_in_use() -> Vec<&'static str> {
    NOUNS.iter().copied().filter(|n| COMMANDS.iter().any(|r| r.noun == *n)).collect()
}

/// Every row for one noun, in table order.
pub fn rows_for(noun: &str) -> Vec<&'static CommandRow> {
    COMMANDS.iter().filter(|r| r.noun == noun).collect()
}

// ---------------------------------------------------------------------------
// Argument and flag definitions, shared where two rows take the same thing.
// ---------------------------------------------------------------------------

/// The motions `session synth` can generate (`synth::Protocol`).
const SYNTH_PROTOCOLS: &[&str] = &["loop", "calibration"];

const BIKE_ID_ARG: Arg = Arg {
    name: "bike_id",
    kind: ValueKind::Text,
    required: true,
    repeatable: false,
    choices: &[],
    help: "Bike id, as `bike list` prints it",
};

/// `--set` on the `sim` commands.
const SIM_SET_FLAG: Flag = Flag {
    long: "set",
    kind: Some(ValueKind::Text),
    repeatable: true,
    choices: &[],
    default: None,
    help: "A what-if setup value as `key=value` in the bike log's own keys, e.g. `shock.psi=210`; repeat for several. The answer compares it with the bike as it is. A value the model does not use is an error",
};

const SIM_AT_FLAG: Flag = Flag::value("at", ValueKind::Integer, "The bike's setup as of this Unix epoch millisecond; default now");

const SIM_VERSUS_FLAG: Flag = Flag::value("versus", ValueKind::Text, "Compare with this bike, e.g. a variant with another linkage or drivetrain");

const SIM_COG_FLAG: Flag = Flag::value("cog", ValueKind::Integer, "The gear, as the cog's teeth; default the middle of the cassette");

/// An integer flag with a default.
const fn integer_or(long: &'static str, default: &'static str, help: &'static str) -> Flag {
    Flag { long, kind: Some(ValueKind::Integer), repeatable: false, choices: &[], default: Some(default), help }
}

const SESSION_ID_ARG: Arg = Arg {
    name: "id",
    kind: ValueKind::Text,
    required: true,
    repeatable: false,
    choices: &[],
    help: "Session id, as `session list` prints it",
};

const WORKBOOK_FILE_ARG: Arg = Arg {
    name: "file",
    kind: ValueKind::Path,
    required: true,
    repeatable: false,
    choices: &[],
    help: "Path to an `.idl0wb` workbook",
};

/// `--session`, where a workbook command needs data to evaluate against.
const SESSION_PATH_FLAG: Flag = Flag {
    long: "session",
    kind: Some(ValueKind::Path),
    repeatable: true,
    choices: &[],
    default: None,
    help: "Session to evaluate against: an `.idl0` file, or a session id inside --data-dir (its data.parquet, laps from session.json); repeat it to evaluate the workbook's session tables over those sessions",
};

/// `--values` on `workbook eval` (engine-gaps N7): print every rank-0 and
/// `[lap]` result as `name  value  unit`, per session.
const VALUES_FLAG: Flag =
    Flag::switch("values", "Print every reduced (rank-0) and per-lap result as `name  value  unit`");

/// `--no-cache` on `workbook eval`: neither read nor write the session-set
/// result cache under `<data>/cache/eval/`.
const NO_CACHE_FLAG: Flag =
    Flag::switch("no-cache", "Do not read or write the session-set result cache (writes nothing to the data directory)");

/// `--track`, where lap-bound rows need a track artifact.
const TRACK_PATH_FLAG: Flag = Flag::value(
    "track",
    ValueKind::Path,
    "`.idl0t` track artifact, required only when a cell is lap-bound",
);

/// `--main-lap`, naming the lap a lap-scoped expression means.
///
/// There is no default. A `.idl0` file carries no designation (that lives in
/// a data directory's `session.json`), and defaulting to lap 1 would answer
/// a question the user did not ask. Without it, lap-scoped functions have no
/// window and the command says so on stderr.
const MAIN_LAP_FLAG: Flag = Flag::value(
    "main-lap",
    ValueKind::Integer,
    "1-based lap number that lap-scoped expressions mean; needs --track",
);

/// What `workbook export` can write.
pub const WORKBOOK_EXPORT_FORMATS: &[&str] = &["md", "json"];

// ---------------------------------------------------------------------------
// The table.
// ---------------------------------------------------------------------------

/// Every command, grouped by noun in [`NOUNS`] order.
pub const COMMANDS: &[CommandRow] = &[
    // --- session ----------------------------------------------------------
    CommandRow {
        noun: "session",
        verb: "list",
        args: &[],
        flags: &[
            Flag::value("venue", ValueKind::Text, "Only sessions whose venue contains this text, case-insensitively"),
            Flag::value("track", ValueKind::Text, "Only sessions that visited this track id"),
            Flag::value("since", ValueKind::Integer, "Only sessions starting at or after this Unix epoch millisecond"),
            Flag::value("until", ValueKind::Integer, "Only sessions starting at or before this Unix epoch millisecond"),
            Flag::value("tag", ValueKind::Text, "Only sessions carrying this tag, case-insensitively"),
        ],
        core_fn: "idl_library::catalog_read::list_sessions + idl_library::session_ops::filter_sessions",
        json_shape: Some("SessionSummary[]"),
        help: "List catalogued sessions, most recent first",
        tier: Tier::Core,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "session",
        verb: "show",
        args: &[SESSION_ID_ARG],
        flags: &[],
        core_fn: "idl_library::catalog_read::get_session",
        json_shape: Some("SessionDetail"),
        help: "Print one session's metadata, channels and laps",
        tier: Tier::Core,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "session",
        verb: "laps",
        args: &[SESSION_ID_ARG],
        flags: &[],
        core_fn: "idl_library::catalog_read::list_laps",
        json_shape: Some("LapSummary[]"),
        help: "Print one session's indexed laps",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "session",
        verb: "set-start",
        args: &[
            SESSION_ID_ARG,
            Arg {
                name: "utc-ms",
                kind: ValueKind::Integer,
                required: true,
                repeatable: false,
                choices: &[],
                help: "Recording start, Unix epoch milliseconds; must be greater than zero",
            },
        ],
        flags: &[],
        core_fn: "store::session_json::set_session_start",
        json_shape: Some("SessionJson"),
        help: "Set a session's recording start time by hand",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    CommandRow {
        noun: "session",
        verb: "set-meta",
        args: &[SESSION_ID_ARG],
        flags: &[
            Flag::value("venue", ValueKind::Text, "Venue name"),
            Flag::value("rider", ValueKind::Text, "Rider name"),
            Flag::value("bike", ValueKind::Text, "Bike name"),
            Flag::value(
                "bike-id",
                ValueKind::Text,
                "The bike it was ridden on, as `bike list` prints it: sets the bike, its name and what the ride took from the bike's log (needed by `estimate-physics`)",
            ),
            Flag::value("event", ValueKind::Text, "Event name"),
            Flag::value("event-session", ValueKind::Text, "Event session, e.g. `Qualifying 2`"),
            Flag::value("notes", ValueKind::Text, "Long comment"),
            Flag::value("tag", ValueKind::Text, "Tag"),
            Flag {
                long: "ignore-lap",
                kind: Some(ValueKind::Integer),
                repeatable: true,
                choices: &[],
                default: None,
                help: "Ignore this lap number: still listed, left out of the fastest lap and averages; repeat for several",
            },
            Flag {
                long: "unignore-lap",
                kind: Some(ValueKind::Integer),
                repeatable: true,
                choices: &[],
                default: None,
                help: "Count this lap number again; repeat for several",
            },
        ],
        core_fn: "idl_library::session_ops::apply_session_meta",
        json_shape: Some("SessionJson"),
        help: "Set a session's descriptive metadata; omitted fields are left alone",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    CommandRow {
        noun: "session",
        verb: "set-bikes",
        args: &[],
        flags: &[
            Flag::value("from", ValueKind::Path, "JSON file of `{\"<session id>\": \"<bike id>\", ...}`"),
            Flag::switch("replace", "Also overwrite a session's bike when it has a different one"),
        ],
        core_fn: "idl_library::session_ops::set_session_bikes",
        json_shape: Some("SessionBike[]"),
        help: "Set the bike many sessions were ridden on, from a file; one that has a different bike is left alone",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    CommandRow {
        noun: "session",
        verb: "import",
        args: &[Arg {
            name: "file",
            kind: ValueKind::Path,
            required: true,
            repeatable: false,
            choices: &[],
            help: "Log file to import (`.idl0`, `.fit`, `.gpx`, `.csv`)",
        }],
        flags: &[],
        core_fn: "idl_library::import::import_idl0_path (.idl0) or import_file_path (.fit/.gpx/.csv)",
        json_shape: Some("ImportReport"),
        help: "Import one log file into the data directory",
        tier: Tier::Core,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    CommandRow {
        noun: "session",
        verb: "synth",
        args: &[],
        flags: &[
            Flag::value("out", ValueKind::Path, "File to write the `.idl0` log to; the truth JSON goes beside it"),
            Flag {
                long: "laps",
                kind: Some(ValueKind::Integer),
                repeatable: false,
                choices: &[],
                default: Some("3"),
                help: "Complete circuits of the loop",
            },
            Flag {
                long: "lap-length-m",
                kind: Some(ValueKind::Integer),
                repeatable: false,
                choices: &[],
                default: Some("400"),
                help: "Loop perimeter in metres",
            },
            Flag {
                long: "rate-hz",
                kind: Some(ValueKind::Integer),
                repeatable: false,
                choices: &[],
                default: Some("800"),
                help: "IMU output data rate in Hz",
            },
            Flag {
                long: "gps-hz",
                kind: Some(ValueKind::Integer),
                repeatable: false,
                choices: &[],
                default: Some("5"),
                help: "GPS fix rate in Hz",
            },
            Flag {
                long: "seed",
                kind: Some(ValueKind::Integer),
                repeatable: false,
                choices: &[],
                default: Some("1"),
                help: "PRNG seed; the same seed and flags give byte-identical output",
            },
            Flag {
                long: "imu-count",
                kind: Some(ValueKind::Integer),
                repeatable: false,
                choices: &[],
                default: Some("3"),
                help: "How many of the three sensors to instrument (1-3)",
            },
            Flag {
                long: "noise",
                kind: Some(ValueKind::Text),
                repeatable: false,
                choices: &[],
                default: Some("1.0"),
                help: "Multiplies every sensor noise sigma; 0 gives a noiseless recording",
            },
            Flag {
                long: "protocol",
                kind: Some(ValueKind::Choice),
                repeatable: false,
                choices: SYNTH_PROTOCOLS,
                default: Some("loop"),
                help: "Motion to simulate: `loop` rides a circuit, `calibration` is the two-body rigid-body manoeuvre",
            },
        ],
        core_fn: "synth::generate",
        json_shape: Some("SynthReport"),
        help: "Generate a synthetic .idl0 session with a ground-truth JSON beside it (ruling R187)",
        tier: Tier::Rare,
        status: Status::Current,
        data_dir: false,
        writer: true,
    },
    CommandRow {
        noun: "session",
        verb: "calibrate",
        args: &[Arg {
            name: "file",
            kind: ValueKind::Path,
            required: true,
            repeatable: false,
            choices: &[],
            help: "`.idl0` log of the calibration manoeuvre to fit",
        }],
        flags: &[
            Flag::value(
                "truth",
                ValueKind::Path,
                "Ground-truth JSON from `session synth`; adds the error against it to the report",
            ),
            Flag {
                long: "imu",
                kind: Some(ValueKind::Integer),
                repeatable: true,
                choices: &[],
                default: None,
                help: "Fit only these IMU indices (repeat for several); default every complete one",
            },
            Flag {
                long: "rigid",
                kind: Some(ValueKind::Integer),
                repeatable: true,
                choices: &[],
                default: None,
                help: "Treat this IMU as rigid with the frame (a fork pod over a window with the bars still)",
            },
            Flag::value("from-ms", ValueKind::Integer, "Start of the window to fit, ms from the first common sample"),
            Flag::value("to-ms", ValueKind::Integer, "End of the window to fit, ms from the first common sample"),
            Flag::value("min-rate-mrad-s", ValueKind::Integer, "Lower the tumble-rate gate (default 2000 mrad/s) to study a slower tumble"),
        ],
        core_fn: "calibration::rigid::calibrate",
        json_shape: Some("CalibrationReport"),
        help: "Fit the rigid-body IMU calibration to a held-in-the-air session (ruling R238)",
        tier: Tier::Rare,
        status: Status::Current,
        data_dir: false,
        writer: false,
    },
    CommandRow {
        noun: "session",
        verb: "estimate-physics",
        args: &[SESSION_ID_ARG],
        flags: &[
            Flag::switch("refit", "Fit the bike's geometry from this session again, even if its calibration has a current fit"),
            Flag::value("front-travel-mm", ValueKind::Integer, "Fork travel, mm; default the bike's (`bike set --front-travel-mm`)"),
            Flag::value("rear-travel-mm", ValueKind::Integer, "Rear travel, mm; default the bike's linkage"),
            Flag::value("threads", ValueKind::Integer, "Worker threads; default every core but two (at most 4 on a phone)"),
            Flag::value("from-ms", ValueKind::Integer, "Only from here, ms from the session's first sample (with `--to-ms`): less memory, and a first fit uses windows inside it"),
            Flag::value("to-ms", ValueKind::Integer, "Only to here, ms from the session's first sample"),
            Flag::switch("nav", "Estimate the bike's attitude and velocity too (roll, pitch, heading, course, slip, speed, body accel; reads GPS). Experimental: being checked against the old estimator"),
            Flag::switch("forces", "Run the force model too: tyre loads and deflections, fork and shock forces, the rider's force and moment on the bike (`Physics ... (N)` channels); the dampers and the rider's springs are identified on a few windows first and printed. Needs the bike's linkage with shock eyes, masses and pressures. Experimental"),
            Flag::value("params", ValueKind::Text, "Bike parameters for this run only, never saved: `key=value` pairs separated by commas (e.g. `fork.psi=75,shock.psi=220`), on top of the bike's at the ride's date"),
        ],
        core_fn: "idl_library::physics::estimate_physics",
        json_shape: Some("PhysicsReport"),
        help: "Estimate travel, steer, fork bending and flex with the physics model (no drift: travel is seen through the pods' lever arms); fits the bike's geometry the first time and writes the channels to the session's derived files",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    // --- workbook ---------------------------------------------------------
    CommandRow {
        noun: "workbook",
        verb: "new",
        args: &[Arg {
            name: "file",
            kind: ValueKind::Path,
            required: true,
            repeatable: false,
            choices: &[],
            help: "Workbook file to create; refuses to overwrite an existing one",
        }],
        flags: &[
            Flag {
                long: "template",
                kind: Some(ValueKind::Choice),
                repeatable: false,
                choices: WORKBOOK_TEMPLATES,
                default: Some("blank"),
                help: "Skeleton to write: `blank` is front matter only, `session` adds a math and a table cell",
            },
            Flag::value("session", ValueKind::Text, "Session id to reference from the `session` template"),
        ],
        core_fn: "commands::workbook_ops::new_workbook",
        json_shape: Some("WorkbookNewReport"),
        help: "Create a new workbook from a built-in skeleton",
        // R225 ratified this tier on the app side; the two tables share the
        // id `workbook.new`, so the tier is that ruling's, not this row's.
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    CommandRow {
        noun: "workbook",
        verb: "check",
        args: &[WORKBOOK_FILE_ARG],
        flags: &[SESSION_PATH_FLAG, TRACK_PATH_FLAG, MAIN_LAP_FLAG],
        core_fn: "workbook::v3::parse_workbook",
        json_shape: Some("WorkbookCheckReport"),
        help: "Parse a workbook and report every structural problem",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "workbook",
        verb: "cells",
        args: &[WORKBOOK_FILE_ARG],
        flags: &[],
        core_fn: "workbook::v3::parse_workbook",
        json_shape: Some("WorkbookCellSummary[]"),
        help: "List a workbook's cells in document order",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "workbook",
        verb: "eval",
        args: &[WORKBOOK_FILE_ARG],
        flags: &[SESSION_PATH_FLAG, TRACK_PATH_FLAG, MAIN_LAP_FLAG, VALUES_FLAG, NO_CACHE_FLAG],
        core_fn: "workbook::v3::eval_cells",
        json_shape: Some("WorkbookEvalReport"),
        help: "Evaluate a workbook against a session, or its session tables over its `sessions` set",
        tier: Tier::Core,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "workbook",
        verb: "data",
        args: &[
            WORKBOOK_FILE_ARG,
            Arg {
                name: "cell",
                kind: ValueKind::Text,
                required: true,
                repeatable: false,
                choices: &[],
                help: "Cell id, as `workbook cells` prints it",
            },
        ],
        flags: &[
            SESSION_PATH_FLAG,
            TRACK_PATH_FLAG,
            MAIN_LAP_FLAG,
            Flag::value("from-ms", ValueKind::Integer, "Print only samples from here, ms from the session's first sample (time-axis series; the cell is still evaluated over the whole session)"),
            Flag::value("to-ms", ValueKind::Integer, "Print only samples up to here, ms from the session's first sample"),
            Flag {
                long: "def",
                kind: Some(ValueKind::Text),
                repeatable: true,
                choices: &[],
                default: None,
                help: "Print only this definition; repeat it for more",
            },
        ],
        core_fn: "workbook::v3::eval_cells",
        json_shape: Some("WorkbookCellData"),
        help: "Print one cell's evaluated series or table",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "workbook",
        verb: "export",
        args: &[WORKBOOK_FILE_ARG],
        flags: &[
            Flag::value("out", ValueKind::Path, "File to write; stdout when omitted"),
            Flag {
                long: "format",
                kind: Some(ValueKind::Choice),
                repeatable: false,
                choices: WORKBOOK_EXPORT_FORMATS,
                default: Some("md"),
                help: "`md` re-renders the workbook source, `json` writes its evaluated cells",
            },
            SESSION_PATH_FLAG,
            TRACK_PATH_FLAG,
            MAIN_LAP_FLAG,
        ],
        core_fn: "workbook::v3::render_workbook",
        json_shape: None,
        help: "Write a workbook out as Markdown or as evaluated JSON",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    // --- track ------------------------------------------------------------
    CommandRow {
        noun: "track",
        verb: "list",
        args: &[],
        flags: &[],
        core_fn: "idl_rs::track_artifact::path::list_track_files + idl_rs::track_artifact::read::read_track",
        json_shape: Some("TrackSummary[]"),
        help: "List the tracks in the library",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "track",
        verb: "detect",
        args: &[SESSION_ID_ARG],
        flags: &[],
        core_fn: "idl_library::lap_index::index_session_laps",
        json_shape: Some("LapIndexReport"),
        help: "Re-detect track visits and laps for one session",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    // --- bike (R251) -------------------------------------------------------
    CommandRow {
        noun: "bike",
        verb: "list",
        args: &[],
        flags: &[],
        core_fn: "idl_library::bikelog::load_bikes",
        json_shape: Some("Bike[]"),
        help: "List the bikes in the library",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "bike",
        verb: "show",
        args: &[BIKE_ID_ARG],
        flags: &[Flag::value("at", ValueKind::Integer, "Work the setup sheet out as of this Unix epoch millisecond; default now")],
        core_fn: "idl_library::bikelog::running_sheet",
        json_shape: Some("BikeShow"),
        help: "Show a bike's log and its setup sheet",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "bike",
        verb: "note",
        args: &[BIKE_ID_ARG],
        flags: &[
            Flag::value("text", ValueKind::Text, "The note, in the rider's words"),
            Flag {
                long: "change",
                kind: Some(ValueKind::Text),
                repeatable: true,
                choices: &[],
                default: None,
                help: "A changed setup value as `key=value`, e.g. `fork.lsc=9`; repeat for several",
            },
            Flag::value("at", ValueKind::Integer, "When it happened, Unix epoch milliseconds; default now"),
            Flag::value("device", ValueKind::Text, "Who wrote it, e.g. `agent`; default `cli`"),
        ],
        core_fn: "idl_library::bikelog::save_entry",
        json_shape: Some("Entry"),
        help: "Add a note to a bike's log; its changes update the setup sheet",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    CommandRow {
        noun: "bike",
        verb: "copy",
        args: &[BIKE_ID_ARG],
        flags: &[
            Flag::value("variant", ValueKind::Text, "Make a variant (an idea for this bike) with this name, e.g. `lower idler`"),
            Flag::value("initials", ValueKind::Text, "Make a new real bike for this owner instead (their initials)"),
            Flag::value("year", ValueKind::Integer, "The new bike's model year; default the source's"),
        ],
        core_fn: "idl_library::bikelog::copy_bike",
        json_shape: Some("BikeFile"),
        help: "Copy a bike's parameters into a variant of it, or into a new bike for another owner",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    CommandRow {
        noun: "bike",
        verb: "calibrate",
        args: &[BIKE_ID_ARG],
        flags: &[
            Flag::value("still", ValueKind::Text, "Session id (or its first characters) of a recording with the bike still and level"),
            Flag::value("still-from-ms", ValueKind::Integer, "Start of the still window, ms from the recording's first common sample; default 1000"),
            Flag::value("still-to-ms", ValueKind::Integer, "End of the still window; default the end of the recording"),
            Flag::value("protocol", ValueKind::Text, "Session id of the hand-protocol recording (bars swung, bike turned about); default the `--still` session when any window below is given"),
            Flag::value("rigid-from-ms", ValueKind::Integer, "Start of the window where the bike was turned about as one body"),
            Flag::value("rigid-to-ms", ValueKind::Integer, "End of that window"),
            Flag::value("fork-from-ms", ValueKind::Integer, "Start of the part of it where the bars did not turn; default the rigid window"),
            Flag::value("fork-to-ms", ValueKind::Integer, "End of that part"),
            Flag::value("steer-from-ms", ValueKind::Integer, "Start of the window with the frame still and the bars swung"),
            Flag::value("steer-to-ms", ValueKind::Integer, "End of that window"),
            Flag::value("forward-from", ValueKind::Text, "Session id of a ride: set the newest calibration's forward and steering zero so that ride's straight-line riding reads zero slip and zero steer, instead of fitting a new calibration"),
            Flag::value("wheelbase-mm", ValueKind::Integer, "Set the newest calibration's wheelbase (suspension topped out), mm, instead of fitting a new calibration; the understeer outputs need it"),
            Flag::value("note", ValueKind::Text, "Free text kept with the calibration"),
            Flag::value("delete", ValueKind::Text, "Remove this calibration id instead of fitting one"),
        ],
        core_fn: "idl_rs::commands::calibration_ops::fit_bike_calibration",
        json_shape: Some("BikeCalibration"),
        help: "Fit a bike's IMU calibration from its recordings and save it in the bike's file; sessions on that bike then use it",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    CommandRow {
        noun: "bike",
        verb: "set",
        args: &[BIKE_ID_ARG],
        flags: &[
            Flag::value("linkage", ValueKind::Path, "The linkage photo tool's JSON export (`ml/tools/linkage.html`): the rear 4-bar and rear travel"),
            Flag::value("shock-mm", ValueKind::Integer, "The shock's specified eye-to-eye length, mm: checks the photo's scale"),
            Flag::value("front-travel-mm", ValueKind::Integer, "The fork's travel, mm"),
        ],
        core_fn: "idl_library::bikelog::save_linkage",
        json_shape: Some("Linkage"),
        help: "Set a bike's suspension geometry for the physics estimator: its rear linkage (from the photo tool) and travel",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    CommandRow {
        noun: "bike",
        verb: "predict",
        args: &[
            BIKE_ID_ARG,
            Arg {
                name: "entry_id",
                kind: ValueKind::Text,
                required: true,
                repeatable: false,
                choices: &[],
                help: "The log entry that makes the change, as `bike note` prints it",
            },
        ],
        flags: &[
            Flag::value("metric", ValueKind::Text, "A maths expression that gives one number for a lap, e.g. `max([Rear travel (mm)])`"),
            Flag::value("unit", ValueKind::Text, "The metric's unit; needed only when the engine doesn't know it"),
            Flag::value("expect-change", ValueKind::Text, "The change expected, after less before"),
            Flag::value("expect-value", ValueKind::Text, "Or the value expected after"),
            Flag::value("plus-minus", ValueKind::Text, "Half-width of the range expected with about 95 % confidence, in the metric's unit"),
            Flag::value("baseline", ValueKind::Text, "Session id of the ride before the change to measure against"),
            Flag {
                long: "baseline-lap",
                kind: Some(ValueKind::Integer),
                repeatable: true,
                choices: &[],
                default: None,
                help: "Only this lap of it; repeat for several. Default every counted lap before the change",
            },
            Flag::value("model", ValueKind::Text, "What made the prediction: the command run, or a few words for a judgement"),
            Flag::value("conversation", ValueKind::Text, "Id of the conversation holding the reasoning"),
        ],
        core_fn: "idl_library::prediction::predict",
        json_shape: Some("Predicted"),
        help: "Write down what a setup change in a bike's log should do, before riding it",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    CommandRow {
        noun: "bike",
        verb: "check",
        args: &[
            BIKE_ID_ARG,
            Arg {
                name: "prediction_id",
                kind: ValueKind::Text,
                required: true,
                repeatable: false,
                choices: &[],
                help: "The prediction, as `bike predict` and `bike show` print it",
            },
        ],
        flags: &[Flag {
            long: "session",
            kind: Some(ValueKind::Text),
            repeatable: true,
            choices: &[],
            default: None,
            help: "Only this ride after the change; repeat for several. Default every ride up to the bike's next setup change",
        }],
        core_fn: "idl_library::prediction::check",
        json_shape: Some("Check"),
        help: "Measure a prediction against the laps ridden since: matched, missed, or not distinguishable from normal variation",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    // --- sim --------------------------------------------------------------
    CommandRow {
        noun: "sim",
        verb: "sag",
        args: &[BIKE_ID_ARG],
        flags: &[SIM_SET_FLAG, SIM_VERSUS_FLAG, SIM_AT_FLAG],
        core_fn: "idl_library::simulate::suspension",
        json_shape: Some("SimReport"),
        help: "Work out a bike's static sag and spring forces, fork and shock, beside its logged sag measurements",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "sim",
        verb: "kinematics",
        args: &[BIKE_ID_ARG],
        flags: &[SIM_VERSUS_FLAG, SIM_COG_FLAG, integer_or("samples", "9", "Travels to print, evenly spaced, 2 to 81")],
        core_fn: "idl_library::simulate::gear_table",
        json_shape: Some("SimReport"),
        help: "Print leverage, chain growth, kickback, cage angle and anti-squat through a bike's rear travel",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "sim",
        verb: "run",
        args: &[BIKE_ID_ARG],
        flags: &[
            SIM_SET_FLAG,
            SIM_VERSUS_FLAG,
            SIM_AT_FLAG,
            SIM_COG_FLAG,
            integer_or("bump-height-mm", "80", "Each bump's height, mm; negative for a step down"),
            integer_or("bump-length-mm", "600", "Each bump's length along the trail, mm"),
            integer_or("count", "4", "Number of bumps, 1 to 200"),
            integer_or("spacing-ms", "350", "Time from one bump to the next, ms"),
            integer_or("speed-kmh", "22", "Ground speed, km/h"),
            integer_or("pedal-nm", "0", "Mean crank torque, N m; 0 coasts"),
            integer_or("cadence-rpm", "80", "Cadence while pedalling, rpm"),
            Flag::value("session", ValueKind::Text, "Replay a stretch of this ride instead of bumps: its recorded motion drives the chain, so no setup value can be changed (`--set` is an error)"),
            Flag::value("from-ms", ValueKind::Integer, "Start of the stretch, ms from the ride's first sample"),
            Flag::value("to-ms", ValueKind::Integer, "End of the stretch, at most 120 s later"),
        ],
        core_fn: "idl_rs::sim::model::Model::run_bumps + run_recorded",
        json_shape: Some("SimReport"),
        help: "Ride a bike's rear end over bumps, or its chain over a recorded stretch, and sum up what the suspension and chain did",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    // --- catalog ----------------------------------------------------------
    CommandRow {
        noun: "catalog",
        verb: "verify",
        args: &[],
        flags: &[],
        core_fn: "idl_library::verify::verify",
        json_shape: Some("Finding[]"),
        help: "Run contract C4 §7's checks against the data directory",
        tier: Tier::Rare,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "catalog",
        verb: "rebuild",
        args: &[],
        flags: &[],
        core_fn: "idl_library::catalog::rebuild_catalog",
        json_shape: Some("RebuildReport"),
        help: "Rebuild the catalog index from the canonical files",
        tier: Tier::Rare,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    // --- library (R197; these verbs keep the names they shipped with) -----
    CommandRow {
        noun: "library",
        verb: "fold-in",
        args: &[Arg {
            name: "folder",
            kind: ValueKind::Path,
            required: true,
            repeatable: false,
            choices: &[],
            help: "Folder to fold into the library",
        }],
        flags: &[
            Flag::switch("move", "Delete each source file once its blob has verified in the store"),
            Flag::switch("recursive", "Descend into sub-directories"),
        ],
        core_fn: "idl_library::import::import_file_path (per file)",
        json_shape: Some("FoldInReport"),
        help: "Import every importable file in a folder",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    CommandRow {
        noun: "library",
        verb: "scan",
        args: &[Arg {
            name: "folder",
            kind: ValueKind::Path,
            required: true,
            repeatable: false,
            choices: &[],
            help: "Folder to scan",
        }],
        flags: &[Flag::switch("recursive", "Descend into sub-directories")],
        core_fn: "idl_library::scan::scan_folder_with_blob_check",
        json_shape: Some("ScanReport"),
        help: "Preview what folding a folder in would import",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "library",
        verb: "stale",
        args: &[],
        flags: &[],
        core_fn: "idl_library::catalog_read::list_stale_sessions",
        json_shape: Some("StaleSession[]"),
        help: "List sessions whose data.parquet predates this importer version",
        tier: Tier::Rare,
        status: Status::Current,
        data_dir: true,
        writer: false,
    },
    CommandRow {
        noun: "library",
        verb: "index",
        args: &[Arg {
            name: "sessions",
            kind: ValueKind::Text,
            required: false,
            repeatable: true,
            choices: &[],
            help: "Session ids to index; with none, every session whose index is stale",
        }],
        flags: &[
            Flag::switch("all", "Consider every session, not only the stale ones"),
            Flag::switch("force", "Recompute even where the stamps are already current"),
            Flag::value("workers", ValueKind::Integer, "Pool width; defaults to physical cores minus one"),
        ],
        core_fn: "idl_library::index_job::run_index_job",
        json_shape: Some("IndexJobReport"),
        help: "Detect track visits and laps for sessions whose index is missing or stale",
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    CommandRow {
        noun: "library",
        verb: "rebuild",
        args: &[Arg {
            name: "sessions",
            kind: ValueKind::Text,
            required: false,
            repeatable: true,
            choices: &[],
            help: "Session ids to rebuild; mutually exclusive with --all",
        }],
        flags: &[Flag::switch("all", "Rebuild every session `library stale` lists")],
        core_fn: "idl_library::import::reimport_session",
        json_shape: Some("RebuildSessionsReport"),
        help: "Re-import listed sessions from their own blobs",
        // Shared id `library.rebuild`: R225 set this tier on the app side.
        tier: Tier::Occasional,
        status: Status::Current,
        data_dir: true,
        writer: true,
    },
    // --- docs -------------------------------------------------------------
    CommandRow {
        noun: "docs",
        verb: "workbook",
        args: &[],
        flags: &[
            Flag::value("out", ValueKind::Path, "File to write; overwritten wholesale"),
            Flag::value("src", ValueKind::Path, "Directory of curated Markdown sections"),
        ],
        core_fn: "docs::render_workbook_reference",
        json_shape: None,
        help: "Regenerate the workbook reference from the engine's own catalogs, or its builtin catalog as JSON with --json (ruling R249)",
        tier: Tier::Rare,
        status: Status::Current,
        data_dir: false,
        writer: true,
    },
    CommandRow {
        noun: "docs",
        verb: "cli",
        args: &[],
        flags: &[Flag::value("out", ValueKind::Path, "File to write; stdout when omitted")],
        core_fn: "idl_rs_cli::markdown::render_command_reference",
        json_shape: Some("CommandTable"),
        help: "Emit this command table as Markdown, or as JSON with --json",
        tier: Tier::Rare,
        status: Status::Current,
        data_dir: false,
        writer: true,
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn every_row_uses_a_noun_from_the_closed_vocabulary() {
        // Arrange
        let rows = COMMANDS;

        // Act
        let strays: Vec<&str> =
            rows.iter().filter(|r| !noun_is_known(r.noun)).map(|r| r.noun).collect();

        // Assert — ruling R230's enumeration check, noun half.
        assert!(strays.is_empty(), "nouns outside NOUNS: {strays:?}");
    }

    #[test]
    fn every_row_uses_a_verb_from_the_closed_vocabulary_or_a_named_ruling() {
        // Arrange
        let rows = COMMANDS;

        // Act
        let strays: Vec<String> = rows
            .iter()
            .filter(|r| r.status == Status::Current && !verb_is_known(r.verb))
            .map(|r| r.usage())
            .collect();

        // Assert — ruling R230's enumeration check, verb half.
        assert!(strays.is_empty(), "verbs in neither VERBS nor VERBS_RULED: {strays:?}");
    }

    #[test]
    fn the_ruled_verb_list_is_exactly_what_the_rulings_added() {
        // Arrange
        let expected = [
            "set-start", "set-meta", "cells", "data", "detect", "laps", "stale", "workbook", "cli",
            "synth", "calibrate", "note", "estimate-physics", "copy", "kinematics", "run", "sag",
            "predict", "set-bikes",
        ];

        // Act
        let actual: Vec<&str> = VERBS_RULED.iter().map(|(v, _)| *v).collect();

        // Assert — adding a verb means editing this list and naming its ruling.
        assert_eq!(actual, expected);
    }

    #[test]
    fn no_ruled_verb_duplicates_one_already_in_the_closed_list() {
        // Arrange
        let closed: HashSet<&str> = VERBS.iter().copied().collect();

        // Act
        let overlap: Vec<&str> =
            VERBS_RULED.iter().map(|(v, _)| *v).filter(|v| closed.contains(v)).collect();

        // Assert
        assert!(overlap.is_empty(), "already in VERBS: {overlap:?}");
    }

    #[test]
    fn every_ruled_verb_names_the_ruling_that_added_it() {
        // Arrange — a verb is granted only by a numbered ruling (`R229`);
        // the app's `cliTable.test.ts` enforces the same rule on the
        // generated copy, so the two must agree. Anything else names
        // nothing and is the thing this test exists to catch.
        let rows = VERBS_RULED;
        let names_a_source = |ruling: &str| {
            ruling.starts_with('R') && ruling[1..].starts_with(|c: char| c.is_ascii_digit())
        };

        // Act
        let unnamed: Vec<&str> =
            rows.iter().filter(|(_, ruling)| !names_a_source(ruling)).map(|(v, _)| *v).collect();

        // Assert
        assert!(unnamed.is_empty(), "no ruling recorded for: {unnamed:?}");
    }

    #[test]
    fn no_two_rows_share_a_noun_and_verb() {
        // Arrange
        let mut seen: HashSet<(&str, &str)> = HashSet::new();

        // Act
        let dupes: Vec<String> = COMMANDS
            .iter()
            .filter(|r| !seen.insert((r.noun, r.verb)))
            .map(|r| r.usage())
            .collect();

        // Assert
        assert!(dupes.is_empty(), "duplicate rows: {dupes:?}");
    }

    #[test]
    fn every_row_takes_json_and_every_writer_takes_dry_run() {
        // Arrange
        let rows = COMMANDS;

        // Act / Assert — R230 item 3's uniform behaviour.
        for row in rows {
            let flags = row.all_flags();
            let longs: Vec<&str> = flags.iter().map(|f| f.long).collect();

            assert!(longs.contains(&"json"), "{row} has no --json");
            assert_eq!(row.writer, longs.contains(&"dry-run"), "{row}'s --dry-run does not match `writer`");
            assert_eq!(row.data_dir, longs.contains(&"data-dir"), "{row}'s --data-dir does not match `data_dir`");
        }
    }

    #[test]
    fn no_row_declares_a_flag_that_shadows_a_uniform_one() {
        // Arrange
        let uniform = ["json", "data-dir", "dry-run"];

        // Act
        let shadowed: Vec<String> = COMMANDS
            .iter()
            .flat_map(|r| r.flags.iter().map(move |f| (r, f)))
            .filter(|(_, f)| uniform.contains(&f.long))
            .map(|(r, f)| format!("{r} --{}", f.long))
            .collect();

        // Assert
        assert!(shadowed.is_empty(), "rows redeclaring a uniform flag: {shadowed:?}");
    }

    #[test]
    fn no_row_has_a_duplicate_flag_or_argument_name() {
        // Arrange
        let rows = COMMANDS;

        // Act / Assert
        for row in rows {
            let mut flags = HashSet::new();
            for flag in row.all_flags() {
                assert!(flags.insert(flag.long), "{row} declares --{} twice", flag.long);
            }
            let mut args = HashSet::new();
            for arg in row.args {
                assert!(args.insert(arg.name), "{row} declares <{}> twice", arg.name);
            }
        }
    }

    #[test]
    fn a_required_argument_never_follows_an_optional_one() {
        // Arrange
        let rows = COMMANDS;

        // Act / Assert — clap cannot build the other order.
        for row in rows {
            let first_optional = row.args.iter().position(|a| !a.required);
            if let Some(at) = first_optional {
                assert!(
                    row.args[at..].iter().all(|a| !a.required),
                    "{row} has a required argument after an optional one"
                );
            }
        }
    }

    #[test]
    fn only_the_last_argument_is_ever_repeatable() {
        // Arrange
        let rows = COMMANDS;

        // Act / Assert — clap cannot place a positional after a variadic one.
        for row in rows {
            if let Some(at) = row.args.iter().position(|a| a.repeatable) {
                assert_eq!(at, row.args.len() - 1, "{row}'s repeatable argument is not last");
            }
        }
    }

    #[test]
    fn a_choice_valued_flag_lists_its_choices_and_defaults_to_one_of_them() {
        // Arrange
        let rows = COMMANDS;

        // Act / Assert
        for row in rows {
            for flag in row.flags {
                if flag.kind == Some(ValueKind::Choice) {
                    assert!(!flag.choices.is_empty(), "{row} --{} has no choices", flag.long);
                    if let Some(default) = flag.default {
                        assert!(
                            flag.choices.contains(&default),
                            "{row} --{}'s default `{default}` is not one of its choices",
                            flag.long
                        );
                    }
                } else {
                    assert!(flag.choices.is_empty(), "{row} --{} lists choices but is not a choice", flag.long);
                }
            }
        }
    }

    #[test]
    fn every_row_names_a_core_function_and_a_one_line_help() {
        // Arrange
        let rows = COMMANDS;

        // Act / Assert — R230: no CLI-only logic, and the help is one line.
        for row in rows {
            assert!(!row.core_fn.is_empty(), "{row} names no core function");
            assert!(!row.help.is_empty(), "{row} has no help");
            assert!(!row.help.contains('\n'), "{row}'s help is more than one line");
            assert!(!row.help.ends_with('.'), "{row}'s help ends with a full stop");
        }
    }

    #[test]
    fn the_shared_id_is_the_dotted_camel_case_spelling_the_app_table_uses() {
        // Arrange
        let new = find("workbook", "new").unwrap();
        let set_start = find("session", "set-start").unwrap();
        let fold_in = find("library", "fold-in").unwrap();

        // Act
        let ids = [new.id(), set_start.id(), fold_in.id()];

        // Assert
        assert_eq!(ids, ["workbook.new", "session.setStart", "library.foldIn"]);
    }

    #[test]
    fn usage_prints_required_arguments_in_angle_brackets_and_optional_in_square() {
        // Arrange
        let set_start = find("session", "set-start").unwrap();
        let index = find("library", "index").unwrap();

        // Act
        let usages = [set_start.usage(), index.usage()];

        // Assert
        assert_eq!(usages, ["session set-start <id> <utc-ms>", "library index [sessions]"]);
    }

    #[test]
    fn every_noun_in_use_has_at_least_one_row_and_device_has_none_yet() {
        // Arrange
        let in_use = nouns_in_use();

        // Act
        let has_device = in_use.contains(&"device");

        // Assert — `device` is in R230's vocabulary for the transport lane;
        // no row claims it yet, and that is not a failure.
        assert!(!has_device);
        assert_eq!(in_use, ["session", "workbook", "track", "bike", "sim", "catalog", "library", "docs"]);
    }

    #[test]
    fn rows_for_returns_a_nouns_rows_in_table_order() {
        // Arrange
        let noun = "catalog";

        // Act
        let verbs: Vec<&str> = rows_for(noun).iter().map(|r| r.verb).collect();

        // Assert
        assert_eq!(verbs, ["verify", "rebuild"]);
    }

    #[test]
    fn find_returns_nothing_for_a_noun_verb_pair_that_is_not_registered() {
        // Arrange
        let noun = "catalog";

        // Act
        let row = find(noun, "delete");

        // Assert
        assert!(row.is_none());
    }
}
