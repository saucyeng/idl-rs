//! The importer-version gate (ruling of 2026-10-28, session-sets spec Q4):
//! `data.parquet` is a function of (blob, importer version), so an importer's
//! version must change whenever its output can. Each importer's test imports a
//! fixture, fingerprints the result ([`fingerprint`]) and checks it against
//! that importer's history of `(version, fingerprint)` pairs
//! ([`assert_output_matches_version`]). Changing what an importer produces
//! without a new version fails the test; so does reusing a version.
//!
//! The fingerprint is taken after [`crate::session::synthesis::synthesize_base_channels`],
//! as the library writes it: a change to the shared `Time`/`Distance`
//! synthesis also needs every importer's version bumped, so that every
//! existing session is offered for rebuild (`library stale`).

use crate::session::Session;

/// A SHA-256 (lowercase hex) over everything an import writes into a session:
/// its metadata and, channel by channel in id order, the id, unit, source
/// kind, nominal rate, both time axes, the values and the gap spans. Floats
/// are hashed at 10 significant digits ([`float_text`]): any real change
/// shows, but the last-bit differences between platforms' `sin`/`cos` (the
/// `Distance` synthesis) do not, so the gate passes on CI's Linux and on
/// Windows alike.
pub fn fingerprint(session: &Session) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    let mut put = |bytes: &[u8]| {
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    };
    put(session.session_id.as_bytes());
    put(format!("{:?}", session.device_id).as_bytes());
    put(&session.timestamp_utc_ms.to_le_bytes());
    put(format!("{:?}", session.timestamp_source).as_bytes());
    put(format!("{:?}", session.config_checksum).as_bytes());
    put(format!("{:?}", session.source_format).as_bytes());
    let mut channels: Vec<_> = session.channels.iter().collect();
    channels.sort_by(|a, b| a.channel_id.cmp(&b.channel_id));
    for c in channels {
        put(c.channel_id.as_bytes());
        put(c.unit.as_bytes());
        put(c.source_kind.as_bytes());
        put(float_text(c.nominal_rate_hz).as_bytes());
        put(&c.t_us.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>());
        put(format!("{:?}", c.t_recorded_us).as_bytes());
        put(c.column.materialize().iter().map(|v| float_text(*v)).collect::<Vec<_>>().join(",").as_bytes());
        put(&c.gaps.iter().flat_map(|g| [g.start as u64, g.len as u64]).flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>());
    }
    format!("{:x}", h.finalize())
}

/// `v` as text at 10 significant digits (`NaN` and the infinities as
/// themselves), for [`fingerprint`].
fn float_text(v: f64) -> String {
    format!("{v:.9e}")
}

/// Fails unless `history` (oldest first, as committed beside the importer)
/// pairs `version` with exactly `fingerprint`, and names every version once.
/// The message says what to do: bump the version and add a pair.
pub fn assert_output_matches_version(importer: &str, version: &str, fingerprint: &str, history: &[(&str, &str)]) {
    for (i, (v, _)) in history.iter().enumerate() {
        assert!(
            !history[..i].iter().any(|(w, _)| w == v),
            "{importer}: version {v} appears twice in its output history; each version names one output"
        );
    }
    match history.iter().find(|(v, _)| *v == version) {
        Some((_, recorded)) => assert_eq!(
            *recorded, fingerprint,
            "{importer} {version}: the import's output changed. Bump the importer's version and add (\"<new version>\", \"{fingerprint}\") to its output history, so existing sessions show as stale and can be rebuilt"
        ),
        None => panic!("{importer} {version} is not in its output history: add (\"{version}\", \"{fingerprint}\")"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::Importer;

    /// The library's import pipeline as far as the session: import, then synthesis.
    fn imported(mut session: Session) -> Session {
        crate::session::synthesis::synthesize_base_channels(&mut session);
        session
    }

    /// The `.idl0` importer over the committed three-lap synthetic ride.
    const IDL0_HISTORY: &[(&str, &str)] = &[("0.3.0", "5d9ac111810b63de122dab04bf56f712edc1108fd63040154c39ccdfc778a489")];

    /// The `.idl1` importer over the committed firmware golden file.
    const IDL1_HISTORY: &[(&str, &str)] = &[("0.1.0", "e1b94dcd6da155ca0d21bb66ba6d08452fdce68e421800cde7f49e5fd97a7285")];

    /// The GPX importer over a three-point track.
    const GPX_HISTORY: &[(&str, &str)] = &[("0.1.0", "a106f9b53f14295198756ce9f4c92dfbc0a67adf4fbd2244f925990c9ebca7a7")];

    /// The CSV importer over a three-row, two-column file.
    const CSV_HISTORY: &[(&str, &str)] = &[("0.1.0", "0e6a90b32252836d0750872981d22edf1f9180be97b66bf2a435b714e4a6fa2f")];

    #[test]
    fn idl0_importer_output_matches_its_version() {
        // Arrange
        let bytes = include_bytes!("../../tests/fixtures/synth-3lap.idl0");

        // Act
        let session = imported(crate::parse::parse(bytes).unwrap().session);

        // Assert
        assert_output_matches_version("idl0", crate::parse::IDL0_IMPORTER_VERSION, &fingerprint(&session), IDL0_HISTORY);
    }

    #[test]
    fn idl1_importer_output_matches_its_version() {
        // Arrange
        let bytes = include_bytes!("../parse/testdata/firmware_golden.idl1");

        // Act
        let session = imported(crate::parse::parse(bytes).unwrap().session);

        // Assert
        assert_output_matches_version("idl1", crate::parse::IDL1_IMPORTER_VERSION, &fingerprint(&session), IDL1_HISTORY);
    }

    #[test]
    fn gpx_importer_output_matches_its_version() {
        // Arrange
        let gpx = r#"<?xml version="1.0"?><gpx><trk><trkseg>
<trkpt lat="42.1" lon="-76.2"><ele>300.0</ele><time>2026-11-07T14:00:00Z</time></trkpt>
<trkpt lat="42.1001" lon="-76.2001"><ele>301.0</ele><time>2026-11-07T14:00:01Z</time></trkpt>
<trkpt lat="42.1003" lon="-76.2002"><ele>302.5</ele><time>2026-11-07T14:00:02Z</time></trkpt>
</trkseg></trk></gpx>"#;
        let importer = crate::import::gpx::GpxImporter;

        // Act
        let session = imported(importer.import(gpx.as_bytes(), &"ab".repeat(32)).unwrap().session);

        // Assert
        assert_output_matches_version("gpx", importer.importer_version(), &fingerprint(&session), GPX_HISTORY);
    }

    #[test]
    fn csv_importer_output_matches_its_version() {
        // Arrange
        let csv = "t_seconds,a,b\n0.0,10.0,1.0\n0.5,11.0,2.0\n1.0,12.5,\n";
        let importer = crate::import::csv::CsvImporter;

        // Act
        let session = imported(importer.import(csv.as_bytes(), &"cd".repeat(32)).unwrap().session);

        // Assert
        assert_output_matches_version("csv", importer.importer_version(), &fingerprint(&session), CSV_HISTORY);
    }

    #[test]
    #[should_panic(expected = "output changed")]
    fn assert_output_matches_version_same_version_new_output_fails_asking_for_a_bump() {
        assert_output_matches_version("x", "1.0.0", "new", &[("1.0.0", "old")]);
    }

    #[test]
    #[should_panic(expected = "appears twice")]
    fn assert_output_matches_version_a_version_listed_twice_fails() {
        assert_output_matches_version("x", "1.0.1", "b", &[("1.0.0", "a"), ("1.0.0", "b"), ("1.0.1", "b")]);
    }

    #[test]
    fn assert_output_matches_version_bumped_version_with_its_own_pair_passes() {
        assert_output_matches_version("x", "1.0.1", "new", &[("1.0.0", "old"), ("1.0.1", "new")]);
    }
}
