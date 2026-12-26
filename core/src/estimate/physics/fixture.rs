//! Test fixtures: the bike as the PyTorch exporters write it
//! (`ml/experiments/export_golden.py`, `export_window.py`).

use super::bike::{Bike, FourBar, Rear};
use super::la::{M3, V3};
use super::objective::{Window, NG};

/// 2 s of the Beacon ride with a jump, as the PyTorch solver saw it and solved it.
pub fn window_doc() -> serde_json::Value {
    serde_json::from_str(include_str!("../../../tests/fixtures/physics_window.json")).unwrap()
}

/// `span` of [`window_doc`]'s samples, without navigation or forces, and its bias prior centres.
pub fn window(doc: &serde_json::Value, span: std::ops::Range<usize>) -> (Window, [f64; NG]) {
    fn cut<T: serde::de::DeserializeOwned>(j: &serde_json::Value, span: &std::ops::Range<usize>) -> Vec<T> {
        let v: Vec<T> = serde_json::from_value(j.clone()).unwrap();
        v.into_iter().skip(span.start).take(span.len()).collect()
    }
    let win = Window {
        rate: doc["rate"].as_f64().unwrap(),
        frame_gyro: cut(&doc["frame_gyro"], &span),
        frame_accel: cut(&doc["frame_accel"], &span),
        fork_gyro: cut(&doc["fork_gyro"], &span),
        fork_accel: cut(&doc["fork_accel"], &span),
        rear_gyro: cut(&doc["rear_gyro"], &span),
        rear_accel: cut(&doc["rear_accel"], &span),
        mask_fork: cut(&doc["mask_fork"], &span),
        mask_rear: cut(&doc["mask_rear"], &span),
        air: Some(cut(&doc["air"], &span)),
        nav: None,
        forces: None,
    };
    let mut centre = [0.0; NG];
    for (i, key) in ["frame_bias", "fork.gyro_bias", "fork.accel_bias", "rear.gyro_bias", "rear.accel_bias"].iter().enumerate() {
        let c = &doc["bias_prior"][key];
        for a in 0..3 {
            centre[3 * i + a] = c.as_f64().unwrap_or_else(|| c[a].as_f64().unwrap());
        }
    }
    (win, centre)
}

fn v3(j: &serde_json::Value) -> V3<f64> {
    let v: Vec<f64> = serde_json::from_value(j.clone()).unwrap();
    V3([v[0], v[1], v[2]])
}

fn m3(j: &serde_json::Value) -> M3<f64> {
    let v: Vec<f64> = serde_json::from_value(j.clone()).unwrap();
    M3([[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]])
}

/// The bike from an exporter's `"bike"` object.
pub fn bike(b: &serde_json::Value) -> Bike<f64> {
    let lk = &b["linkage"];
    let p2 = |k: &str| -> [f64; 2] { serde_json::from_value(lk["side_rel_imu0"][k].clone()).unwrap() };
    Bike {
        up: v3(&b["up"]),
        fwd: v3(&b["forward"]),
        steer_axis: v3(&b["steer_axis"]),
        steer_point: v3(&b["steer_point"]),
        fork_mount: m3(&b["fork_mount"]),
        fork_lever: v3(&b["fork_lever"]),
        bend_len: b["bend_len"].as_f64().unwrap(),
        bush_overlap: b["bush_overlap"].as_f64().unwrap(),
        bend_vs_travel: true,
        rear_mount: m3(&b["rear_mount"]),
        rear_lever: v3(&b["rear_lever"]),
        rear: Rear::FourBar(FourBar {
            main_pivot: p2("main_pivot"),
            horst: p2("horst"),
            ss_rocker: p2("ss_rocker"),
            rocker_frame: p2("rocker_frame"),
            coef: serde_json::from_value(lk["coef"].clone()).unwrap(),
            sign: lk["sign"].as_f64().unwrap(),
        }),
        link_scale: b["link_scale"].as_f64().unwrap(),
        mount_err_fork: v3(&b["mount_err_fork"]),
        mount_err_rear: v3(&b["mount_err_rear"]),
    }
}
