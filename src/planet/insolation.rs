//! Sunlight and temperature: how much solar energy a spot receives over a year, and the
//! temperature that energy settles to. Mirrors `shaders/planet/env_params.wesl`, which bakes
//! the `temperature` field with the same formulas; keep the two in step.
//!
//! There are no seasons: the baked temperature is the annual mean. The planet's spin axis is
//! +Y, tilted by [`EnvParams::axial_tilt_deg`] against its (circular) orbit. Over a year the
//! sun's declination sweeps ±tilt, and each day it circles the axis, so a surface's mean
//! sunlight depends only on how its normal leans along the axis ("equivalent latitude"):
//! level ground at its latitude, slopes facing the equator see more sun, slopes facing the
//! pole less. East and west facing only shift the cycle within a day.
//!
//! Temperature is an energy balance in the style of Budyko (1969): absorbed sunlight
//! `q (1 - albedo)` is balanced by thermal radiation and by heat carried to or from the rest
//! of the planet, both linear in temperature. So more energy is warmer and less is colder.
//! Snow and ice reflect more light, which makes the cold places colder still.

use super::EnvParams;
use std::f64::consts::PI;

/// Mean sunlight (W/m², averaged over a day) on level ground at latitude asin(`sin_lat`)
/// when the sun's declination is asin(`sin_decl`), with polar day and polar night.
pub fn daily_insolation(sin_lat: f64, sin_decl: f64, solar_constant: f64) -> f64 {
    let cos_lat = (1.0 - sin_lat * sin_lat).max(0.0).sqrt();
    let cos_decl = (1.0 - sin_decl * sin_decl).max(0.0).sqrt();
    let x = -sin_lat * sin_decl;
    let y = cos_lat * cos_decl;
    // Hour angle of sunset: 0 in polar night, PI in polar day.
    let h0 = if x <= -y {
        PI
    } else if x < y {
        (x / y).clamp(-1.0, 1.0).acos()
    } else {
        0.0
    };
    solar_constant / PI * (h0 * sin_lat * sin_decl + y * h0.sin())
}

/// Annual-mean sunlight (W/m²) on a surface whose unit normal has `sin_lat` as its
/// component along the spin axis.
pub fn annual_insolation(sin_lat: f64, axial_tilt_deg: f64, solar_constant: f64) -> f64 {
    let sin_tilt = axial_tilt_deg.to_radians().sin();
    let n = 48;
    (0..n)
        .map(|i| {
            let longitude = 2.0 * PI * (i as f64 + 0.5) / n as f64;
            daily_insolation(sin_lat, sin_tilt * longitude.sin(), solar_constant)
        })
        .sum::<f64>()
        / n as f64
}

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Share of sunlight reflected at temperature `t` (°C).
pub fn albedo(t: f64, env: &EnvParams) -> f64 {
    let (ice, warm) = (env.ice_albedo as f64, env.warm_albedo as f64);
    ice + (warm - ice) * smoothstep(env.ice_full_c as f64, env.ice_free_c as f64, t)
}

/// Sea-level temperature (°C) for annual-mean sunlight `q` (W/m²). Albedo depends on the
/// answer, so several temperatures can balance; this takes the warmest (the planet as it
/// is, not a snowball).
pub fn surface_temperature(q: f64, env: &EnvParams) -> f64 {
    let mean_absorbed = 0.25 * env.solar_constant_w_m2 as f64 * (1.0 - env.warm_albedo as f64);
    let balance = |t: f64| {
        env.mean_temp_c as f64
            + env.temp_per_w_m2 as f64 * (q * (1.0 - albedo(t, env)) - mean_absorbed)
            - t
    };
    let mut hi = 60.0;
    for _ in 0..160 {
        if balance(hi - 1.0) >= 0.0 {
            break;
        }
        hi -= 1.0;
    }
    let mut lo = hi - 1.0;
    for _ in 0..20 {
        let t = 0.5 * (lo + hi);
        if balance(t) < 0.0 {
            hi = t;
        } else {
            lo = t;
        }
    }
    0.5 * (lo + hi)
}

/// Sea-level temperature (°C) of level ground at latitude asin(`sin_lat`).
pub fn level_temperature(sin_lat: f64, env: &EnvParams) -> f64 {
    let q = annual_insolation(
        sin_lat,
        env.axial_tilt_deg as f64,
        env.solar_constant_w_m2 as f64,
    );
    surface_temperature(q, env)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lat(deg: f64) -> f64 {
        deg.to_radians().sin()
    }

    #[test]
    fn earth_insolation_matches_known_values() {
        let s = 1361.0;
        // Annual means for Earth: ~416 W/m² at the equator, ~172 W/m² at the poles.
        assert!((annual_insolation(0.0, 23.44, s) - 415.5).abs() < 1.0);
        assert!((annual_insolation(1.0, 23.44, s) - 172.5).abs() < 1.0);
        // Equinox at the equator: S / pi.
        assert!((daily_insolation(0.0, 0.0, s) - s / PI).abs() < 1e-9);
        // Polar night and polar day.
        assert_eq!(daily_insolation(1.0, -0.3, s), 0.0);
        assert!((daily_insolation(1.0, 0.3, s) - s * 0.3).abs() < 1e-6);
    }

    #[test]
    fn whole_planet_gets_a_quarter_of_the_solar_constant() {
        // A sphere intercepts S * pi r² and has area 4 pi r². Uniform in sin(latitude) is
        // uniform in area.
        let n = 2000;
        let mean = (0..n)
            .map(|i| annual_insolation(-1.0 + 2.0 * (i as f64 + 0.5) / n as f64, 23.44, 1361.0))
            .sum::<f64>()
            / n as f64;
        assert!((mean - 1361.0 / 4.0).abs() < 1.0, "{mean}");
    }

    #[test]
    fn earth_temperatures_are_earth_like() {
        let env = EnvParams::default();
        let t = |deg| level_temperature(lat(deg), &env);
        assert!((t(0.0) - 28.0).abs() < 1.5, "equator {}", t(0.0));
        assert!((t(45.0) - 11.0).abs() < 2.0, "45° {}", t(45.0));
        assert!((t(60.0) - 0.0).abs() < 2.0, "60° {}", t(60.0));
        assert!((t(90.0) + 26.0).abs() < 3.0, "pole {}", t(90.0));
        assert!(
            (t(-30.0) - t(30.0)).abs() < 1e-9,
            "hemispheres are symmetric"
        );
    }

    #[test]
    fn more_sunlight_is_always_warmer() {
        let env = EnvParams::default();
        let mut last = f64::NEG_INFINITY;
        for q in (0..=500).step_by(5) {
            let t = surface_temperature(q as f64, &env);
            assert!(t >= last, "{q} W/m² gives {t} after {last}");
            last = t;
        }
        // Poleward on Earth, both sunlight and temperature fall.
        let mut last = f64::INFINITY;
        for deg in (0..=90).step_by(5) {
            let t = level_temperature(lat(deg as f64), &env);
            assert!(t <= last + 1e-9, "{deg}°: {t} after {last}");
            last = t;
        }
    }

    #[test]
    fn slopes_facing_the_equator_get_more_sun() {
        let env = EnvParams::default();
        let (tilt, s) = (env.axial_tilt_deg as f64, env.solar_constant_w_m2 as f64);
        // At 45° N a 20° slope facing south leans its normal towards the equator.
        let level = annual_insolation(lat(45.0), tilt, s);
        let sunny = annual_insolation(lat(25.0), tilt, s);
        let shady = annual_insolation(lat(65.0), tilt, s);
        assert!(sunny > level + 30.0 && shady < level - 30.0);
    }

    #[test]
    fn axial_tilt_moves_the_energy() {
        let s = 1361.0;
        // No tilt: the poles get no sun at all. Tipped on its side: the poles get more than
        // the equator.
        assert!(annual_insolation(1.0, 0.0, s) < 1e-6);
        assert!(annual_insolation(1.0, 90.0, s) > annual_insolation(0.0, 90.0, s));
        let env = EnvParams {
            axial_tilt_deg: 90.0,
            ..EnvParams::default()
        };
        assert!(level_temperature(1.0, &env) > level_temperature(0.0, &env));
    }

    #[test]
    fn terrain_shader_mirrors_the_sun_and_aspect() {
        // planet_material.wesl corrects the baked temperature per pixel for the local slope
        // with constants copied from `EnvParams`.
        let src = include_str!("../../assets/shaders/planet/planet_material.wesl");
        let constant = |name: &str| -> f64 {
            let line = src
                .lines()
                .find(|l| l.starts_with(&format!("const {name}: f32 = ")))
                .unwrap_or_else(|| panic!("{name} missing"));
            line.split('=')
                .nth(1)
                .unwrap()
                .trim()
                .trim_end_matches(';')
                .parse()
                .unwrap()
        };
        let env = EnvParams::default();
        let aspect = env.temp_per_w_m2 * (1.0 - env.warm_albedo) * env.aspect_weight;
        assert!((constant("ASPECT_C_PER_W_M2") - aspect as f64).abs() < 1e-4);
        assert_eq!(
            constant("SOLAR_CONSTANT_W_M2"),
            env.solar_constant_w_m2 as f64
        );
        assert!((constant("AXIAL_TILT_DEG") - env.axial_tilt_deg as f64).abs() < 1e-6);
        assert!((constant("LAPSE_RATE_C_PER_M") - env.lapse_rate_c_per_m as f64).abs() < 1e-9);
    }
}
