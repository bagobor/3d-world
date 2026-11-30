// Params for the static environment maps derived during generation. Mirrors `EnvParams` in
// `src/planet/mod.rs`. There is no climate simulation: these maps are computed once and
// never change at runtime. Temperature comes from the sunlight each spot receives over a
// year (see `surface_temperature`), mirrored on the CPU in `src/planet/insolation.rs`.

struct EnvParams {
    planet_radius_m: f32,
    moisture_length_m: f32,   // e-folding distance of moisture inland from its sources
    barrier_height_m: f32,    // climbing this much divides moisture by e (rain shadows)
    lake_depth_m: f32,        // standing water deeper than this is a lake
    river_discharge: f32,     // discharge at which a river becomes a moisture source
    solar_constant_w_m2: f32, // sunlight at the top of the atmosphere, facing the sun
    axial_tilt_deg: f32,      // obliquity: the spin axis (+Y) against the orbit's normal
    lapse_rate_c_per_m: f32,
    subtropic_dryness: f32,   // 0..1: how much drier the ~27° latitude belt is
    warm_albedo: f32,         // reflected share of sunlight on open land and sea
    ice_albedo: f32,          // ... on snow and ice
    temp_per_w_m2: f32,       // °C per W/m² of absorbed sunlight (1 / (radiation + transport))
    mean_temp_c: f32,         // temperature where a warm surface gets the planet-mean sunlight
    aspect_weight: f32,       // 0..1: share of a slope's extra (or missing) sun the air feels
    ice_full_c: f32,          // at or below this, ground is fully snow-covered (ice albedo)
    ice_free_c: f32,          // at or above this, no snow (warm albedo)
}

// Biome classes written to the `biome` field (as f32). Keep in sync with `Biome` in Rust.
const BIOME_OCEAN: f32 = 0.0;
const BIOME_LAKE: f32 = 1.0;
const BIOME_ICE: f32 = 2.0;
const BIOME_TUNDRA: f32 = 3.0;
const BIOME_DESERT: f32 = 4.0;
const BIOME_BOREAL_FOREST: f32 = 5.0;
const BIOME_GRASSLAND: f32 = 6.0;
const BIOME_TEMPERATE_FOREST: f32 = 7.0;
const BIOME_SHRUBLAND: f32 = 8.0;
const BIOME_TROPICAL_FOREST: f32 = 9.0;
const BIOME_SAVANNA: f32 = 10.0;
const BIOME_COUNT: u32 = 11u;

// Precipitation proxy (0..1) for a surface direction: moisture, drier in the subtropical
// high-pressure belt around 27° latitude.
fn precipitation(moisture: f32, dir: vec3<f32>, subtropic_dryness: f32) -> f32 {
    let lat_deg = abs(asin(clamp(dir.y, -1.0, 1.0))) * 57.29578;
    let belt = exp(-pow((lat_deg - 27.0) / 9.0, 2.0));
    return moisture * (1.0 - subtropic_dryness * belt);
}

// ---------------------------------------------------------------------------------------
// Sunlight and temperature. Mirrors `src/planet/insolation.rs`; keep the two in step.

const PI: f32 = 3.14159265358979;

// Mean sunlight (W/m², averaged over a day) on a level surface at latitude asin(sin_lat)
// when the sun's declination is asin(sin_decl): the standard daily-insolation formula,
// with polar day and polar night.
fn daily_insolation(sin_lat: f32, sin_decl: f32, solar_constant: f32) -> f32 {
    let cos_lat = sqrt(max(1.0 - sin_lat * sin_lat, 0.0));
    let cos_decl = sqrt(max(1.0 - sin_decl * sin_decl, 0.0));
    let x = -sin_lat * sin_decl;
    let y = cos_lat * cos_decl;
    // Hour angle of sunset: 0 in polar night, PI in polar day.
    var h0 = 0.0;
    if x <= -y {
        h0 = PI;
    } else if x < y {
        h0 = acos(clamp(x / y, -1.0, 1.0));
    }
    return solar_constant / PI * (h0 * sin_lat * sin_decl + y * sin(h0));
}

// Mean sunlight over a whole (circular) orbit on a surface whose normal has `sin_lat` as
// its component along the spin axis. A tilted surface sees the same daily cycle as level
// ground at that "equivalent latitude"; its east-west facing only shifts the cycle within
// the day, which a daily mean doesn't see. So slope and aspect enter through the normal.
fn annual_insolation(sin_lat: f32, axial_tilt_deg: f32, solar_constant: f32) -> f32 {
    let sin_tilt = sin(radians(axial_tilt_deg));
    let n = 48u;
    var sum = 0.0;
    for (var i = 0u; i < n; i++) {
        // Even steps of the sun's ecliptic longitude.
        let longitude = 2.0 * PI * (f32(i) + 0.5) / f32(n);
        sum += daily_insolation(sin_lat, sin_tilt * sin(longitude), solar_constant);
    }
    return sum / f32(n);
}

// Share of sunlight reflected at temperature `t`: snow and ice reflect much more, which
// makes cold places colder still (ice-albedo feedback).
fn albedo(t: f32, params: EnvParams) -> f32 {
    return mix(params.ice_albedo, params.warm_albedo, smoothstep(params.ice_full_c, params.ice_free_c, t));
}

// Sea-level temperature (°C) for annual-mean sunlight `q` (W/m²): an energy balance in the
// style of Budyko, where absorbed sunlight q (1 - albedo) is balanced by thermal radiation
// and by heat carried to (or from) the rest of the planet, both linear in temperature. More
// energy is warmer, less is colder. Albedo depends on the answer, so this takes the warmest
// temperature that balances (scan down, then bisect): the planet as it is, not a snowball.
fn surface_temperature(q: f32, params: EnvParams) -> f32 {
    let mean_absorbed = 0.25 * params.solar_constant_w_m2 * (1.0 - params.warm_albedo);
    var hi = 60.0;
    for (var i = 0; i < 160; i++) {
        let t = hi - 1.0;
        let balance = params.mean_temp_c + params.temp_per_w_m2 * (q * (1.0 - albedo(t, params)) - mean_absorbed) - t;
        if balance >= 0.0 {
            break;
        }
        hi = t;
    }
    var lo = hi - 1.0;
    for (var i = 0; i < 20; i++) {
        let t = 0.5 * (lo + hi);
        let balance = params.mean_temp_c + params.temp_per_w_m2 * (q * (1.0 - albedo(t, params)) - mean_absorbed) - t;
        if balance < 0.0 {
            hi = t;
        } else {
            lo = t;
        }
    }
    return 0.5 * (lo + hi);
}
