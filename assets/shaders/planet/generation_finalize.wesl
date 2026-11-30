// Runs once after the last generation step: settles leftover sediment into the terrain and
// derives the static temperature and biome maps the live simulation and renderer use.
// Temperature follows the sunlight each texel receives over a year (latitude, axial tilt,
// and the texel's own slope and aspect), corrected for height by the lapse rate.
import super::super::sim::common::{SimGlobals, texel_to_dir, neighbor4};
import super::env_params::{
    EnvParams, precipitation, annual_insolation, surface_temperature, BIOME_OCEAN, BIOME_LAKE, BIOME_ICE, BIOME_TUNDRA, BIOME_DESERT,
    BIOME_BOREAL_FOREST, BIOME_GRASSLAND, BIOME_TEMPERATE_FOREST, BIOME_SHRUBLAND,
    BIOME_TROPICAL_FOREST, BIOME_SAVANNA,
};

@group(0) @binding(0) var<uniform> globals: SimGlobals;
@group(0) @binding(1) var<uniform> params: EnvParams;
@group(0) @binding(2) var height: texture_2d_array<f32>;
@group(0) @binding(3) var sediment: texture_2d_array<f32>;
@group(0) @binding(4) var water: texture_2d_array<f32>;
@group(0) @binding(5) var moisture: texture_2d_array<f32>;
@group(0) @binding(6) var height_out: texture_storage_2d_array<r32float, write>;
@group(0) @binding(7) var temperature_out: texture_storage_2d_array<r32float, write>;
@group(0) @binding(8) var biome_out: texture_storage_2d_array<r32float, write>;

fn classify(h: f32, w: f32, t: f32, p: f32) -> f32 {
    if h < 0.0 { return BIOME_OCEAN; }
    if w > params.lake_depth_m { return BIOME_LAKE; }
    if t < -8.0 { return BIOME_ICE; }
    if t < 2.0 { return BIOME_TUNDRA; }
    if p < 0.12 { return BIOME_DESERT; }
    if t < 10.0 {
        return select(BIOME_GRASSLAND, BIOME_BOREAL_FOREST, p >= 0.35);
    }
    if t < 20.0 {
        if p >= 0.45 { return BIOME_TEMPERATE_FOREST; }
        return select(BIOME_SHRUBLAND, BIOME_GRASSLAND, p >= 0.22);
    }
    if p >= 0.6 { return BIOME_TROPICAL_FOREST; }
    return select(BIOME_DESERT, BIOME_SAVANNA, p >= 0.25);
}

// Terrain surface height (with settled sediment, above sea level) at a texel.
fn land_height(t: vec3<u32>) -> f32 {
    let p = vec2<i32>(t.xy);
    let layer = i32(t.z);
    return max(textureLoad(height, p, layer, 0).r + textureLoad(sediment, p, layer, 0).r, 0.0);
}

// Outward surface normal at a texel, from its four neighbours' positions.
fn land_normal(id: vec3<u32>, dir: vec3<f32>) -> vec3<f32> {
    var pos: array<vec3<f32>, 4>;
    for (var k = 0u; k < 4u; k++) {
        let t = neighbor4(id, k, globals.resolution);
        let d = texel_to_dir(t.z, vec2<f32>(t.xy) + 0.5, globals.inv_resolution);
        pos[k] = d * (params.planet_radius_m + land_height(t));
    }
    // Neighbours come in opposite pairs (k, k ^ 1): two chords across the texel.
    var n = normalize(cross(pos[1] - pos[0], pos[3] - pos[2]));
    if dot(n, dir) < 0.0 {
        n = -n;
    }
    return n;
}

@compute @workgroup_size(8, 8, 1)
fn generation_finalize(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= globals.resolution || id.y >= globals.resolution {
        return;
    }
    let p = vec2<i32>(id.xy);
    let layer = i32(id.z);
    // Whatever the water still carries settles where it is.
    let h = textureLoad(height, p, layer, 0).r + textureLoad(sediment, p, layer, 0).r;
    let w = textureLoad(water, p, layer, 0).r;

    let dir = texel_to_dir(id.z, vec2<f32>(id.xy) + 0.5, globals.inv_resolution);
    // Sunlight on level ground at this latitude, and on the texel's actual slope. Water
    // surfaces are level whatever the bed below them does.
    let q_level = annual_insolation(dir.y, params.axial_tilt_deg, params.solar_constant_w_m2);
    var q = q_level;
    if h >= 0.0 && w <= params.lake_depth_m {
        let n = land_normal(id, dir);
        let q_slope = annual_insolation(n.y, params.axial_tilt_deg, params.solar_constant_w_m2);
        q += params.aspect_weight * (q_slope - q_level);
    }
    let temp = surface_temperature(q, params) - params.lapse_rate_c_per_m * max(h, 0.0);

    let precip = precipitation(textureLoad(moisture, p, layer, 0).r, dir, params.subtropic_dryness);

    textureStore(height_out, p, layer, vec4(h, 0.0, 0.0, 0.0));
    textureStore(temperature_out, p, layer, vec4(temp, 0.0, 0.0, 0.0));
    textureStore(biome_out, p, layer, vec4(classify(h, w, temp, precip), 0.0, 0.0, 0.0));
}
