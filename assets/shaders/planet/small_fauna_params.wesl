// Params for the live insect and bird populations. Mirrors `SmallFaunaParams` in
// `src/planet/mod.rs`.
//
// The `small_fauna` field holds, per texel: r = insects, g = birds (density, about 1 = as
// many as the richest habitat feeds), b = insects eaten by birds this step, a = the
// insects' carrying capacity here. One live step is about a month.
//
// Insects grow logistically up to a capacity set by the plant cover (flowers, leaves,
// litter), warmth and moisture; birds eat them with saturating (Holling type II) feeding,
// eat some seed besides, and are limited by nest sites: crowding hurts them less where
// trees and shrubs stand. Both migrate (birds far faster), birds up the gradient of their
// food. Wildfire kills most insects and a few birds.

struct SmallFaunaParams {
    insect_growth: f32,      // insect growth per step at low density
    insect_diffusion: f32,   // insects exchanged with each neighbour per step
    eat_rate: f32,           // insects one unit of birds eats per step when they are plentiful
    eat_half: f32,           // insect density at which birds eat half that
    bird_gain: f32,          // birds gained per unit of food eaten
    seed_food: f32,          // seed eaten per bird per unit of grass cover (insect equivalents)
    bird_death: f32,         // bird losses per step
    bird_crowding: f32,      // extra losses at density 1, divided by (0.25 + nest cover)
    bird_diffusion: f32,
    bird_taxis: f32,         // movement towards insects
    immigration: f32,        // trickle of insects into empty habitat, per unit capacity
    fire_kill_insects: f32,  // fraction of insects a full-intensity fire kills
    fire_kill_birds: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

const BIOME_ICE: f32 = 2.0;

fn habitable(biome: f32) -> bool {
    return biome > BIOME_ICE + 0.5;
}

// How many insects a place can feed: flowering grass and shrubs most, tree canopies some;
// cold and drought cut it back.
fn insect_capacity(plants: vec4<f32>, temperature_c: f32, moisture: f32) -> f32 {
    let food = 0.6 * plants.x + 0.9 * plants.y + 0.5 * plants.z;
    let warm = smoothstep(-8.0, 14.0, temperature_c);
    let wet = 0.35 + 0.65 * smoothstep(0.05, 0.5, moisture);
    return food * warm * wet;
}

// Where birds can nest.
fn nest_cover(plants: vec4<f32>) -> f32 {
    return plants.z + 0.5 * plants.y;
}
