// Live, every step: insects breed on the plant cover, birds eat them, both migrate.
import super::super::sim::common::{SimGlobals, neighbor4};
import super::small_fauna_params::{SmallFaunaParams, habitable, insect_capacity, nest_cover};

@group(0) @binding(0) var<uniform> globals: SimGlobals;
@group(0) @binding(1) var<uniform> params: SmallFaunaParams;
@group(0) @binding(2) var small_fauna: texture_2d_array<f32>;
@group(0) @binding(3) var plants: texture_2d_array<f32>;
@group(0) @binding(4) var fire: texture_2d_array<f32>;
@group(0) @binding(5) var temperature: texture_2d_array<f32>;
@group(0) @binding(6) var moisture: texture_2d_array<f32>;
@group(0) @binding(7) var biome: texture_2d_array<f32>;
@group(0) @binding(8) var small_fauna_out: texture_storage_2d_array<rgba32float, write>;

fn load(t: vec3<u32>) -> vec4<f32> {
    return textureLoad(small_fauna, vec2<i32>(t.xy), i32(t.z), 0);
}

fn is_habitable(t: vec3<u32>) -> bool {
    return habitable(textureLoad(biome, vec2<i32>(t.xy), i32(t.z), 0).r);
}

// Net flow into a cell from a neighbour: diffusion plus upwind movement towards the more
// attractive side (as for the large animals).
fn exchange(here: f32, there: f32, appeal_here: f32, appeal_there: f32, diffusion: f32, taxis: f32) -> f32 {
    let d = appeal_here - appeal_there;
    return diffusion * (there - here) + taxis * (there * max(d, 0.0) - here * max(-d, 0.0));
}

@compute @workgroup_size(8, 8, 1)
fn small_fauna_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let res = globals.resolution;
    if id.x >= res || id.y >= res {
        return;
    }
    let p = vec2<i32>(id.xy);
    let layer = i32(id.z);
    if !is_habitable(id) {
        textureStore(small_fauna_out, p, layer, vec4(0.0));
        return;
    }
    let here = load(id);
    let cover = textureLoad(plants, p, layer, 0);
    let k = insect_capacity(
        cover,
        textureLoad(temperature, p, layer, 0).r,
        textureLoad(moisture, p, layer, 0).r,
    );
    var insects = here.x;
    var birds = here.y;

    // Migration between habitable neighbours; birds follow the insects.
    var di = 0.0;
    var db = 0.0;
    let appeal = insects - 0.3 * birds;
    for (var n = 0u; n < 4u; n++) {
        let t = neighbor4(id, n, res);
        if !is_habitable(t) {
            continue;
        }
        let there = load(t);
        di += params.insect_diffusion * (there.x - insects);
        db += exchange(birds, there.y, appeal, there.x - 0.3 * there.y, params.bird_diffusion, params.bird_taxis);
    }

    // Feeding, breeding and death.
    let eaten = min(params.eat_rate * birds * insects / (insects + params.eat_half), 0.9 * insects);
    let growth = max(params.insect_growth * insects * (1.0 - insects / (k + 0.02)), -0.5 * insects);
    insects += growth - eaten + params.immigration * k;
    let food = eaten + params.seed_food * cover.x * birds;
    birds += params.bird_gain * food
        - params.bird_death * birds
        - params.bird_crowding * birds * birds / (0.25 + nest_cover(cover));
    insects += di;
    birds += db;

    // Wildfire.
    let f = textureLoad(fire, p, layer, 0).r;
    insects *= 1.0 - params.fire_kill_insects * f;
    birds *= 1.0 - params.fire_kill_birds * f;

    textureStore(small_fauna_out, p, layer, vec4(clamp(insects, 0.0, 4.0), clamp(birds, 0.0, 4.0), eaten, k));
}
