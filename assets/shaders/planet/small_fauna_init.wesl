// Live phase, once: insects at a fraction of what each place can feed, and a few birds.
import super::super::sim::common::{SimGlobals, texel_to_dir, gradient_noise};
import super::small_fauna_params::{SmallFaunaParams, habitable, insect_capacity};

@group(0) @binding(0) var<uniform> globals: SimGlobals;
@group(0) @binding(1) var<uniform> params: SmallFaunaParams;
@group(0) @binding(2) var plants: texture_2d_array<f32>;
@group(0) @binding(3) var temperature: texture_2d_array<f32>;
@group(0) @binding(4) var moisture: texture_2d_array<f32>;
@group(0) @binding(5) var biome: texture_2d_array<f32>;
@group(0) @binding(6) var small_fauna_out: texture_storage_2d_array<rgba32float, write>;

@compute @workgroup_size(8, 8, 1)
fn small_fauna_init(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= globals.resolution || id.y >= globals.resolution {
        return;
    }
    let p = vec2<i32>(id.xy);
    let layer = i32(id.z);
    var out = vec4(0.0);
    if habitable(textureLoad(biome, p, layer, 0).r) {
        let k = insect_capacity(
            textureLoad(plants, p, layer, 0),
            textureLoad(temperature, p, layer, 0).r,
            textureLoad(moisture, p, layer, 0).r,
        );
        let dir = texel_to_dir(id.z, vec2<f32>(id.xy) + 0.5, globals.inv_resolution);
        let patchy = 0.5 + 0.5 * max(gradient_noise(dir * 7.0, globals.seed + 317u), 0.0);
        out = vec4(0.3 * k * patchy, 0.05 * patchy, 0.0, k);
    }
    textureStore(small_fauna_out, p, layer, out);
}
