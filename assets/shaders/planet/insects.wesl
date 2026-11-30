// Insect swarms (see src/planet/insects.rs). The mesh holds every insect of a swarm at
// rest at its home point; here each one is flown along its own path, from the time and
// its seed, turned to face where it is going, and its wings are beaten. Far insects are
// grown to stay about a pixel wide. Lit with Bevy's PBR lighting; fireflies glow.

import bevy_pbr::render::{
    mesh_functions::{get_world_from_local, mesh_position_local_to_world, mesh_normal_local_to_world},
    view_transformations::position_world_to_clip,
    mesh_view_bindings::{view, globals},
    pbr_types::{PbrInput, pbr_input_new},
    pbr_functions as fns,
};
import bevy_core_pipeline::tonemapping::tone_mapping;
import bevy_pbr::render::mesh_types::MESH_FLAGS_SHADOW_RECEIVER_BIT;
import super::haze::with_haze;

// x: firefly glow luminance (cd/m²), y: minimum angular size (radians).
@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> params: vec4<f32>;

const GNAT: u32 = 0u;
const BUTTERFLY: u32 = 1u;
const FIREFLY: u32 = 2u;
const DRAGONFLY: u32 = 3u;
const BEETLE: u32 = 4u;
const TAU: f32 = 6.2831853;

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // Home in the swarm (xyz) and seed (w).
    @location(2) home: vec4<f32>,
    // Kind, part (0 body, 1 right wing, 2 left wing, 3 glowing tail), size (m), roam (m).
    @location(3) code: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) kind: u32,
    @location(3) @interpolate(flat) part: u32,
    @location(4) seed: f32,
    @location(5) glow: f32,
};

fn hash3(n: f32) -> vec3<f32> {
    return fract(sin(vec3(n, n + 1.7, n + 3.1) * vec3(127.1, 311.7, 74.7)) * 43758.5453) - 0.5;
}

// Where an insect is at time `t`, relative to its home, in the swarm frame (y up).
fn path(kind: u32, s: f32, roam: f32, t: f32) -> vec3<f32> {
    switch kind {
        case 0u: {
            // Gnats dance in a tight cloud, jittering.
            let slow = vec3(sin(t * 1.3 + s * 40.0), 0.6 * sin(t * 1.9 + s * 17.0), cos(t * 1.1 + s * 29.0));
            let fast = vec3(sin(t * 11.0 + s * 91.0), sin(t * 13.0 + s * 57.0), sin(t * 9.0 + s * 33.0));
            return slow * roam + fast * 0.04;
        }
        case 1u: {
            // Butterflies wander in loose loops, bobbing with each wingbeat.
            let a = t * 0.3 + s * 50.0;
            let x = sin(a) + 0.4 * sin(a * 2.3 + 1.0);
            let z = cos(a * 0.8) + 0.4 * cos(a * 1.9 + 2.0);
            let y = 0.25 * sin(t * 0.9 + s * 9.0) + 0.06 * abs(sin(t * 25.0 + s * 5.0));
            return vec3(x * roam * 0.7, y, z * roam * 0.7);
        }
        case 2u: {
            // Fireflies drift slowly.
            return vec3(sin(t * 0.21 + s * 31.0), 0.4 * sin(t * 0.33 + s * 13.0), cos(t * 0.17 + s * 7.0)) * roam;
        }
        case 3u: {
            // Dragonflies hover, then dart to the next spot.
            let u = t * 0.35 + s * 10.0;
            let k = floor(u);
            let f = smoothstep(0.8, 1.0, fract(u));
            let a = hash3(k + s * 97.0) * vec3(2.0, 0.5, 2.0);
            let b = hash3(k + 1.0 + s * 97.0) * vec3(2.0, 0.5, 2.0);
            let hover = vec3(sin(t * 3.0 + s), sin(t * 4.1 + s * 3.0), cos(t * 2.7)) * 0.03;
            return mix(a, b, f) * roam + hover;
        }
        default: {
            // Beetles crawl round in slow circles on the ground.
            let r = roam * (0.4 + 0.6 * fract(s * 13.7));
            let a = t * 0.04 / r + s * TAU;
            return vec3(cos(a) * r, 0.0, sin(a) * r);
        }
    }
}

// Wing raise (radians) at time `t`.
fn flap(kind: u32, s: f32, t: f32) -> f32 {
    switch kind {
        case 0u: { return 0.6 * sin(t * 140.0 + s * 50.0); }
        case 1u: { return 0.3 + 0.95 * sin(t * TAU * 6.0 + s * 20.0); }
        case 2u: { return 0.3 + 0.5 * sin(t * TAU * 10.0 + s * 20.0); }
        case 3u: { return 0.35 * sin(t * TAU * 22.0 + s * 20.0); }
        default: { return 0.0; }
    }
}

@vertex
fn vertex(in: Vertex) -> VertexOutput {
    let kind = u32(in.code.x);
    let part = u32(in.code.y);
    let size = in.code.z;
    let roam = in.code.w;
    let s = in.home.w;
    let t = globals.time;

    let here = in.home.xyz + path(kind, s, roam, t);
    let ahead = in.home.xyz + path(kind, s, roam, t + 0.05);
    var forward = ahead - here;
    if dot(forward, forward) < 1e-10 {
        forward = vec3(0.0, 0.0, -1.0);
    }
    forward = normalize(forward);
    if kind == BEETLE {
        forward = normalize(vec3(forward.x, 0.0, forward.z) + vec3(0.0, 0.0, 1e-4));
    }
    var right = cross(forward, vec3(0.0, 1.0, 0.0));
    if dot(right, right) < 1e-6 {
        right = vec3(1.0, 0.0, 0.0);
    }
    right = normalize(right);
    let up = cross(right, forward);

    // Beat the wings about the body axis.
    var p = in.position;
    var n = in.normal;
    if part == 1u || part == 2u {
        let a = flap(kind, s, t) * select(-1.0, 1.0, part == 1u);
        let c = cos(a);
        let sn = sin(a);
        p = vec3(p.x * c - p.y * sn, p.x * sn + p.y * c, p.z);
        n = vec3(n.x * c - n.y * sn, n.x * sn + n.y * c, n.z);
    }

    let world_from_local = get_world_from_local(in.instance_index);
    let centre = mesh_position_local_to_world(world_from_local, vec4(here, 1.0)).xyz;
    // The camera is at the origin (floating origin): keep far insects about a pixel wide.
    // Fireflies' lights are drawn larger, as the glow around them.
    let min_angle = params.y * select(1.0, 3.5, kind == FIREFLY);
    let scale = max(size, length(centre) * min_angle);
    let offset = (right * p.x + up * p.y - forward * p.z) * scale;
    let world = mesh_position_local_to_world(world_from_local, vec4(here + offset, 1.0));
    var out: VertexOutput;
    out.clip_position = position_world_to_clip(world.xyz);
    out.world_position = world;
    out.world_normal = mesh_normal_local_to_world(right * n.x + up * n.y - forward * n.z, in.instance_index);
    out.kind = kind;
    out.part = part;
    out.seed = s;
    // Fireflies flash now and then, each to its own rhythm.
    out.glow = 0.08 + pow(max(sin(t * (0.8 + 0.6 * fract(s * 7.3)) + s * 40.0), 0.0), 6.0);
    return out;
}

// Albedo, roughness and metallic of a part.
fn surface(kind: u32, part: u32, s: f32) -> vec4<f32> {
    let wing = part == 1u || part == 2u;
    switch kind {
        case 1u: {
            if !wing {
                return vec4(0.05, 0.04, 0.03, 0.8);
            }
            // A few wing colours: orange, white, blue, yellow.
            let k = u32(fract(s * 7.13) * 4.0);
            var c = vec3(0.9, 0.42, 0.06);
            if k == 1u { c = vec3(0.85, 0.85, 0.8); }
            if k == 2u { c = vec3(0.12, 0.3, 0.85); }
            if k == 3u { c = vec3(0.9, 0.78, 0.15); }
            return vec4(c, 0.7);
        }
        case 2u: {
            if part == 3u {
                return vec4(0.55, 0.6, 0.25, 0.6);
            }
            return vec4(0.08, 0.06, 0.04, 0.6);
        }
        case 3u: {
            if wing {
                return vec4(0.7, 0.75, 0.8, 0.25);
            }
            return vec4(0.05, 0.35, 0.32, 0.3);
        }
        case 4u: {
            return vec4(0.03, 0.06, 0.04, 0.3);
        }
        default: {
            if wing {
                return vec4(0.35, 0.35, 0.38, 0.5);
            }
            return vec4(0.04, 0.04, 0.04, 0.8);
        }
    }
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.world_normal);
    if !front {
        n = -n;
    }
    let m = surface(in.kind, in.part, in.seed);
    var pbr: PbrInput = pbr_input_new();
    pbr.material.base_color = vec4(m.rgb, 1.0);
    pbr.material.perceptual_roughness = m.a;
    pbr.material.reflectance = vec3(0.4);
    pbr.material.metallic = select(0.0, 0.4, in.kind == BEETLE || (in.kind == DRAGONFLY && in.part == 0u));
    if in.kind == FIREFLY && in.part == 3u {
        // Emissive in cd/m², scaled by the camera's exposure (alpha 1).
        pbr.material.emissive = vec4(vec3(0.55, 1.0, 0.15) * params.x * in.glow, 1.0);
    }
    pbr.flags = MESH_FLAGS_SHADOW_RECEIVER_BIT;
    pbr.frag_coord = in.clip_position;
    pbr.world_position = in.world_position;
    pbr.world_normal = n;
    pbr.N = n;
    pbr.is_orthographic = view.clip_from_view[3].w == 1.0;
    pbr.V = fns::calculate_view(in.world_position, pbr.is_orthographic);
    let lit = with_haze(fns::apply_pbr_lighting(pbr), in.world_position.xyz, in.clip_position.xy);
    return tone_mapping(lit, view.color_grading);
}
