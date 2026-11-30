//! Birds near the camera, drawn from the live bird population field.
//!
//! The simulation tracks birds as a planet-wide density (the `small_fauna` field, where
//! they feed on insects and nest in trees). Around the camera, each cell of a fixed
//! quadtree level gets flocks in proportion to the local bird density and to what grows
//! there, deterministically per cell:
//!
//! - **Songbirds**: small flocks where shrubs and trees grow. They flit low over the land in
//!   bounding flight (a burst of wingbeats, then wings folded), land to forage, hop about,
//!   and take off again when their time is up, when the camera comes close or when a raptor
//!   passes over.
//! - **Flockers**: large flocks over open grassland that swirl around their home in a
//!   murmuration and now and then settle on the ground.
//! - **Raptors**: single birds soaring high in wide circles on fixed wings, drifting from
//!   thermal to thermal.
//!
//! Flocks fly with boids rules (separation, alignment, cohesion) plus steering towards
//! their goal and a preferred height above the ground, all on the CPU in planet-centred
//! f64 coordinates. Each bird is three entities (body, two wings) sharing a few meshes and
//! one material per kind, so Bevy draws them instanced. Far birds are drawn at least
//! [`MIN_ANGULAR_SIZE`] across so distant flocks don't shimmer away to nothing, and their
//! wings are not animated beyond [`ANIMATE_RADIUS_M`].

use bevy::{
    math::DVec3, platform::collections::HashSet, prelude::*, render::render_resource::Face,
};
use std::f64::consts::{PI, TAU};

use super::{
    camera::{PlanetAnchor, PlanetCamera},
    fauna::{Fauna, cells_near_at, frame, rand},
    lod::{NodeId, TerrainLod},
    surface::PlanetSurface,
    vegetation::Vegetation,
};

/// Quadtree level of spawn cells (~600 m).
const CELL_LEVEL: u8 = 14;
/// Cells within this distance of the camera are populated...
const SPAWN_RADIUS_M: f64 = 1_600.0;
/// ...and dropped beyond this one.
const DESPAWN_RADIUS_M: f64 = 2_300.0;
/// Birds are placed only while the camera is at most this high above the ground.
const MAX_CAMERA_HEIGHT_M: f64 = 4_000.0;
/// Each bird is drawn at least this many radians across (about 1.5 pixels at 1080p).
const MIN_ANGULAR_SIZE: f64 = 0.0025;
/// Wings beyond this distance are left as they are.
const ANIMATE_RADIUS_M: f64 = 700.0;
/// At most this many birds at once.
const MAX_BIRDS: usize = 2_000;
const GRAVITY: f64 = 9.81;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BirdKind {
    Songbird,
    Flocker,
    Raptor,
}

impl BirdKind {
    const ALL: [BirdKind; 3] = [BirdKind::Songbird, BirdKind::Flocker, BirdKind::Raptor];

    fn cruise_speed(self) -> f64 {
        match self {
            BirdKind::Songbird => 8.0,
            BirdKind::Flocker => 13.0,
            BirdKind::Raptor => 11.0,
        }
    }

    fn min_speed(self) -> f64 {
        self.cruise_speed() * 0.55
    }

    fn max_speed(self) -> f64 {
        self.cruise_speed() * 1.6
    }

    /// Wingspan, metres.
    fn span_m(self) -> f64 {
        match self {
            BirdKind::Songbird => 0.26,
            BirdKind::Flocker => 0.38,
            BirdKind::Raptor => 1.5,
        }
    }

    /// Wingbeats per second.
    fn flap_hz(self) -> f64 {
        match self {
            BirdKind::Songbird => 11.0,
            BirdKind::Flocker => 8.0,
            BirdKind::Raptor => 2.5,
        }
    }

    /// Preferred height above the ground in flight.
    fn altitude_m(self, rng: &mut u64) -> f64 {
        match self {
            BirdKind::Songbird => 6.0 + 14.0 * rand(rng),
            BirdKind::Flocker => 30.0 + 60.0 * rand(rng),
            BirdKind::Raptor => 90.0 + 130.0 * rand(rng),
        }
    }

    /// Boids: neighbours within this distance count...
    fn sight_m(self) -> f64 {
        match self {
            BirdKind::Songbird => 5.0,
            BirdKind::Flocker => 7.0,
            BirdKind::Raptor => 0.0,
        }
    }

    /// ...and those within this one are too close.
    fn personal_space_m(self) -> f64 {
        match self {
            BirdKind::Songbird => 0.9,
            BirdKind::Flocker => 1.3,
            BirdKind::Raptor => 0.0,
        }
    }

    /// Seconds in the air before looking for a place to land, and on the ground.
    fn flight_and_rest_s(self, rng: &mut u64) -> (f64, f64) {
        match self {
            BirdKind::Songbird => (12.0 + 25.0 * rand(rng), 8.0 + 20.0 * rand(rng)),
            BirdKind::Flocker => (60.0 + 90.0 * rand(rng), 15.0 + 25.0 * rand(rng)),
            BirdKind::Raptor => (f64::INFINITY, 0.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum FlockState {
    /// In the air, for this many more seconds.
    Flying(f64),
    /// Coming down on `Flock::spot`; seconds spent so far.
    Landing(f64),
    /// On the ground, for this many more seconds.
    Grounded(f64),
}

struct Bird {
    /// Planet-centred position, metres.
    pos: DVec3,
    vel: DVec3,
    /// Unit tangent the bird faces (follows the velocity in flight).
    facing: DVec3,
    grounded: bool,
    /// Where this bird lands, relative to the flock's landing spot (tangent, metres).
    landing_offset: DVec3,
    /// Wingbeat phase, radians.
    flap: f64,
    /// 0..1: how hard the wings beat (0 = gliding or folded).
    effort: f64,
    /// Roll into turns, radians.
    bank: f64,
    /// Seconds until the next hop or peck on the ground; a hop in progress (seconds left).
    hop_timer: f64,
    hop: f64,
    size: f32,
    entity: Entity,
    wings: [Entity; 2],
    rng: u64,
}

struct Flock {
    kind: BirdKind,
    cell: NodeId,
    /// Unit direction the flock keeps returning to.
    home: DVec3,
    /// Unit direction the flock is heading for.
    waypoint: DVec3,
    /// Where the flock lands (unit direction).
    spot: DVec3,
    altitude_m: f64,
    state: FlockState,
    /// Murmuration swirl angle, or a raptor's angle around its circle.
    swirl: f64,
    /// Turning direction (±1).
    spin: f64,
    /// Raptor circle radius, metres.
    circle_m: f64,
    birds: Vec<Bird>,
    rng: u64,
}

impl Flock {
    fn centre(&self) -> DVec3 {
        let sum: DVec3 = self.birds.iter().map(|b| b.pos).sum();
        sum / self.birds.len().max(1) as f64
    }
}

/// Meshes and materials shared by all birds of a kind.
struct KindAssets {
    body: Handle<Mesh>,
    /// Right and left wing, hinged at the origin.
    wings: [Handle<Mesh>; 2],
    material: Handle<StandardMaterial>,
    wing_material: Handle<StandardMaterial>,
    /// Right wing hinge on the body (the left one is mirrored).
    hinge: Vec3,
}

#[derive(Resource, Default)]
pub struct Birds {
    assets: Vec<KindAssets>,
    cells: HashSet<NodeId>,
    flocks: Vec<Flock>,
    /// The bird densities had arrived and every cell the camera wants is populated.
    settled: bool,
}

impl Birds {
    pub fn ready(&self) -> bool {
        self.settled
    }

    pub fn count(&self, kind: BirdKind) -> usize {
        self.flocks
            .iter()
            .filter(|f| f.kind == kind)
            .map(|f| f.birds.len())
            .sum()
    }

    pub fn flocks(&self) -> usize {
        self.flocks.len()
    }

    /// Centre (planet-centred metres) of the flock in the air, of at least `min_birds`,
    /// nearest to `position`.
    pub fn nearest_flock(&self, position: DVec3, min_birds: usize) -> Option<DVec3> {
        self.flocks
            .iter()
            .filter(|f| f.birds.len() >= min_birds && matches!(f.state, FlockState::Flying(_)))
            .map(|f| f.centre())
            .min_by(|a, b| a.distance(position).total_cmp(&b.distance(position)))
    }
}

/// A mesh built from primitive parts, each with its own vertex colour.
fn coloured(parts: Vec<(Mesh, Transform, Color)>) -> Mesh {
    let mut out: Option<Mesh> = None;
    for (mesh, transform, color) in parts {
        let mut mesh = mesh.transformed_by(transform);
        let n = mesh.count_vertices();
        let c = color.to_linear().to_f32_array();
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![c; n]);
        mesh.remove_attribute(Mesh::ATTRIBUTE_UV_0);
        match &mut out {
            None => out = Some(mesh),
            Some(m) => m.merge(&mesh).expect("bird parts share attributes"),
        }
    }
    out.expect("at least one part")
}

/// A flat wing from its outline (x outward, z back; starting and ending at the root),
/// darker towards the tip. `side` is 1 for the right wing, -1 for the left.
fn wing_mesh(outline: &[(f32, f32)], scale: f32, base: Color, tip: Color, side: f32) -> Mesh {
    let span = outline.iter().map(|p| p.0).fold(0.0, f32::max);
    let (base, tip) = (base.to_linear(), tip.to_linear());
    let positions: Vec<[f32; 3]> = outline
        .iter()
        .map(|&(x, z)| [x * scale * side, 0.0, z * scale])
        .collect();
    let colors: Vec<[f32; 4]> = outline
        .iter()
        .map(|&(x, _)| base.mix(&tip, (x / span).powf(1.5)).to_f32_array())
        .collect();
    let normals = vec![[0.0, 1.0, 0.0]; outline.len()];
    // A fan from the leading edge root.
    let mut indices = Vec::new();
    for k in 1..outline.len() as u32 - 1 {
        indices.extend([0, k, k + 1]);
    }
    Mesh::new(
        bevy::mesh::PrimitiveTopology::TriangleList,
        bevy::asset::RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
    .with_inserted_indices(bevy::mesh::Indices::U32(indices))
}

fn build_assets(
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) -> Vec<KindAssets> {
    let feathers = |materials: &mut Assets<StandardMaterial>, double_sided: bool| {
        materials.add(StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.85,
            reflectance: 0.3,
            double_sided,
            cull_mode: (!double_sided).then_some(Face::Back),
            ..default()
        })
    };
    let ball = || Sphere::new(0.5).mesh().ico(2).unwrap();
    // Bevy's forward is -Z: heads point that way. Cones point along +Y; tip them forward.
    let forward = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    let body = |s: f32, main: Color, belly: Color, head: Color, beak: Color, tail: Vec3| {
        coloured(vec![
            (
                ball(),
                Transform::from_scale(Vec3::new(0.05, 0.05, 0.085) * s),
                main,
            ),
            (
                ball(),
                Transform::from_xyz(0.0, -0.012 * s, -0.006 * s)
                    .with_scale(Vec3::new(0.043, 0.04, 0.065) * s),
                belly,
            ),
            (
                ball(),
                Transform::from_xyz(0.0, 0.02 * s, -0.068 * s)
                    .with_scale(Vec3::new(0.034, 0.034, 0.038) * s),
                head,
            ),
            (
                Cone::new(0.008 * s, 0.024 * s).into(),
                Transform::from_xyz(0.0, 0.016 * s, -0.096 * s).with_rotation(forward),
                beak,
            ),
            (
                Cuboid::new(tail.x * s, 0.006 * s, tail.z * s).into(),
                Transform::from_xyz(0.0, 0.006 * s, (0.06 + tail.z * 0.5) * s)
                    .with_rotation(Quat::from_rotation_x(0.12)),
                main,
            ),
        ])
    };
    let mut kinds = Vec::new();
    for kind in BirdKind::ALL {
        let (s, main, belly, head, beak, tail, wing_base, wing_tip, outline): (
            f32,
            Color,
            Color,
            Color,
            Color,
            Vec3,
            Color,
            Color,
            &[(f32, f32)],
        ) = match kind {
            // A small olive-brown bird with a buff breast and a rusty cap.
            BirdKind::Songbird => (
                1.0,
                Color::srgb(0.36, 0.3, 0.18),
                Color::srgb(0.78, 0.66, 0.45),
                Color::srgb(0.5, 0.25, 0.12),
                Color::srgb(0.2, 0.17, 0.12),
                Vec3::new(0.035, 0.0, 0.06),
                Color::srgb(0.32, 0.27, 0.17),
                Color::srgb(0.12, 0.1, 0.08),
                &[
                    (0.0, -0.03),
                    (0.05, -0.036),
                    (0.11, -0.022),
                    (0.13, 0.0),
                    (0.1, 0.022),
                    (0.05, 0.032),
                    (0.0, 0.036),
                ],
            ),
            // A dark, glossy flocking bird with long pointed wings and a pale beak.
            BirdKind::Flocker => (
                1.3,
                Color::srgb(0.06, 0.07, 0.08),
                Color::srgb(0.12, 0.12, 0.13),
                Color::srgb(0.05, 0.06, 0.07),
                Color::srgb(0.75, 0.62, 0.2),
                Vec3::new(0.03, 0.0, 0.05),
                Color::srgb(0.07, 0.08, 0.09),
                Color::srgb(0.03, 0.03, 0.035),
                &[
                    (0.0, -0.03),
                    (0.07, -0.028),
                    (0.145, 0.006),
                    (0.09, 0.026),
                    (0.0, 0.034),
                ],
            ),
            // A broad-winged soaring bird: brown above, pale head, fingered wingtips and a
            // fanned tail.
            BirdKind::Raptor => (
                3.6,
                Color::srgb(0.3, 0.2, 0.12),
                Color::srgb(0.65, 0.55, 0.42),
                Color::srgb(0.8, 0.75, 0.66),
                Color::srgb(0.85, 0.7, 0.2),
                Vec3::new(0.06, 0.0, 0.07),
                Color::srgb(0.33, 0.22, 0.13),
                Color::srgb(0.08, 0.06, 0.05),
                &[
                    (0.0, -0.045),
                    (0.1, -0.05),
                    (0.17, -0.04),
                    (0.2, -0.025),
                    (0.21, -0.008),
                    (0.195, 0.0),
                    (0.207, 0.008),
                    (0.185, 0.018),
                    (0.13, 0.035),
                    (0.06, 0.04),
                    (0.0, 0.04),
                ],
            ),
        };
        // Wings are scaled to the kind's span.
        let wing_scale =
            kind.span_m() as f32 * 0.5 / outline.iter().map(|p| p.0).fold(0.0, f32::max);
        kinds.push(KindAssets {
            body: meshes.add(body(s, main, belly, head, beak, tail)),
            wings: [1.0, -1.0]
                .map(|side| meshes.add(wing_mesh(outline, wing_scale, wing_base, wing_tip, side))),
            material: feathers(materials, false),
            wing_material: feathers(materials, true),
            hinge: Vec3::new(0.02, 0.022, -0.012) * s,
        });
    }
    kinds
}

fn kind_index(kind: BirdKind) -> usize {
    BirdKind::ALL.iter().position(|k| *k == kind).unwrap()
}

#[allow(clippy::too_many_arguments)]
fn spawn_flock(
    commands: &mut Commands,
    assets: &[KindAssets],
    kind: BirdKind,
    cell: NodeId,
    home: DVec3,
    count: usize,
    radius: f64,
    ground: &dyn Fn(DVec3) -> f64,
    rng: &mut u64,
) -> Flock {
    let altitude_m = kind.altitude_m(rng);
    let a = &assets[kind_index(kind)];
    let (n, e) = frame(home);
    let heading = {
        let t = rand(rng) * TAU;
        n * t.cos() + e * t.sin()
    };
    let (flight, rest) = kind.flight_and_rest_s(rng);
    // Songbirds often start on the ground, everything else in the air.
    let grounded = kind == BirdKind::Songbird && rand(rng) < 0.5;
    let spread = match kind {
        BirdKind::Songbird => 6.0,
        BirdKind::Flocker => 12.0 + count as f64 * 0.15,
        BirdKind::Raptor => 0.0,
    };
    let birds = (0..count)
        .map(|_| {
            let offset = (n * (rand(rng) - 0.5) + e * (rand(rng) - 0.5)) * spread;
            let dir = (home * radius + offset).normalize();
            let floor = radius + ground(dir);
            let pos = if grounded {
                dir * floor
            } else {
                dir * (floor + altitude_m + (rand(rng) - 0.5) * spread * 0.4)
            };
            let facing = if grounded {
                let t = rand(rng) * TAU;
                (n * t.cos() + e * t.sin()).normalize()
            } else {
                heading
            };
            let size = (0.85 + 0.3 * rand(rng)) as f32;
            let entity = commands
                .spawn((
                    Name::new(format!("{kind:?}")),
                    Mesh3d(a.body.clone()),
                    MeshMaterial3d(a.material.clone()),
                    Transform::from_scale(Vec3::splat(size)),
                    PlanetAnchor(pos),
                ))
                .id();
            let wings = [0, 1].map(|side| {
                let mut hinge = a.hinge;
                if side == 1 {
                    hinge.x = -hinge.x;
                }
                commands
                    .spawn((
                        Mesh3d(a.wings[side].clone()),
                        MeshMaterial3d(a.wing_material.clone()),
                        Transform::from_translation(hinge),
                        ChildOf(entity),
                    ))
                    .id()
            });
            Bird {
                pos,
                vel: if grounded {
                    DVec3::ZERO
                } else {
                    heading * kind.cruise_speed()
                },
                facing,
                grounded,
                landing_offset: DVec3::ZERO,
                flap: rand(rng) * TAU,
                effort: 0.5,
                bank: 0.0,
                hop_timer: rand(rng) * 3.0,
                hop: 0.0,
                size,
                entity,
                wings,
                rng: (rand(rng) * u64::MAX as f64) as u64,
            }
        })
        .collect();
    Flock {
        kind,
        cell,
        home,
        waypoint: home,
        spot: home,
        altitude_m,
        state: if grounded {
            FlockState::Grounded(rest)
        } else {
            FlockState::Flying(flight)
        },
        swirl: rand(rng) * TAU,
        spin: if rand(rng) < 0.5 { 1.0 } else { -1.0 },
        circle_m: 40.0 + 50.0 * rand(rng),
        birds,
        rng: *rng,
    }
}

/// Unit tangent at `at` pointing towards `to`.
fn tangent_towards(at: DVec3, to: DVec3) -> DVec3 {
    let up = at.normalize();
    let d = to - at;
    (d - up * up.dot(d)).normalize_or_zero()
}

/// Spawns and drops flocks as the camera moves, flies them, and places them.
#[allow(clippy::too_many_arguments)]
pub fn update_birds(
    mut commands: Commands,
    mut birds: ResMut<Birds>,
    fauna: Res<Fauna>,
    camera: Res<PlanetCamera>,
    lod: Res<TerrainLod>,
    vegetation: Res<Vegetation>,
    time: Res<Time>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut anchors: Query<(&mut PlanetAnchor, &mut Transform)>,
    mut wings: Query<&mut Transform, Without<PlanetAnchor>>,
) {
    let Some(surface) = lod.surface().cloned() else {
        return;
    };
    let birds = &mut *birds;
    if birds.assets.is_empty() {
        birds.assets = build_assets(&mut meshes, &mut materials);
    }
    let radius = surface.radius_m;
    let exaggeration = lod.settings.exaggeration;
    let eye = camera.position();
    // Ground (or sea) height as drawn.
    let ground = |dir: DVec3| surface.height(dir, 1.0).max(0.0) * exaggeration;

    populate(
        &mut commands,
        birds,
        &fauna,
        &camera,
        &surface,
        &vegetation,
        &ground,
    );

    let dt = time.delta_secs_f64().min(0.1);
    let raptors: Vec<DVec3> = birds
        .flocks
        .iter()
        .filter(|f| f.kind == BirdKind::Raptor)
        .flat_map(|f| f.birds.iter().map(|b| b.pos))
        .collect();
    for flock in &mut birds.flocks {
        fly(flock, dt, radius, eye, &raptors, &ground);
    }

    // Place them (the floating origin positions the anchors), and beat their wings.
    let t = time.elapsed_secs_f64();
    for flock in &birds.flocks {
        let kind = flock.kind;
        for b in &flock.birds {
            let Ok((mut anchor, mut transform)) = anchors.get_mut(b.entity) else {
                continue;
            };
            let up = b.pos.normalize();
            // A hop lifts the bird a little.
            let lift = if b.hop > 0.0 {
                (b.hop / 0.25 * PI).sin().max(0.0) * 0.06 * kind.span_m() / 0.26
            } else {
                0.0
            };
            anchor.0 = b.pos + up * lift;
            let distance = (b.pos - eye).length();
            let forward = if b.grounded {
                b.facing
            } else {
                b.vel.normalize_or(b.facing)
            };
            let side = forward.cross(up).normalize_or_zero();
            let banked_up = (up * b.bank.cos() + side * b.bank.sin()).normalize_or(up);
            // Pecking on the ground: tip forward now and then.
            let peck = if b.grounded && b.hop <= 0.0 {
                ((t * 2.0 + b.flap).sin().max(0.0)).powi(8) * 0.6
            } else {
                0.0
            };
            transform.look_to(forward.as_vec3(), banked_up.as_vec3());
            transform.rotate_local_x(-peck as f32);
            let min_scale = (distance * MIN_ANGULAR_SIZE / kind.span_m()) as f32;
            transform.scale = Vec3::splat(b.size.max(min_scale));
            if distance > ANIMATE_RADIUS_M {
                continue;
            }
            let (raise, sweep) = wing_pose(kind, b);
            for (side, wing) in b.wings.iter().enumerate() {
                let s = if side == 0 { 1.0 } else { -1.0 };
                if let Ok(mut w) = wings.get_mut(*wing) {
                    w.rotation =
                        Quat::from_rotation_y(-sweep * s) * Quat::from_rotation_z(raise * s);
                }
            }
        }
    }
}

/// Wing raise (about the body axis) and sweep back, radians, for the right wing.
fn wing_pose(kind: BirdKind, b: &Bird) -> (f32, f32) {
    if b.grounded && b.hop <= 0.0 {
        // Folded along the back.
        return (0.15, 1.35);
    }
    let beat = b.flap.sin() * b.effort;
    let (amplitude, dihedral) = match kind {
        BirdKind::Songbird => (1.0, 0.1),
        BirdKind::Flocker => (0.85, 0.05),
        BirdKind::Raptor => (0.45, 0.14),
    };
    // Songbirds fold their wings between bursts (bounding flight).
    if kind == BirdKind::Songbird && b.effort < 0.05 && !b.grounded {
        return (0.1, 1.2);
    }
    // Wings come forward on the downstroke, back on the upstroke.
    let sweep = 0.15 + 0.15 * b.flap.cos() * b.effort;
    ((dihedral + amplitude * beat) as f32, sweep as f32)
}

/// Populates cells near the camera and drops far ones.
fn populate(
    commands: &mut Commands,
    birds: &mut Birds,
    fauna: &Fauna,
    camera: &PlanetCamera,
    surface: &PlanetSurface,
    vegetation: &Vegetation,
    ground: &dyn Fn(DVec3) -> f64,
) {
    let radius = surface.radius_m;
    let eye = camera.position();
    let mut near = Vec::new();
    // From the surface itself: the camera's cached ground height can be stale.
    let low = camera.altitude_m - surface.height(camera.dir, 1.0).max(0.0) < MAX_CAMERA_HEIGHT_M;
    let Some(_) = fauna.small_fauna(eye) else {
        birds.settled = !low;
        return;
    };
    if low {
        cells_near_at(CELL_LEVEL, eye, SPAWN_RADIUS_M, radius, &mut near);
    }
    let mut total: usize = birds.flocks.iter().map(|f| f.birds.len()).sum();
    for cell in near {
        if !birds.cells.insert(cell) {
            continue;
        }
        let mut rng = (cell.face as u64) << 56 ^ (cell.x as u64) << 28 ^ cell.y as u64 ^ 0xb1d;
        rand(&mut rng);
        let centre = cell.center_dir();
        let (_, density) = fauna.small_fauna(centre).unwrap_or_default();
        let [grass, shrubs, trees] = vegetation.allowed_cover(centre).unwrap_or_default();
        let edge = cell.edge_m(radius);
        let (n, e) = frame(centre);
        let place = |rng: &mut u64| {
            (centre * radius + (n * (rand(rng) - 0.5) + e * (rand(rng) - 0.5)) * edge * 0.8)
                .normalize()
        };
        let on_land = |dir: DVec3| surface.height(dir, 10.0) > 0.5;
        let mut add = |kind: BirdKind, count: usize, rng: &mut u64, birds: &mut Birds| {
            let at = place(rng);
            if !on_land(at) || total + count > MAX_BIRDS {
                return;
            }
            total += count;
            let flock = spawn_flock(
                commands,
                &birds.assets,
                kind,
                cell,
                at,
                count,
                radius,
                ground,
                rng,
            );
            birds.flocks.push(flock);
        };
        // Songbirds where there is cover to nest in, flockers over open grass, and a raptor
        // here and there over any land.
        let woody = (shrubs + trees).min(1.0);
        for _ in 0..2 {
            if rand(&mut rng) < (density * 1.5).min(0.85) * woody {
                let count = 4 + (rand(&mut rng) * 12.0 * density.min(1.0)) as usize;
                add(BirdKind::Songbird, count, &mut rng, birds);
            }
        }
        if rand(&mut rng) < (density * 0.7).min(0.45) * grass * (1.0 - 0.7 * trees) {
            let count = 40 + (rand(&mut rng) * 140.0 * density.min(1.0)) as usize;
            add(BirdKind::Flocker, count, &mut rng, birds);
        }
        if rand(&mut rng) < (density * 0.6).min(0.3) {
            add(BirdKind::Raptor, 1, &mut rng, birds);
        }
    }
    birds.settled = true;

    let far: Vec<NodeId> = birds
        .cells
        .iter()
        .filter(|c| {
            !low || (c.center_dir() * eye.length()).distance(eye) - c.edge_m(radius)
                > DESPAWN_RADIUS_M
        })
        .copied()
        .collect();
    for cell in far {
        birds.cells.remove(&cell);
    }
    birds.flocks.retain(|f| {
        let keep = birds.cells.contains(&f.cell);
        if !keep {
            for b in &f.birds {
                commands.entity(b.entity).despawn();
            }
        }
        keep
    });
}

/// One step of a flock's flight.
fn fly(
    flock: &mut Flock,
    dt: f64,
    radius: f64,
    eye: DVec3,
    raptors: &[DVec3],
    ground: &dyn Fn(DVec3) -> f64,
) {
    if dt <= 0.0 || flock.birds.is_empty() {
        return;
    }
    let kind = flock.kind;
    let centre = flock.centre();
    let centre_dir = centre.normalize();
    let floor = radius + ground(centre_dir);

    // Flock decisions.
    match &mut flock.state {
        FlockState::Flying(t) => {
            *t -= dt;
            if *t <= 0.0 {
                // Come down a little ahead, on dry land.
                let ahead: DVec3 = flock.birds.iter().map(|b| b.vel).sum::<DVec3>();
                let ahead = tangent_towards(centre, centre + ahead);
                let spot = (centre_dir * radius + ahead * 30.0).normalize();
                if ground(spot) > 0.5 {
                    flock.spot = spot;
                    let spread = match kind {
                        BirdKind::Flocker => 4.0 + (flock.birds.len() as f64).sqrt() * 1.2,
                        _ => 4.0,
                    };
                    let (n, e) = frame(spot);
                    for b in &mut flock.birds {
                        b.landing_offset =
                            (n * (rand(&mut b.rng) - 0.5) + e * (rand(&mut b.rng) - 0.5)) * spread;
                    }
                    flock.state = FlockState::Landing(0.0);
                } else {
                    flock.state = FlockState::Flying(5.0);
                }
            }
        }
        FlockState::Landing(t) => {
            *t += dt;
            if flock.birds.iter().all(|b| b.grounded) || *t > 20.0 {
                let (_, rest) = kind.flight_and_rest_s(&mut flock.rng);
                flock.state = FlockState::Grounded(rest);
                for b in &mut flock.birds {
                    if !b.grounded {
                        let dir = b.pos.normalize();
                        b.pos = dir * (radius + ground(dir));
                        b.vel = DVec3::ZERO;
                        b.grounded = true;
                    }
                }
            }
        }
        FlockState::Grounded(t) => {
            *t -= dt;
            let spot = flock.spot * (radius + ground(flock.spot));
            let startled =
                spot.distance(eye) < 14.0 || raptors.iter().any(|r| r.distance(spot) < 70.0);
            if *t <= 0.0 || startled {
                let (flight, _) = kind.flight_and_rest_s(&mut flock.rng);
                flock.state = FlockState::Flying(flight);
                for b in &mut flock.birds {
                    let up = b.pos.normalize();
                    let mut away = tangent_towards(eye, b.pos);
                    if away == DVec3::ZERO || !startled {
                        away = b.facing;
                    }
                    let jitter = tangent_towards(
                        b.pos,
                        b.pos
                            + frame(up).0 * (rand(&mut b.rng) - 0.5)
                            + frame(up).1 * (rand(&mut b.rng) - 0.5),
                    );
                    b.vel = up * 4.0 + (away + jitter * 0.6).normalize_or(away) * 4.0;
                    b.grounded = false;
                    b.hop = 0.0;
                }
            }
        }
    }

    // Where the flock is heading.
    if kind == BirdKind::Raptor {
        soar(flock, dt, radius, ground);
        return;
    }
    let to_waypoint = (flock.waypoint - centre_dir).length() * radius;
    if to_waypoint < 40.0 || (flock.home - centre_dir).length() * radius > 500.0 {
        let (n, e) = frame(flock.home);
        let reach = if kind == BirdKind::Songbird {
            180.0
        } else {
            300.0
        };
        flock.waypoint = (flock.home * radius
            + (n * (rand(&mut flock.rng) - 0.5) + e * (rand(&mut flock.rng) - 0.5)) * reach * 2.0)
            .normalize();
    }
    // Flockers swirl: the goal circles the waypoint, so the flock wheels about.
    flock.swirl += dt * 0.25 * flock.spin;
    let goal_dir = if kind == BirdKind::Flocker {
        let (n, e) = frame(flock.waypoint);
        let r = 60.0 + 25.0 * (flock.swirl * 0.37).sin();
        (flock.waypoint * radius + (n * flock.swirl.cos() + e * flock.swirl.sin()) * r).normalize()
    } else {
        flock.waypoint
    };
    let goal_altitude = floor + flock.altitude_m;

    // Boids.
    let snapshot: Vec<(DVec3, DVec3, bool)> = flock
        .birds
        .iter()
        .map(|b| (b.pos, b.vel, b.grounded))
        .collect();
    let sight = kind.sight_m();
    let space = kind.personal_space_m();
    let state = flock.state;
    let spot = flock.spot;
    let cruise = kind.cruise_speed();
    for (i, b) in flock.birds.iter_mut().enumerate() {
        let up = b.pos.normalize();
        if b.grounded {
            walk(b, dt, radius, ground);
            continue;
        }
        let mut acc = DVec3::ZERO;
        let landing = matches!(state, FlockState::Landing(_));
        if landing {
            // Arrive at this bird's spot, slowing down on the way in.
            let target_dir = (spot * radius + b.landing_offset).normalize();
            let target = target_dir * (radius + ground(target_dir));
            let to = target - b.pos;
            let d = to.length();
            if d < 0.5 {
                b.pos = target;
                b.vel = DVec3::ZERO;
                b.grounded = true;
                b.facing = (b.facing - up * up.dot(b.facing)).normalize_or(frame(up).0);
                continue;
            }
            let desired = to / d * cruise.min(d * 0.7).max(1.0);
            acc += (desired - b.vel) * 2.5;
        } else {
            let mut sep = DVec3::ZERO;
            let mut ali = DVec3::ZERO;
            let mut coh = DVec3::ZERO;
            let mut seen = 0.0;
            for (j, (p, v, g)) in snapshot.iter().enumerate() {
                if j == i || *g {
                    continue;
                }
                let d = *p - b.pos;
                let l = d.length();
                if l < sight && l > 1e-6 {
                    ali += *v;
                    coh += *p;
                    seen += 1.0;
                    if l < space {
                        sep -= d / l * (space - l) / space;
                    }
                }
            }
            if seen > 0.0 {
                acc += (ali / seen - b.vel) * 1.2;
                acc += (coh / seen - b.pos) * 0.6;
            }
            acc += sep * 25.0;
            // Head for the goal, and hold the flock's height above the ground.
            let to_goal = tangent_towards(b.pos, goal_dir * b.pos.length());
            acc += to_goal * 3.0;
            let altitude = b.pos.length();
            acc += up * ((goal_altitude - altitude) * 0.4).clamp(-4.0, 4.0);
            acc -= up * b.vel.dot(up) * 0.5;
            // Keep clear of the ground.
            let clearance = altitude - floor;
            if clearance < 3.0 {
                acc += up * (3.0 - clearance) * 6.0;
            }
        }
        let old_vel = b.vel;
        b.vel += acc * dt;
        let speed = b.vel.length();
        let (lo, hi) = if landing {
            (0.0, kind.max_speed())
        } else {
            (kind.min_speed(), kind.max_speed())
        };
        if speed > 1e-6 {
            b.vel *= speed.clamp(lo, hi) / speed;
        }
        b.pos += b.vel * dt;
        if b.vel.length_squared() > 1e-6 {
            b.facing = tangent_towards(b.pos, b.pos + b.vel).normalize_or(b.facing);
        }
        // Bank into turns: the sideways acceleration against gravity.
        let side = b.vel.normalize_or_zero().cross(up);
        let lateral = (b.vel - old_vel).dot(side) / dt;
        let target_bank = (-lateral / GRAVITY).atan().clamp(-1.0, 1.0);
        b.bank += (target_bank - b.bank) * (dt * 4.0).min(1.0);
        // Effort: climbing and slow flight take wingbeats; songbirds beat in bursts.
        let climb = b.vel.dot(up);
        let mut effort = (0.55 + climb * 0.2 + (cruise - b.vel.length()) * 0.1).clamp(0.2, 1.0);
        if landing {
            effort = 0.9;
        }
        match kind {
            BirdKind::Songbird => {
                // About 0.4 s of beats, then 0.3 s folded.
                let cycle = (b.flap / TAU / (kind.flap_hz() * 0.7)).fract();
                if cycle > 0.57 && !landing && climb < 1.0 {
                    effort = 0.0;
                }
            }
            BirdKind::Flocker => {
                // Short glides now and then.
                if (b.flap * 0.05 + (b.rng % 1_000) as f64).sin() > 0.7 && !landing {
                    effort = 0.05;
                }
            }
            BirdKind::Raptor => {}
        }
        b.effort += (effort - b.effort) * (dt * 6.0).min(1.0);
        b.flap += TAU * kind.flap_hz() * dt;
    }
}

/// A grounded bird hops about and pecks.
fn walk(b: &mut Bird, dt: f64, radius: f64, ground: &dyn Fn(DVec3) -> f64) {
    b.flap += dt;
    if b.hop > 0.0 {
        b.hop -= dt;
        let dir = (b.pos + b.facing * 1.2 * dt).normalize();
        b.pos = dir * (radius + ground(dir));
        return;
    }
    b.hop_timer -= dt;
    if b.hop_timer <= 0.0 {
        b.hop_timer = 0.5 + 3.0 * rand(&mut b.rng);
        let up = b.pos.normalize();
        let (n, e) = frame(up);
        let turn = (rand(&mut b.rng) - 0.5) * 2.0;
        b.facing = (b.facing + (n * turn.cos() + e * turn.sin()) * 0.7).normalize_or(n);
        b.facing = (b.facing - up * up.dot(b.facing)).normalize_or(n);
        b.hop = 0.25;
    }
}

/// A raptor circles a thermal on fixed wings, now and then gliding off to the next one.
fn soar(flock: &mut Flock, dt: f64, radius: f64, ground: &dyn Fn(DVec3) -> f64) {
    let b = &mut flock.birds[0];
    let speed = flock.kind.cruise_speed();
    flock.swirl += flock.spin * speed / flock.circle_m * dt;
    // The thermal drifts towards the waypoint; a new one now and then.
    let drift = tangent_towards(flock.home * radius, flock.waypoint * radius);
    flock.home = (flock.home * radius + drift * 1.5 * dt).normalize();
    if (flock.home - flock.waypoint).length() * radius < 20.0 {
        let (n, e) = frame(flock.home);
        flock.waypoint = (flock.home * radius
            + (n * (rand(&mut flock.rng) - 0.5) + e * (rand(&mut flock.rng) - 0.5)) * 800.0)
            .normalize();
    }
    let (n, e) = frame(flock.home);
    let offset = (n * flock.swirl.cos() + e * flock.swirl.sin()) * flock.circle_m;
    let dir = (flock.home * radius + offset).normalize();
    let altitude = ground(flock.home) + flock.altitude_m + 8.0 * (flock.swirl * 0.5).sin();
    let pos = dir * (radius + altitude);
    let vel = (pos - b.pos) / dt;
    b.pos = pos;
    if vel.length_squared() > 1e-6 && vel.length() < 4.0 * speed {
        b.vel = vel;
    } else {
        b.vel = (n * -flock.swirl.sin() + e * flock.swirl.cos()) * flock.spin * speed;
    }
    b.facing = tangent_towards(b.pos, b.pos + b.vel).normalize_or(n);
    // Steady bank for the circle; a few lazy wingbeats now and then.
    let bank = (speed * speed / (flock.circle_m * GRAVITY)).atan() * -flock.spin;
    b.bank += (bank - b.bank) * (dt * 2.0).min(1.0);
    let beating = (flock.swirl * 0.21).sin() > 0.85;
    let effort = if beating { 0.9 } else { 0.0 };
    b.effort += (effort - b.effort) * (dt * 3.0).min(1.0);
    b.flap += TAU * flock.kind.flap_hz() * dt;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_flock(kind: BirdKind, count: usize, radius: f64) -> Flock {
        let home = DVec3::new(0.2, 0.9, -0.3).normalize();
        let mut rng = 7;
        let (n, e) = frame(home);
        let birds = (0..count)
            .map(|k| {
                let a = k as f64;
                let dir =
                    (home * radius + n * (a % 5.0) * 2.0 + e * (a / 5.0).floor() * 2.0).normalize();
                Bird {
                    pos: dir * (radius + 20.0),
                    vel: n * kind.cruise_speed(),
                    facing: n,
                    grounded: false,
                    landing_offset: DVec3::ZERO,
                    flap: 0.0,
                    effort: 0.5,
                    bank: 0.0,
                    hop_timer: 1.0,
                    hop: 0.0,
                    size: 1.0,
                    entity: Entity::PLACEHOLDER,
                    wings: [Entity::PLACEHOLDER; 2],
                    rng: rand(&mut rng).to_bits(),
                }
            })
            .collect();
        Flock {
            kind,
            cell: NodeId::root(0),
            home,
            waypoint: home,
            spot: home,
            altitude_m: 20.0,
            state: FlockState::Flying(1_000.0),
            swirl: 0.0,
            spin: 1.0,
            circle_m: 50.0,
            birds,
            rng,
        }
    }

    #[test]
    fn a_flock_keeps_together_above_the_ground() {
        let radius = 6_371_000.0;
        let mut flock = test_flock(BirdKind::Flocker, 60, radius);
        let ground = |_: DVec3| 100.0;
        for _ in 0..3_000 {
            fly(&mut flock, 1.0 / 30.0, radius, DVec3::ZERO, &[], &ground);
        }
        let centre = flock.centre();
        let spread = flock
            .birds
            .iter()
            .map(|b| b.pos.distance(centre))
            .fold(0.0, f64::max);
        assert!(spread < 60.0, "flock spread {spread} m");
        for b in &flock.birds {
            let height = b.pos.length() - radius - 100.0;
            assert!((2.0..80.0).contains(&height), "bird at {height} m");
            let speed = b.vel.length();
            assert!(speed >= BirdKind::Flocker.min_speed() - 1e-6, "{speed}");
            assert!(speed <= BirdKind::Flocker.max_speed() + 1e-6, "{speed}");
        }
        // No two birds on top of each other.
        let closest = (0..flock.birds.len())
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .map(|(i, j)| flock.birds[i].pos.distance(flock.birds[j].pos))
            .fold(f64::MAX, f64::min);
        assert!(closest > 0.2, "{closest}");
    }

    #[test]
    fn songbirds_land_on_the_ground_and_take_off_again() {
        let radius = 6_371_000.0;
        let mut flock = test_flock(BirdKind::Songbird, 8, radius);
        flock.state = FlockState::Flying(0.5);
        let ground = |_: DVec3| 50.0;
        let mut landed = false;
        for _ in 0..30 * 60 {
            fly(&mut flock, 1.0 / 30.0, radius, DVec3::ZERO, &[], &ground);
            if let FlockState::Grounded(_) = flock.state {
                landed = true;
                for b in &flock.birds {
                    assert!(b.grounded);
                    assert!((b.pos.length() - radius - 50.0).abs() < 1e-3);
                }
                break;
            }
        }
        assert!(landed, "{:?}", flock.state);
        // A raptor overhead flushes them.
        let spot = flock.spot * (radius + 50.0);
        let raptor = spot + flock.spot * 40.0;
        fly(
            &mut flock,
            1.0 / 30.0,
            radius,
            DVec3::ZERO,
            &[raptor],
            &ground,
        );
        assert!(matches!(flock.state, FlockState::Flying(_)));
        assert!(flock.birds.iter().all(|b| !b.grounded));
    }

    #[test]
    fn raptors_circle_at_height() {
        let radius = 6_371_000.0;
        let mut flock = test_flock(BirdKind::Raptor, 1, radius);
        flock.altitude_m = 150.0;
        let ground = |_: DVec3| 300.0;
        for _ in 0..600 {
            fly(&mut flock, 1.0 / 30.0, radius, DVec3::ZERO, &[], &ground);
        }
        let b = &flock.birds[0];
        let height = b.pos.length() - radius - 300.0;
        assert!((130.0..170.0).contains(&height), "{height}");
        let speed = b.vel.length();
        assert!((speed - 11.0).abs() < 2.0, "{speed}");
        assert!(b.bank.abs() > 0.1, "banked into the circle: {}", b.bank);
    }
}
