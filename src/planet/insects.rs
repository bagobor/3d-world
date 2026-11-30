//! Insects near the camera, drawn from the live insect population field.
//!
//! Insects are far too many to move one by one on the CPU, so they are animated entirely on
//! the GPU. The CPU places *swarms* around the camera, deterministically per quadtree cell,
//! in proportion to the local insect density and to what the place is like (plant cover,
//! warmth, moisture, and whether the sun is up). A swarm is one mesh holding every insect's
//! body and wings around its home point (on the terrain), and one draw; the vertex shader
//! (`shaders/planet/insects.wesl`) flies each insect along its own path from time and a
//! per-insect seed, beats its wings and turns it to face where it goes.
//!
//! - **Gnats**: dense dancing clouds over damp ground, by day and at dusk.
//! - **Butterflies**: fluttering over flowering grass and shrubs in the sun.
//! - **Fireflies**: drifting and blinking over moist meadows and woods after sunset.
//! - **Dragonflies**: darting and hovering where it is wet or near the shore.
//! - **Beetles**: crawling on the ground.
//!
//! Every insect is drawn at least [`MIN_ANGULAR_SIZE`] across, so far ones still show as a
//! speck instead of flickering away.

use bevy::{
    camera::visibility::NoFrustumCulling,
    light::NotShadowCaster,
    math::DVec3,
    mesh::{Indices, MeshVertexAttribute, MeshVertexBufferLayoutRef, PrimitiveTopology},
    pbr::{MaterialPipeline, MaterialPipelineKey},
    platform::collections::HashMap,
    prelude::*,
    render::render_resource::{
        AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError, VertexFormat,
    },
    shader::ShaderRef,
};

use super::{
    camera::{PlanetAnchor, PlanetCamera},
    fauna::{Fauna, cells_near_at, frame, rand},
    lod::{NodeId, TerrainLod},
    marine::orient,
    vegetation::Vegetation,
    weather::{Sun, Weather},
};

/// The insect's home point in its swarm (xyz, metres), and a random seed in 0..1 (w).
pub const ATTRIBUTE_HOME: MeshVertexAttribute =
    MeshVertexAttribute::new("InsectHome", 0x1a5e_c701, VertexFormat::Float32x4);
/// Kind (x), part (y: 0 body, 1 right wing, 2 left wing, 3 glowing tail), size in metres
/// (z) and how far it roams from home in metres (w).
pub const ATTRIBUTE_CODE: MeshVertexAttribute =
    MeshVertexAttribute::new("InsectCode", 0x1a5e_c702, VertexFormat::Float32x4);

/// Quadtree level of spawn cells (~75 m).
const CELL_LEVEL: u8 = 17;
const SPAWN_RADIUS_M: f64 = 110.0;
const DESPAWN_RADIUS_M: f64 = 170.0;
/// Insects are placed only while the camera is at most this high above the ground.
const MAX_CAMERA_HEIGHT_M: f64 = 80.0;
/// Every insect is drawn at least this many radians across (about a pixel at 1080p).
pub const MIN_ANGULAR_SIZE: f32 = 0.0013;
/// Luminance of a firefly's light at full glow, cd/m².
const GLOW_NITS: f32 = 120_000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InsectKind {
    Gnat = 0,
    Butterfly,
    Firefly,
    Dragonfly,
    Beetle,
}

impl InsectKind {
    pub const ALL: [InsectKind; 5] = [
        InsectKind::Gnat,
        InsectKind::Butterfly,
        InsectKind::Firefly,
        InsectKind::Dragonfly,
        InsectKind::Beetle,
    ];

    /// Body length, metres.
    fn size_m(self) -> f32 {
        match self {
            InsectKind::Gnat => 0.004,
            InsectKind::Butterfly => 0.06,
            InsectKind::Firefly => 0.014,
            InsectKind::Dragonfly => 0.07,
            InsectKind::Beetle => 0.02,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            InsectKind::Gnat => "gnats",
            InsectKind::Butterfly => "butterflies",
            InsectKind::Firefly => "fireflies",
            InsectKind::Dragonfly => "dragonflies",
            InsectKind::Beetle => "beetles",
        }
    }
}

/// What a place offers insects, for choosing which swarms live there.
#[derive(Clone, Copy, Debug, Default)]
pub struct Habitat {
    /// Insect density from the simulation (about 1 = the richest habitat).
    pub density: f64,
    /// Grass, shrub and tree cover the biome allows.
    pub cover: [f64; 3],
    pub temperature_c: f64,
    pub moisture: f64,
    /// Sine of the sun's elevation.
    pub sun: f64,
    /// Height above sea level, metres.
    pub height_m: f64,
}

/// Swarms (kind, insect count, how far apart the insects' homes are, metres) a place gets,
/// given random numbers `r` in 0..1.
pub fn swarms_for(h: &Habitat, r: [f64; 5]) -> Vec<(InsectKind, usize, f64)> {
    let mut out = Vec::new();
    if h.height_m < 0.3 || h.density <= 0.0 {
        return out;
    }
    let [grass, shrubs, trees] = h.cover;
    let day = h.sun > 0.03;
    let dusk = (-0.15..0.06).contains(&h.sun);
    let d = h.density.min(1.5);
    if day && h.temperature_c > 8.0 && r[0] < d * (grass + shrubs).min(1.0) * 1.2 {
        out.push((InsectKind::Butterfly, 3 + (r[0] * 10.0) as usize, 5.0));
    }
    if (day || dusk) && h.temperature_c > 4.0 && h.moisture > 0.25 && r[1] < d * 0.7 {
        out.push((InsectKind::Gnat, 50 + (r[1] * 150.0) as usize, 0.6));
    }
    if dusk
        && h.sun < 0.04
        && h.temperature_c > 10.0
        && h.moisture > 0.3
        && r[2] < (d * 2.0).min(1.0) * (grass + trees).min(1.0)
    {
        out.push((InsectKind::Firefly, 30 + (r[2] * 80.0) as usize, 25.0));
    }
    let wet = h.moisture > 0.55 || h.height_m < 8.0;
    if day && h.temperature_c > 12.0 && wet && r[3] < d * 0.9 {
        out.push((InsectKind::Dragonfly, 1 + (r[3] * 4.0) as usize, 6.0));
    }
    if day && h.temperature_c > 5.0 && r[4] < d * 0.8 {
        out.push((InsectKind::Beetle, 3 + (r[4] * 10.0) as usize, 4.0));
    }
    out
}

struct Swarm {
    kind: InsectKind,
    count: usize,
    /// Planet-centred position of the swarm's home, metres.
    centre: DVec3,
    entity: Entity,
}

#[derive(Resource, Default)]
pub struct Insects {
    material: Option<Handle<InsectMaterial>>,
    cells: HashMap<NodeId, Vec<Swarm>>,
    settled: bool,
}

impl Insects {
    pub fn ready(&self) -> bool {
        self.settled
    }

    pub fn count(&self, kind: InsectKind) -> usize {
        self.cells
            .values()
            .flatten()
            .filter(|s| s.kind == kind)
            .map(|s| s.count)
            .sum()
    }

    pub fn swarms(&self) -> usize {
        self.cells.values().map(Vec::len).sum()
    }

    /// Home (planet-centred metres) of the swarm of `kind` nearest to `position`.
    pub fn nearest(&self, kind: InsectKind, position: DVec3) -> Option<DVec3> {
        self.cells
            .values()
            .flatten()
            .filter(|s| s.kind == kind)
            .map(|s| s.centre)
            .min_by(|a, b| a.distance(position).total_cmp(&b.distance(position)))
    }
}

/// One insect's parts, in its own frame (x right, y up, -z forward; body length 1).
fn insect_parts(kind: InsectKind) -> Vec<(u32, Vec<[f32; 3]>)> {
    // A double pyramid along z.
    let body = |len: f32, width: f32, z0: f32| -> Vec<[f32; 3]> {
        let f = [0.0, 0.0, z0 - len * 0.5];
        let b = [0.0, 0.0, z0 + len * 0.5];
        let ring = [
            [width, 0.0, z0],
            [0.0, width, z0],
            [-width, 0.0, z0],
            [0.0, -width, z0],
        ];
        let mut tris = Vec::new();
        for k in 0..4 {
            let (p, q) = (ring[k], ring[(k + 1) % 4]);
            tris.extend([f, q, p, b, p, q]);
        }
        tris
    };
    // A wing from its outline (x outward, z back), fanned from the first point.
    let wing = |outline: &[(f32, f32)], side: f32| -> Vec<[f32; 3]> {
        let mut tris = Vec::new();
        for k in 1..outline.len() - 1 {
            for p in [outline[0], outline[k], outline[k + 1]] {
                tris.push([p.0 * side, 0.02, p.1]);
            }
        }
        tris
    };
    let both = |outline: &[(f32, f32)]| vec![(1, wing(outline, 1.0)), (2, wing(outline, -1.0))];
    let mut parts = Vec::new();
    match kind {
        InsectKind::Gnat => {
            parts.push((0, body(1.0, 0.15, 0.0)));
            parts.extend(both(&[
                (0.05, -0.1),
                (0.6, -0.05),
                (0.55, 0.2),
                (0.05, 0.1),
            ]));
        }
        InsectKind::Butterfly => {
            parts.push((0, body(1.0, 0.07, 0.0)));
            // Fore and hind wings as one broad outline.
            parts.extend(both(&[
                (0.05, -0.2),
                (0.55, -0.5),
                (0.85, -0.38),
                (0.7, 0.0),
                (0.6, 0.35),
                (0.3, 0.5),
                (0.05, 0.25),
            ]));
        }
        InsectKind::Firefly => {
            parts.push((0, body(1.0, 0.16, 0.0)));
            parts.push((3, body(0.5, 0.2, 0.3)));
            parts.extend(both(&[
                (0.05, -0.2),
                (0.5, -0.1),
                (0.45, 0.3),
                (0.05, 0.15),
            ]));
        }
        InsectKind::Dragonfly => {
            parts.push((0, body(1.0, 0.04, 0.0)));
            // Two long narrow wings a side.
            for z in [-0.18, -0.05] {
                parts.extend(both(&[
                    (0.03, z - 0.04),
                    (0.7, z - 0.03),
                    (0.72, z + 0.03),
                    (0.03, z + 0.04),
                ]));
            }
        }
        InsectKind::Beetle => {
            parts.push((0, body(1.0, 0.32, 0.0)));
        }
    }
    parts
}

/// A swarm's mesh: every insect at its home (relative to the swarm's anchor, in the
/// anchor's frame), with what the shader needs to fly it.
fn swarm_mesh(kind: InsectKind, homes: &[(Vec3, f32)], roam_m: f32, rng: &mut u64) -> Mesh {
    let parts = insect_parts(kind);
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut home_attr = Vec::new();
    let mut code = Vec::new();
    for &(home, seed) in homes {
        let size = kind.size_m() * (0.8 + 0.4 * rand(rng) as f32);
        for (part, tris) in &parts {
            for tri in tris.chunks(3) {
                let n = Vec3::from(tri[1]) - Vec3::from(tri[0]);
                let n = n
                    .cross(Vec3::from(tri[2]) - Vec3::from(tri[0]))
                    .normalize_or(Vec3::Y);
                for p in tri {
                    positions.push(*p);
                    normals.push(n.to_array());
                    home_attr.push([home.x, home.y, home.z, seed]);
                    code.push([kind as u32 as f32, *part as f32, size, roam_m]);
                }
            }
        }
    }
    let n = positions.len() as u32;
    Mesh::new(
        PrimitiveTopology::TriangleList,
        bevy::asset::RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(ATTRIBUTE_HOME, home_attr)
    .with_inserted_attribute(ATTRIBUTE_CODE, code)
    .with_inserted_indices(Indices::U32((0..n).collect()))
}

/// Spawns and drops insect swarms as the camera moves. Their motion is all in the shader.
#[allow(clippy::too_many_arguments)]
pub fn update_insects(
    mut commands: Commands,
    mut insects: ResMut<Insects>,
    fauna: Res<Fauna>,
    camera: Res<PlanetCamera>,
    lod: Res<TerrainLod>,
    vegetation: Res<Vegetation>,
    weather: Res<Weather>,
    sun: Query<&Transform, With<Sun>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<InsectMaterial>>,
) {
    let Some(surface) = lod.surface().cloned() else {
        return;
    };
    let insects = &mut *insects;
    let material = insects
        .material
        .get_or_insert_with(|| {
            materials.add(InsectMaterial {
                params: Vec4::new(GLOW_NITS, MIN_ANGULAR_SIZE, 0.0, 0.0),
            })
        })
        .clone();
    let radius = surface.radius_m;
    let exaggeration = lod.settings.exaggeration;
    let eye = camera.position();
    let sun_dir = sun
        .single()
        .map_or(DVec3::Y, |t| t.back().as_vec3().as_dvec3());
    // From the surface itself: the camera's cached ground height can be stale.
    let low = camera.altitude_m - surface.height(camera.dir, 1.0).max(0.0) < MAX_CAMERA_HEIGHT_M;
    if fauna.small_fauna(eye).is_none() || !weather.ready() {
        insects.settled = !low;
        return;
    }
    let ground = |dir: DVec3| surface.height(dir, 0.5).max(0.0) * exaggeration;

    let mut near = Vec::new();
    if low {
        cells_near_at(CELL_LEVEL, eye, SPAWN_RADIUS_M, radius, &mut near);
    }
    for cell in near {
        if insects.cells.contains_key(&cell) {
            continue;
        }
        let mut rng = (cell.face as u64) << 56 ^ (cell.x as u64) << 28 ^ cell.y as u64 ^ 0x1e5;
        rand(&mut rng);
        let centre = cell.center_dir();
        let height_m = surface.height(centre, 10.0);
        let habitat = Habitat {
            density: fauna.small_fauna(centre).map_or(0.0, |(i, _)| i),
            cover: vegetation.allowed_cover(centre).unwrap_or_default(),
            temperature_c: weather.temperature(centre, height_m.max(0.0)),
            moisture: weather.moisture(centre),
            sun: centre.dot(sun_dir),
            height_m,
        };
        let r = [0; 5].map(|_| rand(&mut rng));
        let edge = cell.edge_m(radius);
        let mut swarms = Vec::new();
        for (kind, count, spread) in swarms_for(&habitat, r) {
            let (n, e) = frame(centre);
            let at = (centre * radius
                + (n * (rand(&mut rng) - 0.5) + e * (rand(&mut rng) - 0.5)) * edge * 0.8)
                .normalize();
            if surface.height(at, 1.0) < 0.3 {
                continue;
            }
            let base = at * (radius + ground(at));
            let rotation = orient(at, frame(at).0);
            let inverse = rotation.inverse();
            let (n, e) = frame(at);
            let (hover_lo, hover_hi, roam) = match kind {
                InsectKind::Gnat => (1.2, 2.4, 0.6),
                InsectKind::Butterfly => (0.8, 2.0, 3.0),
                InsectKind::Firefly => (0.6, 2.5, 1.5),
                InsectKind::Dragonfly => (0.6, 1.6, 5.0),
                InsectKind::Beetle => (0.0, 0.0, 0.5),
            };
            // Gnats share one home: the cloud is the swarm.
            let cloud_height = hover_lo + (hover_hi - hover_lo) * rand(&mut rng);
            let homes: Vec<(Vec3, f32)> = (0..count)
                .map(|_| {
                    let (dx, dz, h) = if kind == InsectKind::Gnat {
                        (
                            (rand(&mut rng) - 0.5) * spread,
                            (rand(&mut rng) - 0.5) * spread,
                            cloud_height + (rand(&mut rng) - 0.5) * spread,
                        )
                    } else {
                        (
                            (rand(&mut rng) - 0.5) * spread,
                            (rand(&mut rng) - 0.5) * spread,
                            hover_lo + (hover_hi - hover_lo) * rand(&mut rng),
                        )
                    };
                    let dir = (at * radius + n * dx + e * dz).normalize();
                    let point = dir * (radius + ground(dir) + h);
                    let local = inverse * (point - base).as_vec3();
                    (local, rand(&mut rng) as f32)
                })
                .collect();
            let mesh = meshes.add(swarm_mesh(kind, &homes, roam as f32, &mut rng));
            let entity = commands
                .spawn((
                    Name::new(format!("Insects ({})", kind.name())),
                    Mesh3d(mesh),
                    MeshMaterial3d(material.clone()),
                    Transform::from_rotation(rotation),
                    PlanetAnchor(base),
                    // Insects fly beyond the mesh's bounds; they are too small to shadow.
                    NoFrustumCulling,
                    NotShadowCaster,
                ))
                .id();
            swarms.push(Swarm {
                kind,
                count,
                centre: base,
                entity,
            });
        }
        insects.cells.insert(cell, swarms);
    }
    insects.settled = true;

    let far: Vec<NodeId> = insects
        .cells
        .keys()
        .filter(|c| {
            !low || (c.center_dir() * eye.length()).distance(eye) - c.edge_m(radius)
                > DESPAWN_RADIUS_M
        })
        .copied()
        .collect();
    for cell in far {
        for swarm in insects.cells.remove(&cell).unwrap_or_default() {
            commands.entity(swarm.entity).despawn();
        }
    }
}

/// Draws insect swarms; see `shaders/planet/insects.wesl`.
#[derive(Asset, TypePath, AsBindGroup, Clone, Debug)]
pub struct InsectMaterial {
    /// x: firefly glow luminance (cd/m²), y: minimum angular size (radians).
    #[uniform(0)]
    pub params: Vec4,
}

impl Material for InsectMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/planet/insects.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/planet/insects.wesl".into()
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
            ATTRIBUTE_HOME.at_shader_location(2),
            ATTRIBUTE_CODE.at_shader_location(3),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        // Wings are seen from both sides.
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn habitat() -> Habitat {
        Habitat {
            density: 1.0,
            cover: [1.0, 0.5, 0.3],
            temperature_c: 20.0,
            moisture: 0.7,
            sun: 0.5,
            height_m: 200.0,
        }
    }

    fn kinds(h: &Habitat) -> Vec<InsectKind> {
        swarms_for(h, [0.01; 5]).into_iter().map(|s| s.0).collect()
    }

    #[test]
    fn insects_follow_day_and_night() {
        let day = kinds(&habitat());
        assert!(day.contains(&InsectKind::Butterfly));
        assert!(day.contains(&InsectKind::Dragonfly));
        assert!(!day.contains(&InsectKind::Firefly));
        let dusk = kinds(&Habitat {
            sun: -0.05,
            ..habitat()
        });
        assert!(dusk.contains(&InsectKind::Firefly));
        assert!(!dusk.contains(&InsectKind::Butterfly));
        let night = kinds(&Habitat {
            sun: -0.6,
            ..habitat()
        });
        assert!(night.is_empty(), "{night:?}");
    }

    #[test]
    fn no_insects_in_the_cold_at_sea_or_where_there_are_none() {
        assert!(
            kinds(&Habitat {
                temperature_c: -5.0,
                ..habitat()
            })
            .is_empty()
        );
        assert!(
            kinds(&Habitat {
                height_m: -20.0,
                ..habitat()
            })
            .is_empty()
        );
        assert!(
            kinds(&Habitat {
                density: 0.0,
                ..habitat()
            })
            .is_empty()
        );
    }

    #[test]
    fn swarm_mesh_tags_every_vertex() {
        let mut rng = 3;
        let homes = [(Vec3::ZERO, 0.1), (Vec3::X, 0.7)];
        let mesh = swarm_mesh(InsectKind::Butterfly, &homes, 6.0, &mut rng);
        let n = mesh.count_vertices();
        let per_insect: usize = insect_parts(InsectKind::Butterfly)
            .iter()
            .map(|p| p.1.len())
            .sum();
        assert_eq!(n, 2 * per_insect);
        let Some(bevy::mesh::VertexAttributeValues::Float32x4(code)) =
            mesh.attribute(ATTRIBUTE_CODE)
        else {
            panic!("code")
        };
        assert!(
            code.iter()
                .all(|c| c[0] == InsectKind::Butterfly as u32 as f32)
        );
        assert!(code.iter().any(|c| c[1] == 1.0) && code.iter().any(|c| c[1] == 2.0));
    }
}
