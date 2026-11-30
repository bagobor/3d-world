//! Procedural planet simulator tech demo.
//!
//! ```text
//! cargo run --release                         # interactive window
//! cargo run --release -- --headless --out out  # generate (or load) a planet, save a picture
//! ```
//!
//! The first start with a seed and resolution generates the planet (terrain, erosion,
//! moisture, temperature, biomes) and saves it under `cache/`; later starts load it.
//!
//! Once a planet exists it is drawn as level-of-detail terrain, from space down to eye height.
//!
//! Interactive controls: left-drag moves over the planet, right-drag looks around, scroll
//! changes altitude, WASD flies (Shift faster), Space pauses, R generates a new planet with
//! the next seed, Up/Down change simulation steps per frame.

use std::{path::PathBuf, time::Duration};

use bevy::{
    app::ScheduleRunnerPlugin,
    camera::RenderTarget,
    math::{DQuat, DVec3},
    prelude::*,
    render::{
        gpu_readback::{ReadbackComplete, ReadbackOnce},
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};

use planet_sim::{
    planet::{
        self, Biome, CameraControl, PlanetPlugin,
        birds::{BirdKind, Birds},
        camera,
        camera::PlanetCamera,
        fauna::{Fauna, Species},
        insects::{InsectKind, Insects},
        lod::{LodSettings, TerrainLod},
        marine::Marine,
        vegetation::Vegetation,
        weather::Weather,
    },
    sim::{
        self, GpuSimPlugin, SimControl, SimFields, SimStats,
        cache::{CacheConfig, SimCache},
    },
};

#[derive(Resource, Clone, Debug)]
struct Args {
    headless: bool,
    /// Headless: live simulation steps to run after generation, before capturing.
    steps: u64,
    steps_per_frame: u32,
    generation_steps: u64,
    generation_steps_per_frame: u32,
    /// Planet cache directory; `None` disables the cache.
    cache: Option<PathBuf>,
    /// Ignore a cached planet and generate it again.
    regenerate: bool,
    resolution: u32,
    seed: u32,
    out: PathBuf,
    /// Initial camera orbit: yaw, pitch (radians) and distance (planet radii).
    view: (f32, f32, f32),
    /// Vertical exaggeration of the LOD terrain.
    exaggeration: f64,
    /// Headless: capture only these views (all when empty).
    views: Vec<String>,
    /// Sun shadow maps (off for weak GPUs).
    shadows: bool,
}

impl Args {
    fn parse() -> Self {
        let mut args = Args {
            headless: false,
            steps: 0,
            steps_per_frame: 4,
            generation_steps: 3000,
            generation_steps_per_frame: 64,
            cache: Some(PathBuf::from("cache")),
            regenerate: false,
            resolution: 512,
            seed: 7,
            out: PathBuf::from("out"),
            view: (0.6, 0.35, 3.2),
            exaggeration: 1.0,
            views: Vec::new(),
            shadows: true,
        };
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let mut value = || it.next().unwrap_or_else(|| panic!("{flag} needs a value"));
            match flag.as_str() {
                "--headless" => args.headless = true,
                "--steps" => args.steps = value().parse().expect("--steps"),
                "--steps-per-frame" => {
                    args.steps_per_frame = value().parse().expect("--steps-per-frame")
                }
                "--generation-steps" => {
                    args.generation_steps = value().parse().expect("--generation-steps")
                }
                "--generation-steps-per-frame" => {
                    args.generation_steps_per_frame =
                        value().parse().expect("--generation-steps-per-frame")
                }
                "--cache" => args.cache = Some(value().into()),
                "--no-cache" => args.cache = None,
                "--regenerate" => args.regenerate = true,
                "--resolution" => args.resolution = value().parse().expect("--resolution"),
                "--seed" => args.seed = value().parse().expect("--seed"),
                "--out" => args.out = value().into(),
                "--yaw" => args.view.0 = value().parse().expect("--yaw"),
                "--pitch" => args.view.1 = value().parse().expect("--pitch"),
                "--distance" => args.view.2 = value().parse().expect("--distance"),
                "--exaggeration" => args.exaggeration = value().parse().expect("--exaggeration"),
                "--no-shadows" => args.shadows = false,
                "--views" => args.views = value().split(',').map(str::to_owned).collect(),
                "-h" | "--help" => {
                    println!(
                        "planet-sim [--headless] [--steps N] [--steps-per-frame N] \
                         [--generation-steps N] [--generation-steps-per-frame N] \
                         [--cache DIR | --no-cache] [--regenerate] \
                         [--resolution N] [--seed N] [--out DIR] \
                         [--yaw RAD] [--pitch RAD] [--distance RADII] [--exaggeration X] \\
                         [--views planet,orbit,surface,forest,meadow,fly,walk,herd,flock,butterflies,fireflies,peaks,canyon,sea,coast,rain,snowfall,storm,reef,kelp] [--no-shadows]"
                    );
                    std::process::exit(0);
                }
                other => panic!("unknown argument {other}; try --help"),
            }
        }
        args
    }
}

fn main() -> AppExit {
    let args = Args::parse();
    let mut app = App::new();

    if args.headless {
        app.add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                })
                .disable::<WinitPlugin>(),
        )
        .add_plugins(ScheduleRunnerPlugin::run_loop(Duration::ZERO))
        .add_systems(Update, headless_capture)
        .add_systems(Last, exit_when_captured);
    } else {
        app.add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "planet-sim".into(),
                resolution: (1600, 900).into(),
                ..default()
            }),
            ..default()
        }))
        .add_systems(
            Update,
            (
                camera::camera_controls.in_set(CameraControl),
                keyboard_controls,
                window_title,
            ),
        );
    }

    app.add_plugins((
        GpuSimPlugin {
            resolution: args.resolution,
            cache: args.cache.clone().map(|dir| CacheConfig {
                dir,
                tag: planet::GENERATOR_VERSION.into(),
                reuse: !args.regenerate,
            }),
        },
        PlanetPlugin {
            terrain: LodSettings {
                exaggeration: args.exaggeration,
                ..default()
            },
            ..default()
        },
    ))
    .insert_resource({
        let mut control = SimControl::default();
        control.steps_per_frame = args.steps_per_frame;
        control.generation_steps = args.generation_steps;
        control.generation_steps_per_frame = args.generation_steps_per_frame;
        control.seed = args.seed;
        control
    })
    .insert_resource(ClearColor(Color::BLACK))
    .insert_resource(args)
    .add_systems(Startup, (setup_scene, set_initial_view))
    .run()
}

/// Towards the sun (it stays put; the planet doesn't turn).
const SUN_DIRECTION: Vec3 = Vec3::new(4.0, 1.5, 2.0);

/// Headless render target, captured by `headless_capture`.
#[derive(Resource)]
struct CaptureTarget(Handle<Image>);

fn setup_scene(mut commands: Commands, args: Res<Args>, mut images: ResMut<Assets<Image>>) {
    commands.spawn((
        DirectionalLight {
            illuminance: bevy::light::light_consts::lux::DIRECT_SUNLIGHT,
            shadow_maps_enabled: args.shadows,
            ..default()
        },
        planet::weather::Sun,
        // Shadows from a blade's length to the hills a few km away: the first cascade is
        // small for animals and shrubs, the last reaches mountain shadows.
        bevy::light::CascadeShadowConfigBuilder {
            num_cascades: 4,
            minimum_distance: 0.3,
            first_cascade_far_bound: 40.0,
            maximum_distance: 6_000.0,
            overlap_proportion: 0.2,
        }
        .build(),
        Transform::from_translation(SUN_DIRECTION).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    // Physical units: full sunlight and a daylight exposure. Skylight comes from the
    // atmosphere's environment map; a little ambient keeps the night side from going black.
    commands.insert_resource(GlobalAmbientLight {
        brightness: planet::weather::AMBIENT_BRIGHTNESS,
        ..default()
    });

    // The render camera stays at the origin (floating origin, see `planet::camera`).
    let mut camera = commands.spawn((
        Camera3d::default(),
        bevy::camera::Hdr,
        bevy::camera::Exposure::SUNLIGHT,
        bevy::pbr::AtmosphereSettings::default(),
        bevy::light::AtmosphereEnvironmentMapLight::default(),
        // Rain and snow haze (see `planet::weather`); invisible in clear weather.
        planet::weather::rain_and_haze_fog(),
        Projection::Perspective(PerspectiveProjection {
            near: 0.3,
            far: 1.0e9,
            ..default()
        }),
    ));
    if args.headless {
        let mut image = Image::new_target_texture(1280, 720, TextureFormat::Rgba8UnormSrgb, None);
        image.texture_descriptor.usage |= bevy::render::render_resource::TextureUsages::COPY_SRC;
        let handle = images.add(image);
        camera.insert(RenderTarget::Image(handle.clone().into()));
        commands.insert_resource(CaptureTarget(handle));
    }
}

/// The starting view: looking straight down at the planet from `--distance` radii, from the
/// direction given by `--yaw` and `--pitch`.
fn initial_view(args: &Args, radius_m: f64) -> PlanetCamera {
    let (yaw, pitch, distance) = args.view;
    let rot = DQuat::from_euler(EulerRot::YXZ, yaw as f64, -pitch as f64, 0.0);
    let mut cam = PlanetCamera::new(radius_m);
    cam.dir = rot * DVec3::Z;
    cam.altitude_m = (distance as f64 - 1.0) * radius_m;
    cam
}

fn set_initial_view(args: Res<Args>, mut camera: ResMut<PlanetCamera>) {
    *camera = initial_view(&args, camera.radius_m);
}

fn keyboard_controls(
    keys: Res<ButtonInput<KeyCode>>,
    camera: Res<PlanetCamera>,
    mut control: ResMut<SimControl>,
) {
    // Space jumps when walking; P pauses in every mode.
    let pause = keys.just_pressed(KeyCode::KeyP)
        || (keys.just_pressed(KeyCode::Space) && camera.mode != camera::CameraMode::Walk);
    if pause {
        control.paused = !control.paused;
    }
    if keys.just_pressed(KeyCode::KeyR) {
        control.seed = control.seed.wrapping_add(1);
        control.request_reset();
    }
    if keys.just_pressed(KeyCode::ArrowUp) {
        control.steps_per_frame = (control.steps_per_frame * 2).clamp(1, sim::MAX_STEPS_PER_FRAME);
    }
    if keys.just_pressed(KeyCode::ArrowDown) {
        control.steps_per_frame = (control.steps_per_frame / 2).max(1);
    }
}

fn window_title(
    stats: Res<SimStats>,
    control: Res<SimControl>,
    camera: Res<PlanetCamera>,
    lod: Res<TerrainLod>,
    time: Res<Time>,
    mut window: Single<&mut Window>,
) {
    let fps = 1.0 / time.delta_secs().max(1e-6);
    let above = camera.height_above_ground();
    let altitude = if above >= 10_000.0 {
        format!("{:.0} km", above / 1000.0)
    } else {
        format!("{above:.0} m")
    };
    window.title = if stats.generating() {
        format!(
            "planet-sim | seed {} | generating {}/{} | {fps:.0} fps",
            control.seed,
            stats.step(),
            control.generation_steps,
        )
    } else {
        format!(
            "planet-sim | seed {} | step {} | {} steps/frame{} | {} | {altitude} up | {} chunks | {fps:.0} fps",
            control.seed,
            stats.step(),
            control.steps_per_frame,
            if control.paused { " (paused)" } else { "" },
            camera.mode.name(),
            lod.drawn(),
        )
    };
}

/// Headless run: wait for generation (or the cache load), the cache write and `--steps` live
/// steps; then save one screenshot per view in [`shots`] (each once its terrain detail has
/// streamed in) and the field statistics (`stats.txt`), then exit.
fn headless_capture(
    mut commands: Commands,
    args: Res<Args>,
    stats: Res<SimStats>,
    fields: Option<Res<SimFields>>,
    cache: Res<SimCache>,
    target: Res<CaptureTarget>,
    lod: Res<TerrainLod>,
    vegetation: Res<Vegetation>,
    fauna: Res<Fauna>,
    mut camera: ResMut<PlanetCamera>,
    mut control: ResMut<SimControl>,
    mut frames: Local<u64>,
    mut wait: Local<u32>,
    done: Option<ResMut<CaptureDone>>,
    mut exit: MessageWriter<AppExit>,
    (weather, mut virtual_time, marine, birds, insects): (
        Res<Weather>,
        ResMut<Time<Virtual>>,
        Res<Marine>,
        Res<Birds>,
        Res<Insects>,
    ),
) {
    *frames += 1;
    let Some(mut done) = done else {
        if frames.is_multiple_of(60) {
            let phase = if stats.generating() {
                "generating"
            } else {
                "live"
            };
            info!("headless: frame {}, {phase} step {}", *frames, stats.step());
        }
        if stats.failed() {
            error!("headless: a simulation pass failed to compile");
            exit.write(AppExit::error());
            return;
        }
        let saved = cache.saved_generations() >= stats.generations_completed();
        if !stats.live() || !saved || stats.step() < args.steps || lod.surface().is_none() {
            if *frames > 200_000 {
                error!("headless: simulation never became ready");
                exit.write(AppExit::error());
            }
            return;
        }
        let Some(fields) = fields else { return };
        // Freeze the simulation so the screenshots and readback show the same state.
        control.paused = true;
        std::fs::create_dir_all(&args.out).expect("create output dir");
        info!("headless: capturing at live step {}", stats.step());

        let resolution = args.resolution;
        for (field, channels) in REPORTED_FIELDS {
            commands
                .spawn(ReadbackOnce::texture(fields.front(field)))
                .observe(
                    move |event: On<ReadbackComplete>, mut done: ResMut<CaptureDone>| {
                        for (c, &name) in channels.iter().enumerate() {
                            let s =
                                FieldStats::from_texels(&event.data, resolution, channels.len(), c);
                            done.fields.push((name, s));
                        }
                    },
                );
        }
        let surface = lod.surface().unwrap();
        commands.insert_resource(CaptureDone {
            shots: shots(&initial_view(&args, camera.radius_m), surface, &vegetation)
                .into_iter()
                .filter(|(name, _)| args.views.is_empty() || args.views.iter().any(|v| v == name))
                .collect(),
            ..default()
        });
        return;
    };

    let Some((name, view)) = done.shots.get(done.taken).cloned() else {
        return;
    };
    *camera = view;
    *wait += 1;
    let fauna_ready = fauna.ready() && birds.ready() && insects.ready();
    if name == "herd" && !done.herd_found {
        // Wait for animals around the meadow, then stand back from the nearest herd.
        if let (true, Some(herd)) = (fauna_ready, fauna.nearest_herd(camera.position())) {
            let taken = done.taken;
            let shot = &mut done.shots[taken].1;
            shot.dir = herd;
            shot.heading = 0.9;
            shot.move_by(-30.0, 0.0);
            shot.pitch = -0.1;
            let ground = lod
                .surface()
                .map_or(0.0, |s| s.height(shot.dir, 1.0).max(0.0));
            shot.altitude_m = ground + 2.5;
            done.herd_found = true;
            *wait = 0;
        } else if *wait > 3_000 {
            warn!("headless: no herd found near the meadow");
            done.herd_found = true;
        }
        return;
    }
    if (name == "flock" || name == "butterflies") && !done.wildlife_found {
        // Wait for birds and insects around the meadow, then go to the nearest flock or
        // butterflies, and stop the clock so they stay in view until the shot is taken.
        let found = match name {
            "flock" => birds.nearest_flock(camera.position(), 5),
            _ => insects.nearest(InsectKind::Butterfly, camera.position()),
        };
        if let (true, Some(target)) = (fauna_ready, found) {
            let surface = lod.surface().unwrap();
            let taken = done.taken;
            let shot = &mut done.shots[taken].1;
            let target_dir = target.normalize();
            // Butterflies' home is on the ground; look at where they fly.
            let target_height =
                target.length() - shot.radius_m + if name == "flock" { 0.0 } else { 1.3 };
            let ground = |d: DVec3| surface.height(d, 1.0).max(0.0);
            let (back, eye_height) = if name == "flock" {
                let above = target_height - ground(target_dir);
                (
                    20.0 + above * 0.35,
                    if above > 25.0 { above * 0.75 } else { 1.7 },
                )
            } else {
                (4.0, 1.4)
            };
            shot.dir = target_dir;
            shot.heading = 0.9;
            shot.move_by(-back, 0.0);
            shot.altitude_m = ground(shot.dir) + eye_height;
            shot.pitch = ((target_height - shot.altitude_m) / back)
                .atan()
                .clamp(-0.4, 0.8);
            shot.mode = camera::CameraMode::Fly;
            virtual_time.pause();
            done.frozen = true;
            done.wildlife_found = true;
            *wait = 0;
        } else if *wait > 600 {
            warn!("headless: nothing found for the {name} view");
            done.wildlife_found = true;
        }
        return;
    }
    if name == "fireflies" && done.weather_placed != Some(done.taken) {
        // Find a clear dusk now and stop the clock until the view is taken.
        virtual_time.pause();
        done.frozen = true;
        let t = virtual_time.elapsed_secs_wrapped() as f64;
        let surface = lod.surface().unwrap();
        let taken = done.taken;
        match dusk_view(&done.shots[taken].1, surface, &vegetation, &weather, t) {
            Some(view) => done.shots[taken].1 = view,
            None => warn!("headless: no clear, warm dusk found for the fireflies view"),
        }
        *camera = done.shots[taken].1;
        done.weather_placed = Some(taken);
        *wait = 0;
        return;
    }
    if WEATHER_VIEWS.contains(&name) && done.weather_placed != Some(done.taken) {
        // Clouds drift fast (a time-lapse), so find the weather now and stop the clock until
        // the view is taken; the first camera move streams the terrain in anyway.
        virtual_time.pause();
        let t = virtual_time.elapsed_secs_wrapped() as f64;
        let surface = lod.surface().unwrap();
        let found = weather_spot(name, &weather, surface, t);
        let taken = done.taken;
        let shot = &mut done.shots[taken].1;
        match found {
            Some(dir) if name == "reef" || name == "kelp" => {
                // Diving, a few metres down, looking ahead and a little down.
                shot.dir = dir;
                shot.altitude_m = -3.5;
                shot.pitch = -0.2;
            }
            Some(dir) => {
                shot.dir = dir;
                shot.altitude_m = surface.height(dir, 1.0).max(0.0) + 25.0;
            }
            None => warn!("headless: no {name} found on the planet"),
        }
        *camera = *shot;
        done.weather_placed = Some(taken);
        *wait = 0;
        return;
    }
    if done.retake {
        done.retake = false;
        take_screenshot(&mut commands, &target, &args, name);
    } else if !done.shooting && *wait > 5 && lod.settled() && vegetation.settled() && fauna_ready {
        info!(
            "headless: {name} view, {} chunks, {} vegetation tiles, {} grazers, {} predators, \
             precipitation {:.2}{}, storm {:.2}, {} fish, {} kelp/coral, \
             birds: {} songbirds, {} flockers, {} raptors in {} flocks, \
             insects: {} in {} swarms ({})",
            lod.drawn(),
            vegetation.drawn(),
            fauna.count(Species::Grazer),
            fauna.count(Species::Predator),
            weather.precipitation,
            if weather.snow { " (snow)" } else { "" },
            weather.storm,
            marine.fish_count(),
            marine.static_count(),
            birds.count(BirdKind::Songbird),
            birds.count(BirdKind::Flocker),
            birds.count(BirdKind::Raptor),
            birds.flocks(),
            InsectKind::ALL
                .iter()
                .map(|k| insects.count(*k))
                .sum::<usize>(),
            insects.swarms(),
            InsectKind::ALL
                .iter()
                .map(|k| format!("{} {}", insects.count(*k), k.name()))
                .collect::<Vec<_>>()
                .join(", "),
        );
        done.shooting = true;
        take_screenshot(&mut commands, &target, &args, name);
    }
    // Detail streaming, async copies and pipeline compilation take a while on a CPU driver.
    if *wait > 20_000 {
        error!("headless: capture of the {name} view timed out");
        exit.write(AppExit::error());
    }
    if done.shooting && done.screenshot_saved {
        if WEATHER_VIEWS.contains(&name) || done.frozen {
            virtual_time.unpause();
            done.frozen = false;
        }
        done.shooting = false;
        done.screenshot_saved = false;
        done.taken += 1;
        done.wildlife_found = false;
        *wait = 0;
    }
}

/// Views captured by a headless run: the whole planet from `start`, then low orbit and eye
/// height over the first patch of hilly land near the middle of that view.
fn shots(
    start: &PlanetCamera,
    surface: &planet::surface::PlanetSurface,
    vegetation: &Vegetation,
) -> Vec<(&'static str, PlanetCamera)> {
    let (north, east, up) = start.frame();
    // The nearest point to the middle of the view that passes `test`.
    let find = |test: &dyn Fn(DVec3) -> bool| -> DVec3 {
        for ring in 0..120 {
            let radius = ring as f64 * 0.01;
            for k in 0..(ring * 6).max(1) {
                let a = k as f64 / (ring * 6).max(1) as f64 * std::f64::consts::TAU;
                let dir = (up + (north * a.cos() + east * a.sin()) * radius).normalize();
                if test(dir) {
                    return dir;
                }
            }
        }
        up
    };
    let target = find(&|d| (700.0..2500.0).contains(&surface.height.sample(d)));
    let mut orbit = *start;
    orbit.dir = target;
    orbit.altitude_m = 600_000.0;
    orbit.pitch = -0.6;
    orbit.heading = 0.5;
    // Stand back from the target so it is in view.
    orbit.move_by(-700_000.0, 0.0);
    let mut ground = *start;
    ground.dir = target;
    ground.heading = 0.5;
    ground.pitch = -0.12;
    ground.altitude_m = surface.height(target, 1.0).max(0.0) + 40.0;

    // Low over a forest, and standing in a meadow.
    // Inland lowland where the test holds for a few km all around.
    let around = |d: DVec3, test: &dyn Fn(DVec3) -> bool| {
        let (n, e) = (north - d * north.dot(d), east - d * east.dot(d));
        (0..8).all(|k| {
            let a = k as f64 * std::f64::consts::FRAC_PI_4;
            let p = (d + (n * a.cos() + e * a.sin()) * 0.0008).normalize();
            (150.0..1200.0).contains(&surface.height(p, 50.0)) && test(p)
        })
    };
    let forest_dir = find(&|d| {
        around(d, &|p| {
            vegetation.allowed_cover(p).is_some_and(|c| c[2] > 0.95)
        })
    });
    let mut forest = *start;
    forest.dir = forest_dir;
    forest.heading = 1.2;
    forest.pitch = -0.18;
    forest.altitude_m = surface.height(forest_dir, 1.0).max(0.0) + 45.0;
    let meadow_dir = find(&|d| {
        around(d, &|p| {
            vegetation
                .allowed_cover(p)
                .is_some_and(|c| c[0] > 0.95 && c[2] < 0.6)
        })
    });
    let mut meadow = *start;
    meadow.dir = meadow_dir;
    meadow.heading = 2.0;
    meadow.pitch = -0.1;
    meadow.altitude_m = surface.height(meadow_dir, 1.0).max(0.0) + 1.7;
    // The other camera modes: flying low over the land, and walking on it.
    let mut fly = *start;
    fly.dir = target;
    fly.heading = 2.2;
    fly.pitch = -0.25;
    fly.altitude_m = surface.height(target, 1.0).max(0.0) + 600.0;
    fly.mode = camera::CameraMode::Fly;
    let mut walk = fly;
    walk.pitch = 0.02;
    walk.altitude_m = surface.height(target, 1.0).max(0.0) + camera::WALK_EYE_HEIGHT_M;
    walk.mode = camera::CameraMode::Walk;
    // Snow-capped peaks: the highest summit in view, seen from 25 km away, below it.
    let ring_points = || {
        (0..120).flat_map(move |ring| {
            let count = (ring * 6).max(1);
            (0..count).map(move |k| {
                let a = k as f64 / count as f64 * std::f64::consts::TAU;
                (up + (north * a.cos() + east * a.sin()) * (ring as f64 * 0.01)).normalize()
            })
        })
    };
    // The best-scoring point on a small grid around `dir`, `step` radians apart.
    let refine = |dir: DVec3, step: f64, score: &dyn Fn(DVec3) -> f64| -> DVec3 {
        let (n, e) = (north - dir * north.dot(dir), east - dir * east.dot(dir));
        let mut best = (score(dir), dir);
        for i in -10..=10 {
            for j in -10..=10 {
                let d = (dir + (n * i as f64 + e * j as f64) * step).normalize();
                let s = score(d);
                if s > best.0 {
                    best = (s, d);
                }
            }
        }
        best.1
    };
    // Below the polar ice caps, so it is a mountain and not an ice sheet.
    let summit_height = |d: DVec3| {
        if d.y.abs() < 0.55 {
            surface.height.sample(d)
        } else {
            f64::MIN
        }
    };
    let summit = ring_points()
        .max_by(|a, b| summit_height(*a).total_cmp(&summit_height(*b)))
        .unwrap_or(up);
    let summit = refine(summit, 0.0006, &|d| surface.height(d, 200.0));
    let summit_h = surface.height(summit, 1.0);
    let mut peaks = *start;
    peaks.dir = summit;
    peaks.heading = 0.7;
    peaks.move_by(-25_000.0, 0.0);
    peaks.altitude_m = (surface.height(peaks.dir, 1.0) + 300.0).max(summit_h - 2_500.0);
    peaks.pitch = ((summit_h - peaks.altitude_m) / 25_000.0).atan() - 0.04;
    // Canyon country: down in the deepest canyon in view, looking along it.
    let canyon_dir = ring_points()
        .find(|d| surface.canyon_depth(*d, 1.0) > 600.0)
        .map(|d| refine(d, 0.00015, &|p| surface.canyon_depth(p, 1.0)));
    let mut canyon = fly;
    if let Some(floor) = canyon_dir {
        canyon.dir = floor;
        canyon.heading = (0..16)
            .map(|k| k as f64 / 16.0 * std::f64::consts::TAU)
            .max_by(|a, b| {
                let along = |heading: f64| {
                    let mut c = canyon;
                    c.heading = heading;
                    c.move_by(4_000.0, 0.0);
                    surface.canyon_depth(c.dir, 1.0)
                };
                along(*a).total_cmp(&along(*b))
            })
            .unwrap_or(0.0);
        canyon.move_by(-2_500.0, 0.0);
        let rim = surface.height(canyon.dir, 1.0) + surface.canyon_depth(canyon.dir, 1.0);
        canyon.altitude_m = rim + 150.0;
        canyon.pitch = -0.2;
        canyon.mode = camera::CameraMode::Fly;
    } else {
        warn!("headless: no canyon found in view");
    }
    // At sea: just offshore, a few metres above the waves, looking along the coast.
    let sea_dir = find(&|d| {
        let h = surface.height.sample(d);
        (-600.0..-150.0).contains(&h)
    });
    let mut sea = *start;
    sea.dir = sea_dir;
    sea.heading = 0.4;
    sea.pitch = -0.12;
    sea.altitude_m = 7.0;
    sea.mode = camera::CameraMode::Fly;
    // The coast: in the shallows 300 m from a beach, looking at it, to see the surf.
    let shore_heading = |d: DVec3| -> Option<f64> {
        let mut c = sea;
        c.dir = d;
        (0..16)
            .map(|k| k as f64 / 16.0 * std::f64::consts::TAU)
            .find(|&heading| {
                c.dir = d;
                c.heading = heading;
                c.move_by(300.0, 0.0);
                (2.0..40.0).contains(&surface.height(c.dir, 50.0))
            })
    };
    let shallows =
        find(&|d| (-6.0..-1.0).contains(&surface.height(d, 50.0)) && shore_heading(d).is_some());
    let mut coast = sea;
    coast.dir = shallows;
    coast.heading = shore_heading(shallows).unwrap_or(0.0);
    coast.move_by(-150.0, 0.0);
    coast.altitude_m = 5.0;
    coast.pitch = -0.08;
    vec![
        ("planet", *start),
        ("orbit", orbit),
        ("surface", ground),
        ("forest", forest),
        ("meadow", meadow),
        ("fly", fly),
        ("walk", walk),
        // Moved next to the nearest herd once animals are about.
        ("herd", meadow),
        // Moved next to the nearest flock of birds, and butterflies, once they are about.
        ("flock", meadow),
        ("butterflies", meadow),
        // Placed at dusk under a clear sky when its turn comes.
        ("fireflies", meadow),
        ("peaks", peaks),
        ("canyon", canyon),
        ("sea", sea),
        ("coast", coast),
        // Placed where it rains, snows or storms when their turn comes.
        ("rain", walk_on(start, 0.6)),
        ("snowfall", walk_on(start, 1.4)),
        ("storm", walk_on(start, 2.3)),
        // Diving over a coral reef and in a kelp forest.
        ("reef", walk_on(start, 0.8)),
        ("kelp", walk_on(start, 1.9)),
    ]
}

/// A low view (moved later), looking along `heading`, a little up.
fn walk_on(start: &PlanetCamera, heading: f64) -> PlanetCamera {
    let mut view = *start;
    view.heading = heading;
    view.pitch = 0.02;
    view.mode = camera::CameraMode::Fly;
    view
}

/// Views placed where the weather is doing something, when their turn comes.
const WEATHER_VIEWS: [&str; 5] = ["rain", "snowfall", "storm", "reef", "kelp"];

/// A spot on land where the weather matches the view `name`, at time `t`.
/// Fireflies: a warm, damp meadow or wood just after sunset under a clear sky at time `t`,
/// looking towards the afterglow.
fn dusk_view(
    view: &PlanetCamera,
    surface: &planet::surface::PlanetSurface,
    vegetation: &Vegetation,
    weather: &Weather,
    t: f64,
) -> Option<PlanetCamera> {
    let sun = SUN_DIRECTION.normalize().as_dvec3();
    let n = 40_000;
    let dir = (0..n)
        .map(|i| {
            // Fibonacci sphere.
            let y = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - y * y).sqrt();
            let a = i as f64 * 2.399_963_229_728_653;
            DVec3::new(r * a.cos(), y, r * a.sin())
        })
        .filter(|d| (-0.035..-0.005).contains(&d.dot(sun)))
        .find(|&d| {
            let h = surface.height.sample(d);
            (20.0..800.0).contains(&h)
                && weather.temperature(d, h) > 14.0
                && weather.moisture(d) > 0.4
                && weather.density(d, t) < 0.02
                && vegetation
                    .allowed_cover(d)
                    .is_some_and(|c| c[0] + c[2] > 0.8)
        })?;
    let mut out = *view;
    out.dir = dir;
    let (north, east, up) = out.frame();
    let towards_sun = sun - up * up.dot(sun);
    out.heading = towards_sun.dot(east).atan2(towards_sun.dot(north));
    out.pitch = -0.04;
    out.altitude_m = surface.height(dir, 1.0).max(0.0) + 1.7;
    out.mode = camera::CameraMode::Fly;
    Some(out)
}

fn weather_spot(
    name: &str,
    weather: &Weather,
    surface: &planet::surface::PlanetSurface,
    t: f64,
) -> Option<DVec3> {
    use planet::weather::{rain_from_density, storm_from_density};
    let n = 40_000;
    (0..n)
        .map(|i| {
            // Fibonacci sphere.
            let y = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - y * y).sqrt();
            let a = i as f64 * 2.399_963;
            DVec3::new(r * a.cos(), y, r * a.sin())
        })
        // In daylight, on land.
        .filter(|&d| d.dot(SUN_DIRECTION.normalize().as_dvec3()) > 0.4)
        .filter(|&d| match name {
            "reef" | "kelp" => (-14.0..-8.0).contains(&surface.height(d, 5.0)),
            _ => (30.0..1_500.0).contains(&surface.height.sample(d)),
        })
        .map(|d| {
            let v = weather.density(d, t);
            let (rain, storm) = (rain_from_density(v), storm_from_density(v));
            let temp = weather.temperature(d, surface.height.sample(d));
            let score = match name {
                "storm" if temp > 4.0 => storm,
                "rain" if temp > 3.0 => rain * (1.0 - storm),
                "snowfall" if temp < -3.0 => rain * (1.0 - 0.5 * storm),
                // Calm, clear water.
                "reef" if weather.temperature(d, 0.0) > 23.0 => 1.0 - rain,
                "kelp" if (4.0..14.0).contains(&weather.temperature(d, 0.0)) => 1.0 - rain,
                _ => 0.0,
            };
            (score, d)
        })
        .filter(|(score, _)| *score > 0.5)
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, d)| d)
}

/// Saves `<name>.png` once the planet is on screen. A loaded planet is ready before its
/// render pipelines finish compiling, so blank frames are retaken.
fn take_screenshot(commands: &mut Commands, target: &CaptureTarget, args: &Args, name: &str) {
    let mut save = save_to_disk(args.out.join(format!("{name}.png")));
    commands.spawn(Screenshot::image(target.0.clone())).observe(
        move |shot: On<ScreenshotCaptured>, mut done: ResMut<CaptureDone>| {
            let drawn = shot
                .image
                .data
                .as_ref()
                .is_some_and(|px| px.chunks(4).any(|p| p[..3].iter().any(|&c| c > 8)));
            if drawn {
                done.screenshot_saved = true;
                save(shot);
            } else {
                done.retake = true;
            }
        },
    );
}

/// Fields summarised at the end of a headless run, with a report name per channel.
const REPORTED_FIELDS: [(&str, &[&str]); 10] = [
    (planet::HEIGHT, &[planet::HEIGHT]),
    (planet::WATER, &[planet::WATER]),
    (planet::DISCHARGE, &[planet::DISCHARGE]),
    (planet::MOISTURE, &[planet::MOISTURE]),
    (planet::TEMPERATURE, &[planet::TEMPERATURE]),
    (planet::BIOME, &[planet::BIOME]),
    (planet::PLANTS, &["grass", "shrubs", "trees", "fuel"]),
    (planet::FIRE, &[planet::FIRE]),
    (
        planet::ANIMALS,
        &["grazers", "predators", "grass_eaten", "shrub_eaten"],
    ),
    (
        planet::SMALL_FAUNA,
        &["insects", "birds", "insects_eaten", "insect_capacity"],
    ),
];

fn reported_channels() -> usize {
    REPORTED_FIELDS.iter().map(|(_, c)| c.len()).sum()
}

#[derive(Resource, Default)]
struct CaptureDone {
    shots: Vec<(&'static str, PlanetCamera)>,
    /// Screenshots saved so far.
    taken: usize,
    /// A screenshot of the current view is in flight.
    shooting: bool,
    screenshot_saved: bool,
    /// The last screenshot was blank (planet pipelines still compiling): take another.
    retake: bool,
    /// The herd view has been moved next to a herd.
    herd_found: bool,
    /// The flock or butterflies view has been moved next to them.
    wildlife_found: bool,
    /// The clock is stopped for the current view.
    frozen: bool,
    /// The weather view (by shot index) that has been placed.
    weather_placed: Option<usize>,
    fields: Vec<(&'static str, FieldStats)>,
}

fn exit_when_captured(
    done: Option<Res<CaptureDone>>,
    args: Res<Args>,
    stats: Res<SimStats>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(done) = done else { return };
    if done.shots.is_empty()
        || done.taken < done.shots.len()
        || done.fields.len() < reported_channels()
    {
        return;
    }
    let get = |name: &str| done.fields.iter().find(|(n, _)| *n == name).map(|(_, s)| s);
    let origin = if stats.generations_completed() == 0 {
        "loaded from cache".to_string()
    } else {
        format!("generated in {} steps", args.generation_steps)
    };
    let mut report = format!(
        "planet seed {}, {r}x{r}x6 texels, {origin}; live step {}\n",
        args.seed,
        stats.step(),
        r = args.resolution
    );
    for name in REPORTED_FIELDS.iter().flat_map(|(_, c)| c.iter()) {
        let s = get(name).unwrap();
        report += &format!(
            "{name:>10}: min {:>9.2}  max {:>9.2}  mean {:>9.3}  >0 {:>6.2}%  non-finite {}\n",
            s.min,
            s.max,
            s.mean(),
            100.0 * s.positive as f64 / s.count.max(1) as f64,
            s.non_finite
        );
    }
    let biomes = &get(planet::BIOME).unwrap().histogram;
    let total: u64 = biomes.iter().sum();
    report += "biomes:";
    for biome in Biome::ALL {
        let n = biomes[biome as usize];
        report += &format!(
            " {} {:.1}%,",
            biome.name(),
            100.0 * n as f64 / total.max(1) as f64
        );
    }
    report.pop();
    report.push('\n');
    for line in report.lines() {
        info!("headless: {line}");
    }
    std::fs::write(args.out.join("stats.txt"), report).ok();
    let bad: u64 = done.fields.iter().map(|(_, s)| s.non_finite).sum();
    exit.write(if bad == 0 {
        AppExit::Success
    } else {
        error!("headless: {bad} non-finite texels");
        AppExit::error()
    });
}

#[derive(Debug, Default)]
struct FieldStats {
    min: f32,
    max: f32,
    sum: f64,
    count: u64,
    positive: u64,
    non_finite: u64,
    /// Texels per rounded value 0..16 (biome classes).
    histogram: [u64; 16],
}

impl FieldStats {
    /// Summarises one channel of a 32-bit float cube-sphere readback with `channels`
    /// channels per texel (rows padded to 256 bytes).
    fn from_texels(data: &[u8], resolution: u32, channels: usize, channel: usize) -> Self {
        let res = resolution as usize;
        let texel = 4 * channels;
        let row = (res * texel).next_multiple_of(256);
        let mut s = FieldStats {
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            ..default()
        };
        for layer in 0..6 {
            for y in 0..res {
                let start = (layer * res + y) * row;
                let bytes = data
                    .get(start..start + res * texel)
                    .expect("readback shorter than the field");
                for t in bytes.chunks_exact(texel) {
                    let v = &t[channel * 4..channel * 4 + 4];
                    let x = f32::from_le_bytes(v.try_into().unwrap());
                    if !x.is_finite() {
                        s.non_finite += 1;
                        continue;
                    }
                    s.min = s.min.min(x);
                    s.max = s.max.max(x);
                    s.sum += x as f64;
                    s.positive += (x > 0.0) as u64;
                    if (0.0..16.0).contains(&x.round()) {
                        s.histogram[x.round() as usize] += 1;
                    }
                    s.count += 1;
                }
            }
        }
        s
    }

    fn mean(&self) -> f64 {
        self.sum / self.count.max(1) as f64
    }
}
