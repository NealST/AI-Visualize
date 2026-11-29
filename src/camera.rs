//! Orbit camera for inspecting point clouds.
//!
//! Controls:
//! - Left drag: orbit around the target (yaw / pitch).
//! - Right drag or Shift + left drag: pan the target in the view plane.
//! - Mouse wheel / trackpad scroll: smooth exponential zoom.
//!
//! The camera is parameterised by spherical coordinates around a target point,
//! so it never accumulates a rotation matrix and cannot gimbal-lock; pitch is
//! clamped just short of the poles where the `up` vector would degenerate.

use glam::camera::rh::{proj::directx, view};
use glam::{Mat4, Vec3, Vec4};
use winit::dpi::PhysicalPosition;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};

use crate::gpu_types::CameraUniform;

const PITCH_LIMIT: f32 = std::f32::consts::FRAC_PI_2 - 0.01;
const MIN_DISTANCE: f32 = 0.5;
const MAX_DISTANCE: f32 = 4000.0;
const ROTATE_SPEED: f32 = 0.005; // radians per pixel
const ZOOM_STEP: f32 = 0.12; // fraction of distance per wheel "line"
const ZOOM_SMOOTHING: f32 = 14.0; // higher = snappier

#[derive(Debug, Clone)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    /// Current (smoothed) distance from target.
    pub distance: f32,
    /// Distance the smoothing is converging towards.
    pub target_distance: f32,
    pub fovy: f32,
    pub aspect: f32,
    pub znear: f32,
    pub zfar: f32,
    /// Slow turntable rotation (radians/sec); 0 disables it.
    pub auto_rotate_speed: f32,
    /// Viewport height in physical pixels, used to map pixel drags to world units.
    pub viewport_height: f32,
    /// Point the target is gliding towards (see [`OrbitCamera::fly_to`]).
    target_goal: Option<Vec3>,

    // Interaction state.
    rotating: bool,
    panning: bool,
    shift_down: bool,
    last_cursor: Option<PhysicalPosition<f64>>,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: 0.7,
            pitch: 0.35,
            distance: 170.0,
            target_distance: 170.0,
            fovy: 45f32.to_radians(),
            aspect: 16.0 / 9.0,
            znear: 0.1,
            zfar: 10_000.0,
            auto_rotate_speed: 0.0,
            viewport_height: 900.0,
            target_goal: None,
            rotating: false,
            panning: false,
            shift_down: false,
            last_cursor: None,
        }
    }
}

impl OrbitCamera {
    pub fn new(width: u32, height: u32) -> Self {
        let mut camera = Self::default();
        camera.resize(width, height);
        camera
    }

    /// Restore the default viewpoint while keeping projection settings.
    pub fn reset(&mut self) {
        let fresh = Self::default();
        self.target_goal = None;
        self.target = fresh.target;
        self.yaw = fresh.yaw;
        self.pitch = fresh.pitch;
        self.target_distance = fresh.target_distance;
    }

    /// Front-on view (looking down -Z) for layouts that read left to right.
    pub fn reset_front(&mut self) {
        self.reset();
        self.yaw = 0.0;
        self.pitch = 0.12;
        self.target_distance = 150.0;
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.aspect = width as f32 / height as f32;
            self.viewport_height = height as f32;
        }
    }

    pub fn is_dragging(&self) -> bool {
        self.rotating || self.panning
    }

    /// Feed a window event to the camera.
    ///
    /// `pointer_over_ui` must be `true` when egui wants the pointer
    /// (`egui_ctx.egui_wants_pointer_input()`): presses and wheel events are
    /// then ignored so manipulating the panel never moves the scene. Releases
    /// are always processed so a drag can't get "stuck". Returns `true` if the
    /// camera changed and a redraw is warranted.
    pub fn handle_event(&mut self, event: &WindowEvent, pointer_over_ui: bool) -> bool {
        match event {
            WindowEvent::ModifiersChanged(mods) => {
                self.shift_down = mods.state().shift_key();
                false
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = *state == ElementState::Pressed;
                if pressed && pointer_over_ui {
                    return false;
                }
                match button {
                    MouseButton::Left if pressed => {
                        if self.shift_down {
                            self.panning = true;
                        } else {
                            self.rotating = true;
                        }
                    }
                    MouseButton::Left => {
                        self.rotating = false;
                        self.panning = false;
                    }
                    MouseButton::Right | MouseButton::Middle => self.panning = pressed,
                    _ => {}
                }
                false
            }
            WindowEvent::CursorMoved { position, .. } => {
                let previous = self.last_cursor.replace(*position);
                let Some(prev) = previous else { return false };
                let dx = (position.x - prev.x) as f32;
                let dy = (position.y - prev.y) as f32;
                if self.rotating {
                    self.rotate(dx, dy);
                    true
                } else if self.panning {
                    self.pan(dx, dy);
                    true
                } else {
                    false
                }
            }
            WindowEvent::CursorLeft { .. } => {
                self.last_cursor = None;
                false
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if pointer_over_ui {
                    return false;
                }
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => *y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                self.zoom(lines);
                true
            }
            _ => false,
        }
    }

    pub fn rotate(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * ROTATE_SPEED;
        self.pitch = (self.pitch + dy * ROTATE_SPEED).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }

    /// Pan proportional to distance so the target tracks the cursor at any zoom level.
    pub fn pan(&mut self, dx: f32, dy: f32) {
        let forward = (self.target - self.eye()).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        // World units per pixel at the target depth.
        let scale = self.distance * (self.fovy * 0.5).tan() * 2.0 / self.viewport_height;
        self.target += (-right * dx + up * dy) * scale;
        self.target_goal = None;
    }

    /// Smoothly move the orbit center to `target` and zoom to `distance`.
    pub fn fly_to(&mut self, target: Vec3, distance: f32) {
        self.target_goal = Some(target);
        self.target_distance = distance.clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    pub fn zoom(&mut self, lines: f32) {
        self.target_distance =
            (self.target_distance * (-lines * ZOOM_STEP).exp()).clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    /// Advance smoothing / auto-rotation. Returns `true` while still animating.
    pub fn update(&mut self, dt: f32) -> bool {
        let mut animating = false;
        let gap = self.target_distance - self.distance;
        if gap.abs() > 1e-3 * self.target_distance {
            // Frame-rate independent exponential smoothing.
            self.distance += gap * (1.0 - (-ZOOM_SMOOTHING * dt).exp());
            animating = true;
        } else {
            self.distance = self.target_distance;
        }
        if let Some(goal) = self.target_goal {
            let gap = goal - self.target;
            if gap.length() < 1e-3 * self.distance {
                self.target = goal;
                self.target_goal = None;
            } else {
                self.target += gap * (1.0 - (-ZOOM_SMOOTHING * 0.5 * dt).exp());
                animating = true;
            }
        }
        if self.auto_rotate_speed != 0.0 && !self.is_dragging() {
            self.yaw += self.auto_rotate_speed * dt;
            animating = true;
        }
        animating
    }

    pub fn eye(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.target + Vec3::new(cp * sy, sp, cp * cy) * self.distance
    }

    pub fn view(&self) -> Mat4 {
        view::look_at_mat4(self.eye(), self.target, Vec3::Y)
    }

    /// Right-handed perspective; wgpu's NDC (z in 0..1, +Y up) matches the DirectX convention.
    pub fn projection(&self) -> Mat4 {
        directx::perspective(self.fovy, self.aspect, self.znear, self.zfar)
    }

    pub fn uniform(&self, time: f32) -> CameraUniform {
        CameraUniform {
            view_proj: (self.projection() * self.view()).to_cols_array_2d(),
            camera_pos: self.eye().to_array(),
            time,
        }
    }

    pub fn view_proj(&self) -> Mat4 {
        self.projection() * self.view()
    }

    /// `(P[0][0], P[1][1])`: clip-space scale used to size billboards.
    pub fn proj_scale(&self) -> [f32; 2] {
        let p = self.projection();
        [p.x_axis.x, p.y_axis.y]
    }
}

/// Project a world point to screen pixels (origin top-left); `None` if behind the camera.
pub fn project(view_proj: Mat4, viewport: [f32; 2], p: [f32; 3]) -> Option<[f32; 2]> {
    let clip = view_proj * Vec4::new(p[0], p[1], p[2], 1.0);
    if clip.w <= 1e-4 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    Some([(ndc.x * 0.5 + 0.5) * viewport[0], (0.5 - ndc.y * 0.5) * viewport[1]])
}

/// Index of the point nearest to `cursor` on screen, within `radius_px`.
pub fn pick_nearest(
    points: impl IntoIterator<Item = [f32; 3]>,
    view_proj: Mat4,
    viewport: [f32; 2],
    cursor: [f32; 2],
    radius_px: f32,
) -> Option<usize> {
    points
        .into_iter()
        .enumerate()
        .filter_map(|(i, p)| {
            let px = project(view_proj, viewport, p)?;
            let d2 = (px[0] - cursor[0]).powi(2) + (px[1] - cursor[1]).powi(2);
            (d2 <= radius_px * radius_px).then_some((i, d2))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}
