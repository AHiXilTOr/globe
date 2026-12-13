use std::fs::File;
use std::io::BufReader;
use std::sync::Arc;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use geojson::GeoJson;
use glam::{Mat4, Quat, Vec3};
use wgpu::util::DeviceExt;
use winit::{
    dpi::PhysicalPosition,
    event::*,
    event_loop::{ControlFlow, EventLoop},
    window::Window,
};

// ---------- Вершина ----------
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    color: [f32; 3],
}

impl Vertex {
    fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: (std::mem::size_of::<[f32; 3]>() * 2) as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: (std::mem::size_of::<[f32; 3]>() * 2 + std::mem::size_of::<[f32; 2]>()) as wgpu::BufferAddress,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}

// ---------- Uniform ----------
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
}

// ---------- Генерация сплошной сферы ----------
fn create_sphere(radius: f32, sectors: u32, stacks: u32) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for i in 0..=stacks {
        let v = i as f32 / stacks as f32;
        let phi = v * std::f32::consts::PI;
        for j in 0..=sectors {
            let u = j as f32 / sectors as f32;
            let theta = u * std::f32::consts::PI * 2.0;
            let x = phi.sin() * theta.cos();
            let y = phi.cos();
            let z = phi.sin() * theta.sin();
            vertices.push(Vertex {
                position: [x * radius, y * radius, z * radius],
                normal: [x, y, z],
                uv: [u, 1.0 - v],
                color: [0.0, 0.0, 0.0],
            });
        }
    }

    for i in 0..stacks {
        for j in 0..sectors {
            let a = i * (sectors + 1) + j;
            let b = a + sectors + 1;
            indices.extend_from_slice(&[a, a + 1, b, b, a + 1, b + 1]);
        }
    }
    (vertices, indices)
}

// ---------- Загрузка GeoJSON ----------
fn load_coastlines(path: &str, color: [f32; 3]) -> Vec<Vertex> {
    let file = File::open(path).expect("Не удалось открыть GeoJSON");
    let geojson = GeoJson::from_reader(BufReader::new(file)).expect("Ошибка парсинга GeoJSON");
    let mut vertices = Vec::new();

    if let GeoJson::FeatureCollection(fc) = geojson {
        for feature in fc.features {
            if let Some(geom) = feature.geometry {
                match geom.value {
                    geojson::Value::Polygon(poly) => {
                        for ring in poly {
                            for window in ring.windows(2) {
                                vertices.push(sphere_point(window[0][0] as f32, window[0][1] as f32, color));
                                vertices.push(sphere_point(window[1][0] as f32, window[1][1] as f32, color));
                            }
                        }
                    }
                    geojson::Value::MultiPolygon(multi) => {
                        for poly in multi {
                            for ring in poly {
                                for window in ring.windows(2) {
                                    vertices.push(sphere_point(window[0][0] as f32, window[0][1] as f32, color));
                                    vertices.push(sphere_point(window[1][0] as f32, window[1][1] as f32, color));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    vertices
}

fn sphere_point(lon_deg: f32, lat_deg: f32, color: [f32; 3]) -> Vertex {
    let lon = lon_deg.to_radians();
    let lat = lat_deg.to_radians();
    let x = lat.cos() * lon.cos();
    let y = lat.sin();
    let z = lat.cos() * lon.sin();
    Vertex {
        position: [x * 1.002, y * 1.002, z * 1.002],
        normal: [0.0, 0.0, 0.0],
        uv: [0.0, 0.0],
        color,
    }
}

struct State {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: winit::dpi::PhysicalSize<u32>,

    pipeline_lines: wgpu::RenderPipeline,
    pipeline_sphere: wgpu::RenderPipeline,
    
    line_vertex_buffer: wgpu::Buffer,
    num_lines: u32,
    
    sphere_vertex_buffer: wgpu::Buffer,
    sphere_index_buffer: wgpu::Buffer,
    num_sphere_indices: u32,

    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    _depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,

    msaa_texture: wgpu::Texture,
    msaa_view: wgpu::TextureView,

    camera_eye: Vec3,
    camera_target: Vec3,
    camera_up: Vec3,

    orientation: Quat,
    angular_velocity: Vec3,
    last_frame: Instant,

    is_dragging: bool,
    last_mouse_pos: Option<PhysicalPosition<f64>>,
}

impl State {
    async fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        let surface = instance.create_surface(window.clone()).unwrap();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::default(),
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .unwrap();

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: None,
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                },
                None,
            )
            .await
            .unwrap();

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps.formats[0];
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        // --- 1. Геометрия линий ---
        let mut grid_vertices = Vec::new();
        let grid_color = [0.12, 0.15, 0.18]; 

        for i in 1..18 {
            let lat = -90.0 + i as f32 * 10.0;
            for j in 0..36 {
                let lon1 = -180.0 + j as f32 * 10.0;
                let lon2 = lon1 + 10.0;
                grid_vertices.push(sphere_point(lon1, lat, grid_color));
                grid_vertices.push(sphere_point(lon2, lat, grid_color));
            }
        }
        for i in 0..36 {
            let lon = -180.0 + i as f32 * 10.0;
            for j in 0..18 {
                let lat1 = -90.0 + j as f32 * 10.0;
                let lat2 = lat1 + 10.0;
                grid_vertices.push(sphere_point(lon, lat1, grid_color));
                grid_vertices.push(sphere_point(lon, lat2, grid_color));
            }
        }
        let num_grid_lines = grid_vertices.len() as u32;

        let continent_color = [1.0, 1.0, 1.0];
        let mut continent_vertices = load_coastlines("assets/countries.geojson", continent_color);
        let num_continent_lines = continent_vertices.len() as u32;
        grid_vertices.append(&mut continent_vertices);

        let line_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Line Buffer"),
            contents: bytemuck::cast_slice(&grid_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let num_lines = num_grid_lines + num_continent_lines;

        // --- 2. Геометрия сферы ---
        let (sphere_vertices, sphere_indices) = create_sphere(1.0, 48, 32);
        let sphere_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Sphere Vertex Buffer"),
            contents: bytemuck::cast_slice(&sphere_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let sphere_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Sphere Index Buffer"),
            contents: bytemuck::cast_slice(&sphere_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let num_sphere_indices = sphere_indices.len() as u32;

        // --- 3. Uniforms ---
        let camera_eye = Vec3::new(0.0, 0.0, 3.0);
        let camera_target = Vec3::ZERO;
        let camera_up = Vec3::Y;

        let aspect = config.width as f32 / config.height as f32;
        let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_4, aspect, 0.1, 100.0);
        let view = Mat4::look_at_rh(camera_eye, camera_target, camera_up);
        let view_proj = proj * view;
        
        let uniforms = Uniforms {
            view_proj: view_proj.to_cols_array_2d(),
            model: Mat4::IDENTITY.to_cols_array_2d(),
        };

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Uniform Buffer"),
            contents: bytemuck::cast_slice(&[uniforms]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Bind Group Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Bind Group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        // --- 4. Шейдеры и Пайплайны ---
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Globe Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("globe.wgsl").into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let sample_count = 4; // Включаем 4x MSAA

        let pipeline_lines = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Lines Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Vertex::desc()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_lines",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview: None,
        });

        let pipeline_sphere = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Sphere Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Vertex::desc()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_sphere",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview: None,
        });

        let (depth_texture, depth_view) = Self::create_depth_texture(&device, &config, sample_count);
        let (msaa_texture, msaa_view) = Self::create_msaa_texture(&device, &config, sample_count);

        Self {
            surface,
            device,
            queue,
            config,
            size,
            pipeline_lines,
            pipeline_sphere,
            line_vertex_buffer,
            num_lines,
            sphere_vertex_buffer,
            sphere_index_buffer,
            num_sphere_indices,
            uniform_buffer,
            bind_group,
            _depth_texture: depth_texture,
            depth_view,
            msaa_texture,
            msaa_view,
            camera_eye,
            camera_target,
            camera_up,
            orientation: Quat::IDENTITY,
            angular_velocity: Vec3::ZERO,
            last_frame: Instant::now(),
            is_dragging: false,
            last_mouse_pos: None,
        }
    }

    // Обновлено: принимает sample_count
    fn create_depth_texture(
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
        sample_count: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Depth Texture"),
            size: wgpu::Extent3d {
                width: config.width.max(1),
                height: config.height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count, // <-- Должен совпадать с пайплайном!
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    fn create_msaa_texture(
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
        sample_count: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("MSAA Texture"),
            size: wgpu::Extent3d {
                width: config.width.max(1),
                height: config.height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    fn update_uniforms(&self) {
        let aspect = self.config.width as f32 / self.config.height as f32;
        let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_4, aspect, 0.1, 100.0);
        let view = Mat4::look_at_rh(self.camera_eye, self.camera_target, self.camera_up);
        let view_proj = proj * view;
        let model = Mat4::from_quat(self.orientation);

        let uniforms = Uniforms {
            view_proj: view_proj.to_cols_array_2d(),
            model: model.to_cols_array_2d(),
        };

        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::cast_slice(&[uniforms]));
    }

    fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;

        let speed = self.angular_velocity.length();
        if speed > 0.001 {
            let axis = self.angular_velocity / speed;
            let dq = Quat::from_axis_angle(axis, speed * dt);
            self.orientation = (dq * self.orientation).normalize();
            self.angular_velocity *= (-4.0f32 * dt).exp();
        } else {
            self.angular_velocity = Vec3::ZERO;
            let dq = Quat::from_rotation_y(0.1 * dt);
            self.orientation = (dq * self.orientation).normalize();
        }

        self.update_uniforms();

        let output = self.surface.get_current_texture()?;
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Render Encoder"),
        });

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.msaa_view,          // <-- Рендерим в MSAA текстуру
                    resolve_target: Some(&view),    // <-- Затем разрешаем в обычную
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // 1. Рисуем черную сферу
            render_pass.set_pipeline(&self.pipeline_sphere);
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.sphere_vertex_buffer.slice(..));
            render_pass.set_index_buffer(self.sphere_index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..self.num_sphere_indices, 0, 0..1);

            // 2. Рисуем сетку и континенты поверх неё
            render_pass.set_pipeline(&self.pipeline_lines);
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.line_vertex_buffer.slice(..));
            render_pass.draw(0..self.num_lines, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();

        Ok(())
    }

    fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.size = new_size;
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);

            let sample_count = 4;
            let (depth_texture, depth_view) = Self::create_depth_texture(&self.device, &self.config, sample_count);
            self._depth_texture = depth_texture;
            self.depth_view = depth_view;

            let (msaa_texture, msaa_view) = Self::create_msaa_texture(&self.device, &self.config, sample_count);
            self.msaa_texture = msaa_texture;
            self.msaa_view = msaa_view;
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().unwrap();
    let window = Arc::new(
        winit::window::WindowBuilder::new()
            .with_title("Procedural Wireframe Globe")
            .with_inner_size(winit::dpi::LogicalSize::new(800, 800))
            .build(&event_loop)
            .unwrap(),
    );

    let mut state = pollster::block_on(State::new(window.clone()));

    event_loop
        .run(move |event, elwt| {
            elwt.set_control_flow(ControlFlow::Poll);

            match event {
                Event::WindowEvent {
                    ref event,
                    window_id,
                } if window_id == window.id() => match event {
                    WindowEvent::CloseRequested => elwt.exit(),
                    WindowEvent::Resized(physical_size) => {
                        state.resize(*physical_size);
                    }
                    WindowEvent::CursorMoved { position, .. } => {
                        let pos = *position;
                        if let Some(last_pos) = state.last_mouse_pos {
                            if state.is_dragging {
                                let delta_x = (pos.x - last_pos.x) as f32;
                                let delta_y = (pos.y - last_pos.y) as f32;
                                let sensitivity = 0.006;

                                let dq_y = Quat::from_rotation_y(delta_x * sensitivity);
                                let dq_x = Quat::from_rotation_x(delta_y * sensitivity);
                                state.orientation = (dq_y * dq_x * state.orientation).normalize();

                                let k = 40.0;
                                state.angular_velocity = Vec3::new(
                                    delta_y * sensitivity * k,
                                    delta_x * sensitivity * k,
                                    0.0,
                                );
                            }
                        }
                        state.last_mouse_pos = Some(pos);
                    }
                    WindowEvent::MouseInput { state: button_state, button, .. } => {
                        if *button == MouseButton::Left || *button == MouseButton::Right {
                            match button_state {
                                ElementState::Pressed => {
                                    state.is_dragging = true;
                                    state.angular_velocity = Vec3::ZERO;
                                }
                                ElementState::Released => {
                                    state.is_dragging = false;
                                }
                            }
                        }
                    }
                    WindowEvent::RedrawRequested => match state.render() {
                        Ok(_) => {}
                        Err(wgpu::SurfaceError::Lost) => state.resize(state.size),
                        Err(wgpu::SurfaceError::OutOfMemory) => elwt.exit(),
                        Err(e) => eprintln!("{:?}", e),
                    },
                    _ => {}
                },
                Event::AboutToWait => {
                    window.request_redraw();
                }
                _ => {}
            }
        })
        .unwrap();
}