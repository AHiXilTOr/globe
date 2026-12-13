struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec3<f32>, // Новый атрибут: цвет вершины
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world_pos = uniforms.model * vec4<f32>(in.position, 1.0);
    out.clip_position = uniforms.view_proj * world_pos;
    out.color = in.color;
    return out;
}

// Белые линии (для континентов и сетки, цвет берется из данных)
@fragment
fn fs_lines(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}

// Тёмная сфера (закрывает задние линии)
@fragment
fn fs_sphere(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(0.03, 0.03, 0.05, 1.0); 
}