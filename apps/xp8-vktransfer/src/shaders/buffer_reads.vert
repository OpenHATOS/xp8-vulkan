#version 450
// XP8_GRAPHICS_BUFFER_READS diagnostic (#72/#73): the vertex stage reads a
// read-only SSBO through a dynamic offset. The triangle comes from the SSBO,
// so a wrong offset or a missing descriptor leaves the target at its clear
// colour. The tint's blue channel proves the read reached the interpolants.
layout(set = 0, binding = 0, std430) readonly buffer VsData {
    vec4 pos[3];
    vec4 tint;
} vs_data;
layout(location = 0) out vec4 v_tint;
void main() {
    gl_Position = vs_data.pos[gl_VertexIndex];
    v_tint = vs_data.tint;
}
